import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import yaml

from src.models.base import (
    BaseProviderAdapter,
    KeySlot,
    ModelCandidate,
    ModelRequest,
    ModelResponse,
    TaskType,
)
from src.models.discovery import ModelDiscovery
from src.models.errors import (
    AllModelsExhaustedError,
    AuthForbiddenError,
    BadRequestError,
    ModelNotFoundError,
    RateLimitDailyError,
    RateLimitMinuteError,
    TransientServerError,
)
from src.models.key_loader import load_key_slots_from_env
from src.models.router import ModelRouter
from src.models.state_store import StateStore
from src.models.validators import validate_python_draw_code
from src.tts.synthesizer import TTSSynthesizer


class FakeNotifier:
    def __init__(self):
        self.messages = []

    def send(self, msg: str) -> bool:
        self.messages.append(msg)
        return True


class FakeAdapter(BaseProviderAdapter):
    def __init__(self, provider_name: str, behavior_fn, models_fn=None):
        self.provider_name = provider_name
        self.behavior_fn = behavior_fn
        self.models_fn = models_fn or (lambda ks: [
            ModelCandidate(
                provider=provider_name,
                model_id=f"{provider_name}-fast",
                tasks=[TaskType.SCRIPT.value, TaskType.DRAW_CODE.value, TaskType.VISUAL_CRITIC.value, TaskType.TTS.value],
                supports_vision=True,
                supports_tts=True,
                priority=10,
            )
        ])
        self.calls = []

    def list_models(self, key_slot: KeySlot, timeout: int = 20):
        return self.models_fn(key_slot)

    def generate(self, key_slot: KeySlot, model_id: str, request: ModelRequest) -> ModelResponse:
        self.calls.append((key_slot.alias, key_slot.project_id, model_id))
        return self.behavior_fn(key_slot, model_id, request)


class TestModelLayer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.tmp.name, "model_state.json")
        self.yaml_path = os.path.join(self.tmp.name, "models.yaml")

    def tearDown(self):
        self.tmp.cleanup()

    def _make_router(self, adapters, slots, notifier=None):
        store = StateStore(self.state_path)
        disc = ModelDiscovery(adapters, yaml_path=self.yaml_path)
        disc.discover_all(slots)
        sleeps = []
        router = ModelRouter(
            adapters=adapters,
            slots_by_provider=slots,
            store=store,
            discovery=disc,
            notifier=notifier or FakeNotifier(),
            sleep_fn=lambda s: sleeps.append(s),
            jitter_fn=lambda a, b: 0.25,
        )
        return router, store, disc, sleeps

    def test_01_key_loader_activates_only_present_keys_and_dedups(self):
        env = {
            "GOOGLE_API_KEY_1": "AQ.secret_one_12345",
            "GOOGLE_PROJECT_1": "proj_alpha",
            "GOOGLE_API_KEY_2": "AQ.secret_one_12345",  # duplicate secret
            "GOOGLE_API_KEY_3": "AQ.secret_two_67890",
            "GOOGLE_PROJECT_3": "proj_alpha",          # same project as key 1
            "GROQ_API_KEY": "gsk_test_key_123456",
        }
        with patch.dict(os.environ, env, clear=True):
            slots = load_key_slots_from_env()
        self.assertEqual(sorted(slots.keys()), ["gemini", "groq"])
        self.assertEqual(len(slots["gemini"]), 2)
        self.assertEqual(slots["gemini"][0].project_id, "proj_alpha")
        self.assertEqual(slots["gemini"][1].project_id, "proj_alpha")

    def test_02_discovery_writes_models_yaml_sorted_by_task(self):
        slots = {
            "gemini": [KeySlot("gemini", "G1", "sec1", "proj_1")],
            "groq": [KeySlot("groq", "GR1", "sec2", "GR1")],
        }
        a_gem = FakeAdapter("gemini", lambda ks, m, r: ModelResponse(text="ok"), models_fn=lambda ks: [
            ModelCandidate("gemini", "gemini-3.8-flash", [TaskType.SCRIPT.value, TaskType.VISUAL_CRITIC.value], True, False, True, 10),
            ModelCandidate("gemini", "gemini-2.5-flash-preview-tts", [TaskType.TTS.value], False, True, True, 10),
        ])
        a_groq = FakeAdapter("groq", lambda ks, m, r: ModelResponse(text="ok"), models_fn=lambda ks: [
            ModelCandidate("groq", "gpt-oss-120b", [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value], False, False, True, 18),
        ])
        self._make_router({"gemini": a_gem, "groq": a_groq}, slots)
        with open(self.yaml_path, "r", encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        self.assertEqual(doc["tasks"]["script"][0]["model_id"], "gemini-3.8-flash")
        self.assertEqual(doc["tasks"]["draw_code"][0]["model_id"], "gpt-oss-120b")
        self.assertEqual(doc["tasks"]["tts"][0]["model_id"], "gemini-2.5-flash-preview-tts")

    def test_03_gemini_project_grouping_shares_daily_exhaustion(self):
        slots = {
            "gemini": [
                KeySlot("gemini", "G1", "sec1", "proj_shared"),
                KeySlot("gemini", "G2", "sec2", "proj_shared"),
                KeySlot("gemini", "G3", "sec3", "proj_other"),
            ]
        }
        def beh(ks, m, r):
            if ks.project_id == "proj_shared":
                raise RateLimitDailyError("RPD exhausted", provider="gemini", model_id=m)
            return ModelResponse(text="ok from proj_other", provider="gemini", model_id=m, key_alias=ks.alias, project_id=ks.project_id)

        a_gem = FakeAdapter("gemini", beh)
        router, _, _, _ = self._make_router({"gemini": a_gem}, slots)
        resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(resp.project_id, "proj_other")
        # G2 (same project as G1) must NOT be called after G1 hit daily 429!
        called_aliases = [c[0] for c in a_gem.calls]
        self.assertEqual(called_aliases, ["G1", "G3"])

    def test_04_429_minute_waits_retry_after_and_retries(self):
        slots = {"groq": [KeySlot("groq", "GR1", "sec", "GR1")]}
        state = {"count": 0}
        def beh(ks, m, r):
            state["count"] += 1
            if state["count"] == 1:
                raise RateLimitMinuteError("RPM", retry_after_sec=12.0, provider="groq", model_id=m)
            return ModelResponse(text="recovered", provider="groq", model_id=m)

        router, _, _, sleeps = self._make_router({"groq": FakeAdapter("groq", beh)}, slots)
        resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(resp.text, "recovered")
        self.assertEqual(sleeps, [12.0])

    def test_05_500_503_timeout_retries_3x_with_backoff_then_fallback(self):
        slots = {
            "gemini": [KeySlot("gemini", "G1", "sec1", "p1")],
            "groq": [KeySlot("groq", "GR1", "sec2", "GR1")],
        }
        def fail_503(ks, m, r):
            raise TransientServerError("503 unavailable", status_code=503, provider="gemini", model_id=m)
        def ok_groq(ks, m, r):
            return ModelResponse(text="groq fallback", provider="groq", model_id=m)

        a_gem = FakeAdapter("gemini", fail_503, models_fn=lambda ks: [
            ModelCandidate("gemini", "g-fast", [TaskType.SCRIPT.value], priority=5)
        ])
        a_groq = FakeAdapter("groq", ok_groq, models_fn=lambda ks: [
            ModelCandidate("groq", "gr-fast", [TaskType.SCRIPT.value], priority=20)
        ])
        router, _, _, sleeps = self._make_router({"gemini": a_gem, "groq": a_groq}, slots)
        resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(resp.text, "groq fallback")
        self.assertEqual(len(a_gem.calls), 4)  # 1 initial + 3 retries
        self.assertEqual(sleeps, [1.25, 2.25, 4.25])  # 2^0+0.25, 2^1+0.25, 2^2+0.25

    def test_06_401_403_disables_key_and_alerts_without_leaking_secret(self):
        secret = "sk-super-secret-value-9999"
        slots = {
            "zai": [KeySlot("zai", "ZAI_API_KEY", secret, "ZAI_API_KEY")],
            "groq": [KeySlot("groq", "GR1", "gsk_ok", "GR1")],
        }
        notifier = FakeNotifier()
        def bad_auth(ks, m, r):
            raise AuthForbiddenError("Invalid key", status_code=401, provider="zai", model_id=m)

        a_zai = FakeAdapter("zai", bad_auth, models_fn=lambda ks: [
            ModelCandidate("zai", "glm-4.7-flash", [TaskType.SCRIPT.value], priority=5)
        ])
        a_groq = FakeAdapter("groq", lambda ks, m, r: ModelResponse(text="ok", provider="groq", model_id=m), models_fn=lambda ks: [
            ModelCandidate("groq", "gr-fast", [TaskType.SCRIPT.value], priority=20)
        ])
        router, store, _, _ = self._make_router({"zai": a_zai, "groq": a_groq}, slots, notifier=notifier)
        resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(resp.text, "ok")
        self.assertTrue(store.is_key_disabled("ZAI_API_KEY"))
        self.assertEqual(len(notifier.messages), 1)
        self.assertNotIn(secret, notifier.messages[0])  # secret must NEVER appear in alert

    def test_07_404_triggers_model_rediscovery(self):
        slots = {"openrouter": [KeySlot("openrouter", "OR1", "sec", "OR1")]}
        phase = {"rediscovered": False}

        def models_fn(ks):
            if not phase["rediscovered"]:
                return [ModelCandidate("openrouter", "old-model:free", [TaskType.SCRIPT.value], priority=10)]
            return [ModelCandidate("openrouter", "new-model:free", [TaskType.SCRIPT.value], priority=10)]

        def beh(ks, m, r):
            if m == "old-model:free":
                phase["rediscovered"] = True
                raise ModelNotFoundError("404", status_code=404, provider="openrouter", model_id=m)
            return ModelResponse(text="from new model", provider="openrouter", model_id=m)

        router, _, _, _ = self._make_router({"openrouter": FakeAdapter("openrouter", beh, models_fn)}, slots)
        resp = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(resp.model_id, "new-model:free")

    def test_08_400_never_retries_same_request(self):
        slots = {"groq": [KeySlot("groq", "GR1", "sec", "GR1")]}
        def bad_req(ks, m, r):
            raise BadRequestError("400 bad schema", status_code=400, provider="groq", model_id=m)

        a_groq = FakeAdapter("groq", bad_req)
        router, _, _, _ = self._make_router({"groq": a_groq}, slots)
        with self.assertRaises(BadRequestError):
            router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(len(a_groq.calls), 1)

    def test_09_circuit_breaker_persists_across_runs(self):
        slots = {"groq": [KeySlot("groq", "GR1", "sec", "GR1")]}
        def fail_srv(ks, m, r):
            raise TransientServerError("500", status_code=500, provider="groq", model_id=m)

        a_groq = FakeAdapter("groq", fail_srv)
        router, store, disc, _ = self._make_router({"groq": a_groq}, slots)
        # Trip circuit breaker (threshold=3)
        for _ in range(3):
            with self.assertRaises(AllModelsExhaustedError):
                router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(router.cb.get_state("groq:groq-fast"), "OPEN")

        # Simulate brand-new process loading persisted state from disk
        store2 = StateStore(self.state_path)
        router2 = ModelRouter({"groq": a_groq}, slots, store2, disc)
        calls_before = len(a_groq.calls)
        with self.assertRaises(AllModelsExhaustedError):
            router2.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi"))
        self.assertEqual(len(a_groq.calls), calls_before)  # skipped because circuit is OPEN

    def test_10_corrupted_json_or_broken_code_counts_as_failure_and_falls_back(self):
        slots = {
            "gemini": [KeySlot("gemini", "G1", "sec1", "p1")],
            "groq": [KeySlot("groq", "GR1", "sec2", "GR1")],
        }
        schema = {"type": "object", "required": ["title"], "properties": {"title": {"type": "string"}}}

        a_gem = FakeAdapter("gemini", lambda ks, m, r: ModelResponse(text="not json at all!"), models_fn=lambda ks: [
            ModelCandidate("gemini", "g-bad-json", [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value], priority=5)
        ])
        a_groq = FakeAdapter("groq", lambda ks, m, r: ModelResponse(
            text=json.dumps({"title": "ok"}) if r.json_schema else "def draw_scene(d, p, t):\n    d.ellipse([0,0,10,10], fill=(255,255,255,255))\n",
            provider="groq", model_id=m
        ), models_fn=lambda ks: [
            ModelCandidate("groq", "gr-good", [TaskType.SCRIPT.value, TaskType.DRAW_CODE.value], priority=20)
        ])
        router, _, _, _ = self._make_router({"gemini": a_gem, "groq": a_groq}, slots)

        # JSON schema validation fallback
        r1 = router.call(ModelRequest(task=TaskType.SCRIPT, prompt="hi", json_schema=schema))
        self.assertEqual(r1.provider, "groq")

        # Code execution validation fallback
        r2 = router.call(ModelRequest(task=TaskType.DRAW_CODE, prompt="draw", code_validator=validate_python_draw_code))
        self.assertEqual(r2.provider, "groq")

    def test_11_tts_fallback_chain_gemini_to_edge_tts(self):
        slots = {"gemini": [KeySlot("gemini", "G1", "sec1", "p1")]}
        a_gem = FakeAdapter("gemini", lambda ks, m, r: (_ for _ in ()).throw(
            RateLimitDailyError("TTS RPD", provider="gemini", model_id=m)
        ), models_fn=lambda ks: [
            ModelCandidate("gemini", "gemini-2.5-flash-preview-tts", [TaskType.TTS.value], supports_tts=True, priority=10)
        ])
        router, _, _, _ = self._make_router({"gemini": a_gem}, slots)
        synth = TTSSynthesizer(router, edge_voice="ar-SA-HamedNeural")

        out_file = os.path.join(self.tmp.name, "voice.mp3")
        with patch("edge_tts.Communicate") as mock_comm:
            async def fake_save(path):
                with open(path, "wb") as f:
                    f.write(b"FAKE_MP3")
            mock_comm.return_value.save = fake_save
            path, used = synth.synthesize("مرحباً بكم", out_file)

        self.assertEqual(used, "edge-tts:ar-SA-HamedNeural")
        self.assertTrue(os.path.exists(path))


if __name__ == "__main__":
    unittest.main()
