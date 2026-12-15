from __future__ import annotations
import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List
from ..models.factory import build_router
from ..notify.telegram import TelegramNotifier
from ..publish.social import SocialPublisher
from ..publish.youtube import YouTubePublisher
from ..state.topic_history import TopicHistory
from ..tts.synthesizer import TTSSynthesizer
from .longform import advance_weekly_longform
from .renderer import render_video
from .scene_drawer import generate_scene_code
from .script_writer import generate_script
from .topic_fetcher import select_topic
from .visual_critic import review_and_repair_scenes
from .word_aligner import align_script_to_audio

ALGERIA_TZ = timezone(timedelta(hours=1))


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _compute_schedule_target(now_dz: datetime) -> tuple[str | None, int | None, bool]:
    """
    If `SCHEDULE_PUBLISH_HOUR` (default 19) / `SCHEDULE_PUBLISH_MINUTE` (default 30) in Algeria TZ
    is at least 15 minutes in the future, return (yt_publish_at_utc_iso, fb_unix_ts, defer_ig=True).
    Otherwise publish immediately across all platforms.
    """
    hour = int(os.environ.get("SCHEDULE_PUBLISH_HOUR", "19"))
    minute = int(os.environ.get("SCHEDULE_PUBLISH_MINUTE", "30"))
    target_dz = now_dz.replace(hour=hour, minute=minute, second=0, microsecond=0)
    delta_sec = (target_dz - now_dz).total_seconds()
    if delta_sec >= 900:  # >= 15 minutes ahead
        target_utc = target_dz.astimezone(timezone.utc)
        return target_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), int(target_utc.timestamp()), True
    return None, None, False


def _already_published_today(history: TopicHistory, now_dz: datetime) -> bool:
    today_prefix = now_dz.strftime("run_%Y%m%d_")
    for item in history.data.get("published", []):
        if str(item.get("run_id", "")).startswith(today_prefix):
            return True
    return False


def _publish_reel_everywhere(
    video_path: str,
    title: str,
    description: str,
    privacy: str,
    yt: YouTubePublisher,
    social: SocialPublisher,
    yt_publish_at: str | None = None,
    fb_scheduled_time: int | None = None,
    defer_instagram: bool = False,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {"youtube": None, "social": []}
    if yt.is_configured():
        try:
            results["youtube"] = yt.upload(
                video_path=video_path,
                title=title,
                description=description,
                privacy_status=privacy,
                is_short=True,
                publish_at=yt_publish_at,
            )
        except Exception as e:
            results["youtube"] = {"platform": "youtube", "status": "error", "error": str(e)[:250]}
    if social.available_platforms():
        results["social"] = social.publish_all_available(
            video_path,
            f"{title}\n\n{description}",
            fb_scheduled_time=fb_scheduled_time,
            defer_instagram=defer_instagram,
        )
    return results


def run_friday_release(
    router,
    notifier: TelegramNotifier,
    publish: bool = False,
    privacy: str = "public",
    base_dir: str = "runs",
    yt_publish_at: str | None = None,
    fb_scheduled_time: int | None = None,
    defer_instagram: bool = False,
) -> str:
    """Friday-only flow: no regular daily Reel; finishes & publishes 16:9 long-form + 9:16 promo Reel."""
    res = advance_weekly_longform(router, weekday=4, base_dir=base_dir)
    longform_mp4 = res["longform_mp4"]
    promo_mp4 = res["promo_mp4"]
    lf_script = _load_json(res["longform_script_path"])
    promo_script = _load_json(res["promo_script_path"])

    if publish:
        yt = YouTubePublisher()
        social = SocialPublisher()
        long_url = ""
        if yt.is_configured():
            try:
                yt_long = yt.upload(
                    video_path=longform_mp4,
                    title=lf_script["youtube_title"],
                    description=lf_script["youtube_description"],
                    privacy_status=privacy,
                    is_short=False,
                    publish_at=yt_publish_at,
                )
                long_url = yt_long.get("url", "")
            except Exception as e:
                notifier.send(f"⚠️ تعذر رفع فيديو الجمعة الطويل على يوتيوب: {str(e)[:200]}")

        promo_desc = promo_script["youtube_description"]
        if long_url:
            promo_desc = f"شاهد الحلقة الكاملة الآن: {long_url}\n\n{promo_desc}"

        _publish_reel_everywhere(
            video_path=promo_mp4,
            title=promo_script["youtube_title"],
            description=promo_desc,
            privacy=privacy,
            yt=yt,
            social=social,
            yt_publish_at=yt_publish_at,
            fb_scheduled_time=fb_scheduled_time,
            defer_instagram=defer_instagram,
        )
        notifier.send(f"🎬 تم تجهيز وجدولة/نشر فيديو الجمعة الطويل + الريلز الترويجي!\n{lf_script['youtube_title']}\n{long_url}")
    else:
        notifier.send(f"🎬 اكتمل تجهيز فيديو الجمعة الطويل + الريلز الترويجي ({res['week_key']})")

    return longform_mp4


def run_pipeline(
    run_id: str | None = None,
    episode_num: int = 1,
    skip_critic: bool = False,
    publish: bool = False,
    privacy: str = "public",
    day_mode: str = "auto",
    now_algeria: datetime | None = None,
) -> str:
    now_dz = now_algeria or datetime.now(ALGERIA_TZ)
    weekday = now_dz.weekday()  # Monday=0 ... Friday=4 ... Sunday=6
    is_friday = (day_mode == "friday") or (day_mode == "auto" and weekday == 4)

    rid = run_id or now_dz.strftime("run_%Y%m%d_%H%M%S")
    router = build_router()
    notifier = TelegramNotifier()

    try:
        yt_publish_at, fb_scheduled_time, defer_ig = _compute_schedule_target(now_dz)
        # Friday Rule: never produce/publish a regular daily Short on Friday; only long-form + promo Reel
        if is_friday:
            return run_friday_release(
                router,
                notifier,
                publish=publish,
                privacy=privacy,
                yt_publish_at=yt_publish_at,
                fb_scheduled_time=fb_scheduled_time,
                defer_instagram=defer_ig,
            )

        history = TopicHistory()
        if publish and not run_id and os.getenv("FORCE_RUN", "").lower() != "true" and _already_published_today(history, now_dz):
            print("[Guard] Today's episode was already published. Skipping duplicate run.")
            return ""

        run_dir = os.path.join("runs", rid)
        os.makedirs(run_dir, exist_ok=True)

        # Stage 1: Topic
        p_topic = os.path.join(run_dir, "01_topic.json")
        if os.path.exists(p_topic):
            topic = _load_json(p_topic)
        else:
            print("[1/7] Selecting topic...", flush=True)
            topic = select_topic(router)
            if history.is_duplicate(topic.get("title_ar", ""), topic.get("source_url", "")):
                raise RuntimeError(f"Duplicate topic detected: {topic.get('title_ar', '')}")
            _save_json(p_topic, topic)

        # Stage 2: Script
        p_script = os.path.join(run_dir, "02_script.json")
        if os.path.exists(p_script):
            script_data = _load_json(p_script)
        else:
            print("[2/7] Generating script...", flush=True)
            script_data = generate_script(router, topic)
            _save_json(p_script, script_data)

        # Stage 3: Voiceover
        p_audio = os.path.join(run_dir, "03_audio.wav")
        if not os.path.exists(p_audio):
            full_text = "\n".join(sh["text"] for sh in script_data["shots"])
            synth = TTSSynthesizer(router)
            print("[3/7] Synthesizing voice...", flush=True)
            synth.synthesize(full_text, p_audio, gemini_voice="Kore")

        # Stage 4: Word Alignment
        p_timings = os.path.join(run_dir, "04_timings.json")
        if os.path.exists(p_timings):
            timings = _load_json(p_timings)
        else:
            groq_slots = router.slots_by_provider.get("groq", [])
            groq_key = groq_slots[0].secret if groq_slots else ""
            print("[4/7] Aligning words...", flush=True)
            timings = align_script_to_audio(script_data["shots"], p_audio, groq_api_key=groq_key)
            _save_json(p_timings, timings)

        # Stage 5: Custom Scene Drawing Code
        p_scenes = os.path.join(run_dir, "05_scenes.json")
        if os.path.exists(p_scenes):
            scenes_code = _load_json(p_scenes)
        else:
            print("[5/7] Generating scenes...", flush=True)
            scenes_code = [generate_scene_code(router, sh) for sh in timings["shots"]]
            _save_json(p_scenes, scenes_code)

        # Stage 6: Phase 3 Visual Critic & Auto-Repair
        p_critic = os.path.join(run_dir, "05b_critic.json")
        if not skip_critic and not os.path.exists(p_critic):
            print("[6/7] Running Visual Critic...", flush=True)
            critic_out = review_and_repair_scenes(router, timings, scenes_code, episode_num=episode_num)
            scenes_code = critic_out["scenes_code"]
            _save_json(p_scenes, scenes_code)
            _save_json(p_critic, critic_out["reports"])

        # Stage 7: Render Final MP4
        p_final = os.path.join(run_dir, "06_final.mp4")
        if not os.path.exists(p_final):
            print("[7/7] Rendering MP4...", flush=True)
            render_video(timings, scenes_code, p_audio, p_final, episode_num=episode_num)

        video_id = ""
        pub_url = ""
        platform_summary = []
        if publish:
            yt = YouTubePublisher()
            social = SocialPublisher()
            yt_publish_at, fb_scheduled_time, defer_ig = _compute_schedule_target(datetime.now(ALGERIA_TZ))
            pub_res = _publish_reel_everywhere(
                video_path=p_final,
                title=script_data["youtube_title"],
                description=script_data["youtube_description"],
                privacy=privacy,
                yt=yt,
                social=social,
                yt_publish_at=yt_publish_at,
                fb_scheduled_time=fb_scheduled_time,
                defer_instagram=defer_ig,
            )
            if pub_res["youtube"]:
                video_id = pub_res["youtube"].get("video_id", "")
                pub_url = pub_res["youtube"].get("url", "")
                platform_summary.append(f"YT:{pub_res['youtube'].get('status', 'ok')}")
            for s_res in pub_res.get("social", []):
                platform_summary.append(f"{s_res.get('platform')}:{s_res.get('status')}")

        history.record(
            title=topic.get("title_ar", ""),
            url=topic.get("source_url", ""),
            run_id=rid,
            video_id=video_id,
        )

        # Incremental Weekly Long-form + Promo Reel step (Sat..Thu)
        lf_status = ""
        if day_mode == "auto":
            try:
                lf_res = advance_weekly_longform(router, weekday=weekday)
                lf_status = f" | جزء الجمعة: {lf_res['stage_done']}"
            except Exception as lf_err:
                lf_status = f" | تعثر جزء الجمعة: {type(lf_err).__name__}"

        plat_txt = f" | {' / '.join(platform_summary)}" if platform_summary else ""
        msg = f"✅ Valorium video ready ({rid}): {script_data['youtube_title']}{plat_txt}{lf_status}"
        if pub_url:
            msg += f"\n🔗 {pub_url}"
        notifier.send(msg)
        return p_final

    except Exception as e:
        notifier.send(f"❌ Valorium pipeline failed ({rid}): {type(e).__name__}: {str(e)[:300]}")
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--episode", type=int, default=1)
    ap.add_argument("--skip-critic", action="store_true")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    ap.add_argument("--day-mode", default="auto", choices=["auto", "daily", "friday"])
    args = ap.parse_args()
    out = run_pipeline(
        run_id=args.run_id,
        episode_num=args.episode,
        skip_critic=args.skip_critic,
        publish=args.publish,
        privacy=args.privacy,
        day_mode=args.day_mode,
    )
    print("Generated:", out)
