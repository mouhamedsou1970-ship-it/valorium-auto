from __future__ import annotations
import os
import requests


class TelegramNotifier:
    """Sends alerts via Telegram Bot API using secrets from environment only."""

    def __init__(self, bot_token: str | None = None, chat_id: str | None = None):
        self.bot_token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID", "")).strip()

    def _resolve_chat_id(self) -> str:
        if self.chat_id:
            return self.chat_id
        if not self.bot_token:
            return ""
        try:
            r = requests.get(f"https://api.telegram.org/bot{self.bot_token}/getUpdates", timeout=10)
            if r.status_code == 200:
                results = r.json().get("result", [])
                for upd in reversed(results):
                    msg = upd.get("message") or upd.get("channel_post") or {}
                    cid = msg.get("chat", {}).get("id")
                    if cid:
                        self.chat_id = str(cid)
                        return self.chat_id
        except Exception:
            pass
        return ""

    def send(self, message: str) -> bool:
        if not self.bot_token:
            return False
        cid = self._resolve_chat_id()
        if not cid:
            return False
        try:
            r = requests.post(
                f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                json={"chat_id": cid, "text": message[:4000]},
                timeout=10,
            )
            return r.status_code == 200
        except Exception:
            return False
