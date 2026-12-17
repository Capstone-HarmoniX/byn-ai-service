"""Forward customer complaints to the owner through a Telegram bot."""

import logging
import os
import re

import httpx2

from .llm import redact_contact

logger = logging.getLogger(__name__)
TELEGRAM_URL = "https://api.telegram.org"
TIMEOUT_SECONDS = 5.0
# The token becomes part of the URL, so anything else is refused.
TOKEN = re.compile(r"\d+:[A-Za-z0-9_-]+")
CHAT_ID = re.compile(r"-?\d+")


def telegram_settings() -> tuple[str, str] | None:
    """Bot token and owner chat ID, or None when forwarding is turned off."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_OWNER_CHAT_ID", "").strip()
    if not token and not chat_id:
        return None
    if not TOKEN.fullmatch(token) or not CHAT_ID.fullmatch(chat_id):
        raise ValueError("Check TELEGRAM_BOT_TOKEN and TELEGRAM_OWNER_CHAT_ID")
    return token, chat_id


def forward_complaint(question: str) -> bool:
    """True only when Telegram confirms the message. Never log the URL: it holds the token."""
    try:
        settings = telegram_settings()
        if settings is None:
            logger.warning("complaint not forwarded: Telegram is not configured")
            return False
        token, chat_id = settings
        response = httpx2.post(
            f"{TELEGRAM_URL}/bot{token}/sendMessage",
            json={
                "chat_id": chat_id,
                "text": f"Keluhan baru dari chatbot BYN:\n\n{redact_contact(question)}",
            },
            timeout=TIMEOUT_SECONDS,
        )
        if response.status_code == 200 and response.json().get("ok") is True:
            return True
        logger.error("complaint not forwarded: Telegram HTTP %d", response.status_code)
    except (httpx2.HTTPError, ValueError, AttributeError) as error:
        logger.error("complaint not forwarded (%s)", type(error).__name__)
    return False
