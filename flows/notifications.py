"""Discord webhook notification helper for Prefect flows."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import requests

from src.config import get_settings

logger = logging.getLogger(__name__)

_STATUS_COLORS = {
    "success": 0x22C55E,
    "failure": 0xEF4444,
    "info": 0x3B82F6,
}


def send_discord_notification(
    title: str,
    message: str,
    status: str = "info",
    webhook_url: str | None = None,
    timeout: float = 10.0,
) -> bool:
    """Post a formatted embed to Discord if DISCORD_WEBHOOK_URL is configured.

    Returns True when a notification is delivered, False when skipped or failed.
    Never raises so notification errors do not break offline/CI runs.
    """
    url = (webhook_url if webhook_url is not None else get_settings().discord_webhook_url).strip()
    if not url:
        logger.info("DISCORD_WEBHOOK_URL not set; skipping notification (%s).", title)
        return False

    payload = {
        "username": "AlphaFlow MLOps",
        "embeds": [
            {
                "title": title,
                "description": message[:4000],
                "color": _STATUS_COLORS.get(status.lower(), _STATUS_COLORS["info"]),
                "timestamp": datetime.now(UTC).isoformat(),
                "footer": {"text": "AlphaFlow — CS351 PSX KSE-100 MLOps Pipeline"},
            }
        ],
    }
    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        logger.info("Sent Discord notification: %s", title)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to send Discord notification (%s): %s", title, exc)
        return False
