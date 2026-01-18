"""Notification system for pipeline events."""

import json
from typing import Any

import httpx

from src.config.logging_config import get_logger

logger = get_logger(__name__)


async def send_slack_notification(
    webhook_url: str,
    message: str,
    channel: str | None = None,
    severity: str = "info",
) -> bool:
    """Send a notification to Slack via webhook."""
    color_map = {"info": "#36a64f", "warning": "#ff9900", "error": "#ff0000"}
    payload = {
        "attachments": [{
            "color": color_map.get(severity, "#36a64f"),
            "text": message,
            "footer": "LLM Data Pipeline",
        }]
    }
    if channel:
        payload["channel"] = channel
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(webhook_url, json=payload)
            response.raise_for_status()
            logger.info("slack_notification_sent", severity=severity)
            return True
    except Exception as e:
        logger.error("slack_notification_failed", error=str(e))
        return False


async def send_email_notification(
    smtp_host: str,
    smtp_port: int,
    from_addr: str,
    to_addrs: list[str],
    subject: str,
    body: str,
    username: str = "",
    password: str = "",
) -> bool:
    """Send an email notification via SMTP."""
    import smtplib
    from email.mime.text import MIMEText

    msg = MIMEText(body)
    msg["Subject"] = subject
    msg["From"] = from_addr
    msg["To"] = ", ".join(to_addrs)
    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            if username and password:
                server.starttls()
                server.login(username, password)
            server.sendmail(from_addr, to_addrs, msg.as_string())
        logger.info("email_notification_sent", to=to_addrs)
        return True
    except Exception as e:
        logger.error("email_notification_failed", error=str(e))
        return False


class NotificationManager:
    """Manage notifications for pipeline events."""

    def __init__(
        self,
        slack_webhook: str = "",
        email_config: dict[str, Any] | None = None,
    ) -> None:
        self.slack_webhook = slack_webhook
        self.email_config = email_config or {}

    async def notify_completion(self, pipeline_name: str, result: dict) -> None:
        message = f"Pipeline '{pipeline_name}' completed successfully.\nResult: {json.dumps(result, default=str)}"
        if self.slack_webhook:
            await send_slack_notification(self.slack_webhook, message, severity="info")

    async def notify_failure(self, pipeline_name: str, error: str) -> None:
        message = f"Pipeline '{pipeline_name}' FAILED.\nError: {error}"
        if self.slack_webhook:
            await send_slack_notification(self.slack_webhook, message, severity="error")

    async def notify_quality_breach(self, dataset: str, score: float, threshold: float) -> None:
        message = f"Quality threshold breach for dataset '{dataset}': {score:.3f} < {threshold:.3f}"
        if self.slack_webhook:
            await send_slack_notification(self.slack_webhook, message, severity="warning")
