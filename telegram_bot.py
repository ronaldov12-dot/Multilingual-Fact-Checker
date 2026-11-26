"""Telegram bot interface for submitting multilingual claims and viewing trending rumors."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx
from telegram import Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from backend.model import get_settings, language_display_name

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

_VERDICT_BADGES = {
    "true": "TRUE",
    "false": "FALSE",
    "misleading": "MISLEADING",
    "unverified": "UNVERIFIED",
}


def format_verdict_reply(result: dict[str, Any]) -> str:
    """Format a FastAPI /check-claim JSON payload into a readable Telegram reply."""
    verdict_raw = str(result.get("verdict", "unverified")).lower()
    badge = _VERDICT_BADGES.get(verdict_raw, verdict_raw.upper())
    lang = language_display_name(str(result.get("detected_language", "unknown")))
    confidence = float(result.get("confidence", 0.0))
    explanation = str(result.get("explanation", ""))
    cluster_id = result.get("cluster_id")
    cluster_count = int(result.get("cluster_claim_count", 0))
    matched_fact = result.get("matched_fact")

    lines = [
        f"Verdict: [{badge}]",
        f"Language: {lang} | Confidence: {confidence:.0%}",
        "",
        explanation,
    ]

    if matched_fact:
        lines.extend(
            [
                "",
                f"Matched Fact: {matched_fact.get('claim')}",
                f"Source: {matched_fact.get('source_name')} - {matched_fact.get('source_url')}",
            ]
        )
    else:
        live_items = result.get("live_evidence") or []
        if live_items:
            top_live = live_items[0]
            lines.extend(
                [
                    "",
                    f"Live Reference: {top_live.get('title')}",
                    f"Source: {top_live.get('source_name')} - {top_live.get('source_url')}",
                ]
            )

    if cluster_id:
        lines.extend(
            [
                "",
                f"Rumor Cluster: {cluster_id} (reported {cluster_count} time(s))",
            ]
        )

    return "\n".join(lines)


def format_trending_reply(clusters: list[dict[str, Any]]) -> str:
    """Format top active rumor clusters into a Telegram digest."""
    if not clusters:
        return "No rumor clusters tracked yet. Forward any claim to start tracking!"

    lines = ["Top Active Rumor Clusters Across Languages:", ""]
    for idx, cluster in enumerate(clusters[:5], start=1):
        verdict = str(cluster.get("verdict", "unverified")).upper()
        count = cluster.get("claim_count", 0)
        langs = ", ".join(
            f"{language_display_name(k)}:{v}"
            for k, v in sorted((cluster.get("language_counts") or {}).items())
        )
        rep = str(cluster.get("representative_claim", ""))
        if len(rep) > 100:
            rep = rep[:97] + "..."
        lines.append(f"{idx}. [{verdict}] ({count} reports | {langs})")
        lines.append(f'   "{rep}"')
    return "\n".join(lines)


async def submit_claim_to_api(api_base_url: str, text: str) -> dict[str, Any]:
    """Send a claim submitted in Telegram to the FastAPI /check-claim endpoint."""
    async with httpx.AsyncClient(timeout=35.0) as client:
        response = await client.post(
            f"{api_base_url.rstrip('/')}/check-claim",
            json={
                "text": text,
                "source_channel": "telegram",
                "record_claim": True,
                "use_live_search": True,
            },
        )
        response.raise_for_status()
        return response.json()


async def fetch_clusters_from_api(api_base_url: str) -> list[dict[str, Any]]:
    """Fetch top rumor clusters from the FastAPI /clusters endpoint."""
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(
            f"{api_base_url.rstrip('/')}/clusters",
            params={"limit": 5},
        )
        response.raise_for_status()
        return response.json()


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /start command."""
    if update.message is None:
        return
    await update.message.reply_text(
        "Welcome to the Multilingual Fact-Check & Rumor Tracker Bot!\n\n"
        "Forward or paste any claim in English, Tamil (தமிழ்), or Hindi (हिन्दी) to verify it.\n\n"
        "Commands:\n"
        "/check <claim> - Check a claim explicitly\n"
        "/trending - View top viral rumor clusters across languages\n"
        "/help - Usage guide"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /help command."""
    if update.message is None:
        return
    await update.message.reply_text(
        "How to use this bot:\n"
        "1. Paste or forward any message in English, Tamil, or Hindi.\n"
        "2. Or run /check <your claim text>.\n"
        "3. Use /trending to see which rumors are spreading across languages."
    )


async def trending_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /trending command by querying FastAPI /clusters."""
    if update.message is None:
        return
    api_url = context.bot_data.get("api_base_url", "http://127.0.0.1:8000")
    try:
        clusters = await fetch_clusters_from_api(api_url)
        await update.message.reply_text(format_trending_reply(clusters))
    except Exception as exc:
        logger.exception("Failed to fetch trending clusters: %s", exc)
        await update.message.reply_text(
            f"Unable to reach the Fact-Check API at {api_url}. Make sure FastAPI is running."
        )


async def check_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle /check <claim> command."""
    if update.message is None:
        return
    claim_text = " ".join(context.args).strip() if context.args else ""
    if len(claim_text) < 3:
        await update.message.reply_text("Usage: /check <claim text in English, Tamil, or Hindi>")
        return
    await _handle_claim_text(update, context, claim_text)


async def text_message_handler(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle plain text or forwarded messages as fact-check submissions."""
    if update.message is None or not update.message.text:
        return
    claim_text = update.message.text.strip()
    if len(claim_text) < 3:
        await update.message.reply_text("Please send a longer claim (at least 3 characters).")
        return
    await _handle_claim_text(update, context, claim_text)


async def _handle_claim_text(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    claim_text: str,
) -> None:
    assert update.message is not None
    api_url = context.bot_data.get("api_base_url", "http://127.0.0.1:8000")
    try:
        result = await submit_claim_to_api(api_url, claim_text)
        await update.message.reply_text(format_verdict_reply(result))
    except httpx.HTTPStatusError as exc:
        logger.warning("API rejected claim: %s", exc.response.text)
        await update.message.reply_text(f"Could not verify claim: {exc.response.text}")
    except Exception as exc:
        logger.exception("Fact-check request failed: %s", exc)
        await update.message.reply_text(
            f"Error connecting to the Fact-Check API at {api_url}. Make sure FastAPI is running."
        )


def build_bot_application(token: str, api_base_url: str) -> Application:
    """Construct the python-telegram-bot Application with handlers."""
    app = ApplicationBuilder().token(token).build()
    app.bot_data["api_base_url"] = api_base_url
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(CommandHandler("trending", trending_command))
    app.add_handler(CommandHandler("check", check_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message_handler))
    return app


def main() -> None:
    """Run the Telegram bot polling loop."""
    settings = get_settings()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token or token == "your_telegram_bot_token_here":
        raise SystemExit(
            "Missing TELEGRAM_BOT_TOKEN. Set it in .env or environment variables before running the bot."
        )
    api_base_url = os.getenv(
        "API_BASE_URL",
        f"http://{settings.api_host}:{settings.api_port}",
    )
    application = build_bot_application(token=token, api_base_url=api_base_url)
    logger.info("Starting Telegram bot connected to API at %s", api_base_url)
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
