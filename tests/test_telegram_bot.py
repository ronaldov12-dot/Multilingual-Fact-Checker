"""Unit tests for the Telegram bot formatting and application wiring."""

from telegram_bot import build_bot_application, format_trending_reply, format_verdict_reply


def test_format_verdict_reply_with_matched_fact() -> None:
    reply = format_verdict_reply(
        {
            "verdict": "false",
            "detected_language": "ta",
            "confidence": 0.9023,
            "explanation": "Medical authorities confirm this is false.",
            "matched_fact": {
                "claim": "Salt water cures viral respiratory infections.",
                "source_name": "WHO Mythbusters",
                "source_url": "https://www.who.int/",
            },
            "cluster_id": "cluster-1234",
            "cluster_claim_count": 4,
        }
    )
    assert "Verdict: [FALSE]" in reply
    assert "Language: Tamil | Confidence: 90%" in reply
    assert "Matched Fact: Salt water cures viral respiratory infections." in reply
    assert "Rumor Cluster: cluster-1234 (reported 4 time(s))" in reply


def test_format_verdict_reply_with_live_evidence_fallback() -> None:
    reply = format_verdict_reply(
        {
            "verdict": "unverified",
            "detected_language": "en",
            "confidence": 0.51,
            "explanation": "No pre-verified fact matched; queried live sources.",
            "matched_fact": None,
            "live_evidence": [
                {
                    "title": "Stony Brook University",
                    "source_name": "Wikipedia (EN)",
                    "source_url": "https://en.wikipedia.org/wiki/Stony_Brook_University",
                }
            ],
            "cluster_id": "cluster-abcd",
            "cluster_claim_count": 1,
        }
    )
    assert "Verdict: [UNVERIFIED]" in reply
    assert "Live Reference: Stony Brook University" in reply
    assert "Wikipedia (EN)" in reply


def test_format_trending_reply_and_bot_build() -> None:
    assert "No rumor clusters tracked yet" in format_trending_reply([])
    trending = format_trending_reply(
        [
            {
                "verdict": "false",
                "claim_count": 5,
                "language_counts": {"en": 2, "ta": 2, "hi": 1},
                "representative_claim": "Drinking warm salt water cures viral fever.",
            }
        ]
    )
    assert "[FALSE] (5 reports" in trending
    assert "Tamil:2" in trending

    app = build_bot_application("123456:TEST_TOKEN_FORMAT", "http://127.0.0.1:8000")
    assert len(app.handlers[0]) == 5
