"""Unit tests for claim normalization and Unicode script language detection."""

from backend.model import detect_language, language_display_name, normalize_claim_text


def test_detect_language_english_tamil_hindi() -> None:
    assert detect_language("RBI will discontinue Rs 500 notes next month.") == "en"
    assert detect_language("வெதுவெதுப்பான உப்பு தண்ணீர் குடித்தால் வைரஸ் குணமாகும்.") == "ta"
    assert detect_language("गर्म नमक का पानी पीने से वायरल बुखार ठीक हो जाता है।") == "hi"


def test_detect_language_indic_with_latin_acronym() -> None:
    assert detect_language("5ஜி டவர் கதிர்வீச்சால் பறவைகள் உயிரிழக்கின்றன.") == "ta"
    assert detect_language("5G टावरों के खतरनाक रेडिएशन से पक्षी मर रहे हैं।") == "hi"


def test_detect_language_mixed_and_unknown() -> None:
    assert detect_language("Drinking salt water cures viral — உப்பு தண்ணீர் குடித்தால் குணமாகும்") == "mixed"
    assert detect_language("12345 !!!") == "unknown"


def test_normalize_claim_text_strips_noise() -> None:
    raw = "Forwarded many times:   Check this https://spam.example.com/123 \u200b right now!  "
    assert normalize_claim_text(raw) == "Check this right now!"


def test_language_display_name() -> None:
    assert language_display_name("ta") == "Tamil"
    assert language_display_name("hi") == "Hindi"
    assert language_display_name("en") == "English"
