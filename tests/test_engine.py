"""Tests for cross-lingual FAISS fact matching, clustering, and fact promotion."""

import pytest

from backend.database import ClaimCheckRequest, FactCreateRequest, Verdict
from backend.verdict import FactCheckService


def test_cross_lingual_matching_and_clustering(test_db, fake_embedder, test_settings) -> None:
    service = FactCheckService(db=test_db, embedder=fake_embedder, settings=test_settings)
    facts_count, clusters_count = service.seed_if_empty(include_sample_rumors=False, reset=True)
    assert facts_count >= 10
    assert clusters_count == 0

    en_res = service.check_claim(
        ClaimCheckRequest(
            text="Drinking warm salt water cures viral respiratory infections.",
            source_channel="api",
            submitted_at="2026-11-24T10:00:00Z",
        )
    )
    ta_res = service.check_claim(
        ClaimCheckRequest(
            text="வெதுவெதுப்பான உப்பு தண்ணீர் குடித்தால் வைரஸ் காய்ச்சல் குணமாகும்.",
            source_channel="web",
            submitted_at="2026-11-24T12:00:00Z",
        )
    )
    hi_res = service.check_claim(
        ClaimCheckRequest(
            text="गर्म नमक का पानी पीने से वायरल बुखार ठीक हो जाता है।",
            source_channel="web",
            submitted_at="2026-11-25T09:00:00Z",
        )
    )

    assert en_res.verdict == Verdict.FALSE
    assert ta_res.verdict == Verdict.FALSE
    assert hi_res.verdict == Verdict.FALSE

    assert en_res.matched_fact is not None
    assert ta_res.matched_fact is not None
    assert hi_res.matched_fact is not None
    assert en_res.matched_fact.fact_id == ta_res.matched_fact.fact_id == hi_res.matched_fact.fact_id

    assert en_res.cluster_id is not None
    assert en_res.cluster_id == ta_res.cluster_id == hi_res.cluster_id
    assert hi_res.cluster_claim_count == 3
    assert "Matched across languages" in ta_res.explanation

    detail = test_db.get_cluster_detail(en_res.cluster_id)
    assert detail is not None
    assert detail.language_counts == {"en": 1, "ta": 1, "hi": 1}


def test_unverified_rumor_clustering_and_promotion(test_db, fake_embedder, test_settings) -> None:
    service = FactCheckService(db=test_db, embedder=fake_embedder, settings=test_settings)
    service.seed_if_empty(include_sample_rumors=False, reset=True)

    res_en = service.check_claim(
        ClaimCheckRequest(
            text="Free metro rides for students every Sunday starting next week!",
            source_channel="web",
        )
    )
    res_ta = service.check_claim(
        ClaimCheckRequest(
            text="ஒவ்வொரு ஞாயிற்றுக்கிழமையும் மாணவர்களுக்கு இலவச மெட்ரோ பயணம்!",
            source_channel="web",
        )
    )

    assert res_en.verdict == Verdict.UNVERIFIED
    assert res_ta.verdict == Verdict.UNVERIFIED
    assert res_en.cluster_id == res_ta.cluster_id
    assert res_ta.cluster_claim_count == 2

    new_fact = service.add_fact(
        FactCreateRequest(
            claim="Metro rail announces free Sunday rides for all students.",
            verdict=Verdict.FALSE,
            explanation="Metro rail management confirmed no free Sunday travel policy has been announced.",
            source_name="Metro Official Clarification",
            source_url="https://example.org/metro-clarification",
            category="Transport",
        )
    )

    promoted_cluster = test_db.get_cluster_detail(res_en.cluster_id)
    assert promoted_cluster is not None
    assert promoted_cluster.verdict == Verdict.FALSE
    assert promoted_cluster.matched_fact_id == new_fact.id


def test_rejects_too_short_claim(test_db, fake_embedder, test_settings) -> None:
    service = FactCheckService(db=test_db, embedder=fake_embedder, settings=test_settings)
    with pytest.raises(ValueError):
        service.check_claim(ClaimCheckRequest(text="   https://example.com  "))
