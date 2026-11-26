"""Offline unit & API tests for live RSS ingestion, Wikipedia lookup, and auto-learning."""

from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from backend.database import ClaimCheckRequest, Verdict
from backend.main import create_app
from backend.model import Settings
from backend.verdict import (
    FactCheckService,
    LiveEvidenceRetriever,
    extract_search_query,
    infer_verdict_from_text,
)


def _build_mock_client() -> httpx.Client:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0">
      <channel>
        <title>Mock Fact Check Feed</title>
        <item>
          <title>Fake viral message claims free metro train rides for students every Sunday</title>
          <link>https://www.altnews.in/fake-metro-sunday-rides/</link>
          <description>Fact Check: Metro officials debunked the hoax promising free metro rides for students every Sunday.</description>
          <pubDate>Thu, 26 Nov 2026 08:00:00 GMT</pubDate>
          <source url="https://www.altnews.in">Alt News</source>
        </item>
      </channel>
    </rss>"""

    wiki_json = {
        "query": {
            "search": [
                {
                    "title": "Stony Brook University",
                    "snippet": "Stony Brook University is a public research university in Stony Brook, New York.",
                }
            ]
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "altnews.in" in url or "news.google.com" in url:
            return httpx.Response(200, text=rss_xml)
        if "wikipedia.org" in url:
            return httpx.Response(200, json=wiki_json)
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_live_query_and_verdict_inference() -> None:
    assert extract_search_query("is getting seat on the stony brooks usa is very hard") == "seat stony brooks usa hard"
    assert infer_verdict_from_text("Fake news: old video shared with false claim") == Verdict.FALSE
    assert infer_verdict_from_text("Viral post is misleading and out of context") == Verdict.MISLEADING


def test_live_rss_ingestion_and_cluster_promotion(test_db, fake_embedder, test_settings: Settings) -> None:
    retriever = LiveEvidenceRetriever(client=_build_mock_client())
    service = FactCheckService(
        db=test_db,
        embedder=fake_embedder,
        settings=test_settings,
        retriever=retriever,
    )
    service.seed_if_empty(include_sample_rumors=False, reset=True)

    unverified_res = service.check_claim(
        ClaimCheckRequest(
            text="Free metro rides for students every Sunday!",
            source_channel="web",
            use_live_search=False,
        )
    )
    assert unverified_res.verdict == Verdict.UNVERIFIED

    ingest = service.ingest_live_fact_checks(limit_per_feed=5)
    assert ingest.added_count == 1
    assert ingest.skipped_duplicates >= 1
    assert ingest.promoted_clusters == 1

    promoted = test_db.get_cluster_detail(unverified_res.cluster_id)
    assert promoted is not None
    assert promoted.verdict == Verdict.FALSE

    second_ingest = service.ingest_live_fact_checks(limit_per_feed=5)
    assert second_ingest.added_count == 0


def test_live_search_returns_wikipedia_and_autolearns(test_db, fake_embedder, test_settings: Settings) -> None:
    live_settings = Settings(
        embedding_model=test_settings.embedding_model,
        fact_match_threshold=0.70,
        cluster_match_threshold=0.70,
        database_path=test_settings.database_path,
        faiss_index_dir=test_settings.faiss_index_dir,
        enable_live_search=True,
        seed_facts_path=test_settings.seed_facts_path,
        seed_rumors_path=test_settings.seed_rumors_path,
    )
    retriever = LiveEvidenceRetriever(client=_build_mock_client())
    service = FactCheckService(
        db=test_db,
        embedder=fake_embedder,
        settings=live_settings,
        retriever=retriever,
    )
    service.seed_if_empty(include_sample_rumors=False, reset=True)

    wiki_res = service.check_claim(
        ClaimCheckRequest(
            text="Getting seat at Stony Brook University USA",
            source_channel="web",
            use_live_search=True,
        )
    )
    assert wiki_res.verdict == Verdict.UNVERIFIED
    assert any(item.provider == "wikipedia" for item in wiki_res.live_evidence)

    auto_res = service.check_claim(
        ClaimCheckRequest(
            text="Free metro train rides for students every Sunday!",
            source_channel="api",
            use_live_search=True,
        )
    )
    assert auto_res.verdict == Verdict.FALSE
    assert auto_res.auto_learned_fact is True
    assert auto_res.matched_fact is not None

    app = create_app(
        db=test_db,
        embedder=fake_embedder,
        settings=live_settings,
        auto_seed=False,
        retriever=retriever,
    )
    with TestClient(app) as client:
        resp = client.post("/ingest-live")
        assert resp.status_code == 200
        assert "fetched_count" in resp.json()
