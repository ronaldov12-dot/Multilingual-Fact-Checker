"""FastAPI integration tests and frontend static serving checks."""

from fastapi.testclient import TestClient

from backend.main import create_app


def test_api_and_frontend_end_to_end(test_db, fake_embedder, test_settings) -> None:
    app = create_app(
        db=test_db,
        embedder=fake_embedder,
        settings=test_settings,
        auto_seed=True,
    )

    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "Multilingual Fact-Checker" in html_resp.text
        assert 'id="filter-fact-search"' in html_resp.text
        assert 'id="chart-channels"' in html_resp.text
        assert client.get("/style.css").status_code == 200
        js_resp = client.get("/script.js")
        assert js_resp.status_code == 200
        assert "renderFactsTable" in js_resp.text

        health = client.get("/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["total_facts"] >= 10
        assert health_data["total_clusters"] >= 3

        check_resp = client.post(
            "/check-claim",
            json={
                "text": "अगले महीने से 500 रुपये के नोट बंद होने जा रहे हैं।",
                "source_channel": "api",
                "record_claim": True,
            },
        )
        assert check_resp.status_code == 200
        body = check_resp.json()
        assert body["detected_language"] == "hi"
        assert body["verdict"] == "false"
        assert body["matched_fact"]["fact_id"] == "fact-002"
        assert body["cluster_id"] is not None

        cluster_resp = client.get(f"/clusters/{body['cluster_id']}")
        assert cluster_resp.status_code == 200
        cluster_data = cluster_resp.json()
        assert cluster_data["claim_count"] >= 2

        missing_cluster = client.get("/clusters/cluster-does-not-exist")
        assert missing_cluster.status_code == 404

        add_resp = client.post(
            "/facts",
            json={
                "claim": "State electricity board waived all pending household power bills for 2026.",
                "verdict": "false",
                "explanation": "No blanket bill waiver order has been issued by the electricity board.",
                "source_name": "State Fact Check",
                "source_url": "https://example.org/power-factcheck",
                "category": "Governance",
            },
        )
        assert add_resp.status_code == 201
        assert add_resp.json()["verdict"] == "false"

        analytics_resp = client.get("/analytics")
        assert analytics_resp.status_code == 200
        analytics = analytics_resp.json()
        assert analytics["total_claims"] >= 13
        assert len(analytics["timeline"]) >= 1
