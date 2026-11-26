"""Unit tests for the cross-lingual benchmark runner and metric calculations."""

from backend.database import Verdict
from tests.benchmark import BENCHMARK_CASES, BenchmarkCase, compute_classification_metrics, run_benchmark


def test_compute_classification_metrics() -> None:
    sample_records = [
        {
            "language": "en",
            "topic_group": "salt_water",
            "expected_verdict": "false",
            "predicted_verdict": "false",
            "expected_fact_id": "fact-001",
            "predicted_fact_id": "fact-001",
            "cluster_id": "c1",
            "latency_ms": 12.0,
        },
        {
            "language": "ta",
            "topic_group": "salt_water",
            "expected_verdict": "false",
            "predicted_verdict": "false",
            "expected_fact_id": "fact-001",
            "predicted_fact_id": "fact-001",
            "cluster_id": "c1",
            "latency_ms": 18.0,
        },
        {
            "language": "hi",
            "topic_group": "metro",
            "expected_verdict": "unverified",
            "predicted_verdict": "unverified",
            "expected_fact_id": None,
            "predicted_fact_id": None,
            "cluster_id": "c2",
            "latency_ms": 15.0,
        },
    ]

    metrics = compute_classification_metrics(sample_records)
    assert metrics["verdict_accuracy"] == 1.0
    assert metrics["fact_retrieval_accuracy"] == 1.0
    assert metrics["match_detection"]["f1"] == 1.0
    assert metrics["clustering"]["cluster_merge_rate"] == 1.0
    assert metrics["clustering"]["cluster_purity"] == 1.0


def test_run_benchmark_with_deterministic_embedder(fake_embedder, test_settings) -> None:
    subset = [c for c in BENCHMARK_CASES if c.topic_group in ("salt_water", "rs500_ban", "metro_free")]
    assert len(subset) == 9
    metrics, records = run_benchmark(cases=subset, embedder=fake_embedder, settings=test_settings)
    assert len(records) == 9
    assert metrics["verdict_accuracy"] == 1.0
    assert metrics["clustering"]["cluster_merge_rate"] == 1.0
