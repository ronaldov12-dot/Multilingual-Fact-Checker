"""Cross-lingual accuracy, precision/recall/F1, clustering purity, and latency benchmark.

Run with:
    python -m tests.benchmark
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import ClaimCheckRequest, RumorDatabase, Verdict
from backend.model import EmbedderProtocol, Settings, get_settings, language_display_name
from backend.verdict import FactCheckService


@dataclass(frozen=True)
class BenchmarkCase:
    """A single labeled multilingual test claim."""

    text: str
    language: str
    expected_verdict: Verdict
    expected_fact_id: str | None
    topic_group: str


BENCHMARK_CASES: list[BenchmarkCase] = [
    # --- Positive cross-lingual matches against verified_facts.json ---
    BenchmarkCase("Drinking hot salt water cures viral fever and respiratory infections.", "en", Verdict.FALSE, "fact-001", "salt_water"),
    BenchmarkCase("வெதுவெதுப்பான உப்பு தண்ணீர் குடித்தால் வைரஸ் காய்ச்சல் குணமாகும்.", "ta", Verdict.FALSE, "fact-001", "salt_water"),
    BenchmarkCase("गर्म नमक का पानी पीने से वायरल बुखार ठीक हो जाता है।", "hi", Verdict.FALSE, "fact-001", "salt_water"),
    BenchmarkCase("RBI is going to ban Rs 500 notes starting next month.", "en", Verdict.FALSE, "fact-002", "rs500_ban"),
    BenchmarkCase("அடுத்த மாதம் முதல் 500 ரூபாய் நோட்டுகள் செல்லாது என ரிசர்வ் வங்கி அறிவிப்பு.", "ta", Verdict.FALSE, "fact-002", "rs500_ban"),
    BenchmarkCase("अगले महीने से 500 रुपये के नोट बंद होने जा रहे हैं, आरबीआई ने नया आदेश जारी किया है।", "hi", Verdict.FALSE, "fact-002", "rs500_ban"),
    BenchmarkCase("Eating raw garlic and turmeric milk prevents dengue fever completely.", "en", Verdict.MISLEADING, "fact-003", "dengue_garlic"),
    BenchmarkCase("பூண்டு மற்றும் மஞ்சள் பால் குடித்தால் டெங்கு காய்ச்சல் வராது.", "ta", Verdict.MISLEADING, "fact-003", "dengue_garlic"),
    BenchmarkCase("कच्चा लहसुन और हल्दी वाला दूध पीने से डेंगू पूरी तरह ठीक हो जाता है।", "hi", Verdict.MISLEADING, "fact-003", "dengue_garlic"),
    BenchmarkCase("Government declared a public holiday for all schools and colleges tomorrow.", "en", Verdict.FALSE, "fact-004", "school_holiday"),
    BenchmarkCase("நாளை அனைத்து பள்ளிகளுக்கும் கல்லூரிகளுக்கும் அரசு விடுமுறை அறிவித்துள்ளது.", "ta", Verdict.FALSE, "fact-004", "school_holiday"),
    BenchmarkCase("सरकार ने कल सभी स्कूलों और कॉलेजों में सार्वजनिक छुट्टी की घोषणा की है।", "hi", Verdict.FALSE, "fact-004", "school_holiday"),
    BenchmarkCase("5G towers emit radiation that causes bird deaths in cities.", "en", Verdict.FALSE, "fact-009", "5g_birds"),
    BenchmarkCase("5G டவர் கதிர்வீச்சால் பறவைகள் உயிரிழக்கின்றன.", "ta", Verdict.FALSE, "fact-009", "5g_birds"),
    BenchmarkCase("5G टावरों के खतरनाक रेडिएशन से शहरों में पक्षी मर रहे हैं।", "hi", Verdict.FALSE, "fact-009", "5g_birds"),
    BenchmarkCase("Central government is giving free solar panels and Rs 15000 cash to everyone.", "en", Verdict.MISLEADING, "fact-006", "free_solar"),
    BenchmarkCase("மத்திய அரசு அனைவருக்கும் இலவச சோலார் பேனல் மற்றும் 15000 ரூபாய் தருகிறது.", "ta", Verdict.MISLEADING, "fact-006", "free_solar"),
    BenchmarkCase("सरकार हर नागरिक को मुफ्त सोलर पैनल और 15000 रुपये नकद दे रही है।", "hi", Verdict.MISLEADING, "fact-006", "free_solar"),
    # --- Negative / unverified emerging rumors (should NOT match verified facts) ---
    BenchmarkCase("Free metro rides for students every Sunday starting next week!", "en", Verdict.UNVERIFIED, None, "metro_free"),
    BenchmarkCase("அடுத்த வாரம் முதல் ஒவ்வொரு ஞாயிற்றுக்கிழமையும் மாணவர்களுக்கு இலவச மெட்ரோ பயணம்!", "ta", Verdict.UNVERIFIED, None, "metro_free"),
    BenchmarkCase("अगले सप्ताह से हर रविवार को छात्रों के लिए मेट्रो यात्रा मुफ्त होगी!", "hi", Verdict.UNVERIFIED, None, "metro_free"),
    BenchmarkCase("Getting admission seat at Stony Brook University USA requires strong GPA.", "en", Verdict.UNVERIFIED, None, "stony_brook"),
    BenchmarkCase("சென்னை மெட்ரோ ரயில் இரண்டாம் கட்டப் பணிகள் விரைவில் தொடங்கும்.", "ta", Verdict.UNVERIFIED, None, "chennai_metro_p2"),
    BenchmarkCase("भारत में नई बुलेट ट्रेन परियोजना का परीक्षण अगले साल शुरू होगा।", "hi", Verdict.UNVERIFIED, None, "bullet_train"),
]


def compute_classification_metrics(records: list[dict]) -> dict[str, object]:
    """Compute precision, recall, F1, retrieval accuracy, and cluster purity from run records."""
    total = len(records)
    if total == 0:
        return {"total": 0}

    tp = fp = fn = tn = 0
    verdict_correct = 0
    fact_id_correct = 0
    fact_id_total = 0

    per_lang: dict[str, dict[str, int]] = {}
    topic_to_clusters: dict[str, set[str]] = {}
    cluster_to_topics: dict[str, set[str]] = {}

    for rec in records:
        lang = rec["language"]
        per_lang.setdefault(lang, {"total": 0, "verdict_correct": 0, "fact_correct": 0, "fact_total": 0})
        per_lang[lang]["total"] += 1

        exp_is_match = rec["expected_fact_id"] is not None
        pred_is_match = rec["predicted_fact_id"] is not None

        if exp_is_match and pred_is_match:
            tp += 1
        elif not exp_is_match and pred_is_match:
            fp += 1
        elif exp_is_match and not pred_is_match:
            fn += 1
        else:
            tn += 1

        if rec["predicted_verdict"] == rec["expected_verdict"]:
            verdict_correct += 1
            per_lang[lang]["verdict_correct"] += 1

        if exp_is_match:
            fact_id_total += 1
            per_lang[lang]["fact_total"] += 1
            if rec["predicted_fact_id"] == rec["expected_fact_id"]:
                fact_id_correct += 1
                per_lang[lang]["fact_correct"] += 1

        cid = rec["cluster_id"]
        topic = rec["topic_group"]
        if cid:
            topic_to_clusters.setdefault(topic, set()).add(cid)
            cluster_to_topics.setdefault(cid, set()).add(topic)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    multi_lang_topics = [
        t for t in topic_to_clusters
        if sum(1 for r in records if r["topic_group"] == t) > 1
    ]
    merged_cleanly = sum(1 for t in multi_lang_topics if len(topic_to_clusters[t]) == 1)
    pure_clusters = sum(1 for topics in cluster_to_topics.values() if len(topics) == 1)

    latencies = sorted(rec["latency_ms"] for rec in records)
    p95_idx = min(len(latencies) - 1, int(0.95 * len(latencies)))

    lang_summary = {}
    for lang, stats in sorted(per_lang.items()):
        lang_summary[lang] = {
            "total": stats["total"],
            "verdict_accuracy": round(stats["verdict_correct"] / stats["total"], 4),
            "fact_retrieval_accuracy": (
                round(stats["fact_correct"] / stats["fact_total"], 4)
                if stats["fact_total"]
                else None
            ),
        }

    return {
        "total_cases": total,
        "verdict_accuracy": round(verdict_correct / total, 4),
        "fact_retrieval_accuracy": round(fact_id_correct / fact_id_total, 4) if fact_id_total else 0.0,
        "match_detection": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "clustering": {
            "multi_lingual_topics": len(multi_lang_topics),
            "merged_into_single_cluster": merged_cleanly,
            "cluster_merge_rate": (
                round(merged_cleanly / len(multi_lang_topics), 4)
                if multi_lang_topics
                else 1.0
            ),
            "pure_clusters": pure_clusters,
            "total_clusters_formed": len(cluster_to_topics),
            "cluster_purity": (
                round(pure_clusters / len(cluster_to_topics), 4)
                if cluster_to_topics
                else 1.0
            ),
        },
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 2),
            "p95": round(latencies[p95_idx], 2),
        },
        "per_language": lang_summary,
    }


def run_benchmark(
    cases: list[BenchmarkCase] = BENCHMARK_CASES,
    embedder: EmbedderProtocol | None = None,
    settings: Settings | None = None,
) -> tuple[dict[str, object], list[dict]]:
    """Run all benchmark cases in an isolated temporary SQLite/FAISS workspace."""
    base_settings = settings or get_settings()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        bench_settings = Settings(
            embedding_model=base_settings.embedding_model,
            fact_match_threshold=base_settings.fact_match_threshold,
            cluster_match_threshold=base_settings.cluster_match_threshold,
            database_path=tmp_path / "bench.db",
            faiss_index_dir=tmp_path / "faiss",
            enable_live_search=False,
            seed_facts_path=base_settings.seed_facts_path,
            seed_rumors_path=base_settings.seed_rumors_path,
        )
        db = RumorDatabase(bench_settings.database_path)
        service = FactCheckService(db=db, embedder=embedder, settings=bench_settings)
        service.seed_if_empty(include_sample_rumors=False, reset=True)

        # Warm up embedding model once so latency reflects steady-state inference.
        _ = service.embedder.encode(["warmup"])

        records: list[dict] = []
        for case in cases:
            start = time.perf_counter()
            res = service.check_claim(
                ClaimCheckRequest(
                    text=case.text,
                    source_channel="benchmark",
                    record_claim=True,
                    use_live_search=False,
                )
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            records.append(
                {
                    "text": case.text,
                    "language": case.language,
                    "detected_language": res.detected_language,
                    "topic_group": case.topic_group,
                    "expected_verdict": case.expected_verdict.value,
                    "predicted_verdict": res.verdict.value,
                    "expected_fact_id": case.expected_fact_id,
                    "predicted_fact_id": res.matched_fact.fact_id if res.matched_fact else None,
                    "confidence": res.confidence,
                    "cluster_id": res.cluster_id,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

    metrics = compute_classification_metrics(records)
    metrics["model"] = getattr(service.embedder, "model_name", bench_settings.embedding_model)
    metrics["fact_match_threshold"] = bench_settings.fact_match_threshold
    metrics["cluster_match_threshold"] = bench_settings.cluster_match_threshold
    return metrics, records


def print_report(metrics: dict[str, object], records: list[dict]) -> None:
    """Print a concise human-readable benchmark report."""
    md = metrics["match_detection"]
    cl = metrics["clustering"]
    lat = metrics["latency_ms"]
    print("=== Multilingual Cross-Lingual Benchmark Report ===")
    print(
        f"Model: {metrics['model']} | Fact Threshold: {metrics['fact_match_threshold']} "
        f"| Cluster Threshold: {metrics['cluster_match_threshold']}"
    )
    print(f"Total Cases:            {metrics['total_cases']}")
    print(f"Verdict Accuracy:       {metrics['verdict_accuracy']:.2%}")
    print(f"Fact Retrieval Top-1:   {metrics['fact_retrieval_accuracy']:.2%}")
    print(
        f"Match Precision/Rec/F1: {md['precision']:.2%} / {md['recall']:.2%} / {md['f1']:.2%} "
        f"(TP={md['tp']}, FP={md['fp']}, FN={md['fn']}, TN={md['tn']})"
    )
    print(
        f"Cluster Merge / Purity: {cl['cluster_merge_rate']:.2%} "
        f"({cl['merged_into_single_cluster']}/{cl['multi_lingual_topics']}) | "
        f"Purity={cl['cluster_purity']:.2%} ({cl['pure_clusters']}/{cl['total_clusters_formed']})"
    )
    print(f"Latency (mean / p95):   {lat['mean']:.2f} ms / {lat['p95']:.2f} ms")
    print("\nPer-Language Breakdown:")
    for lang, stats in metrics["per_language"].items():
        ret = (
            f"{stats['fact_retrieval_accuracy']:.2%}"
            if stats["fact_retrieval_accuracy"] is not None
            else "N/A"
        )
        print(
            f"  - {language_display_name(lang):8s} ({stats['total']:2d} cases): "
            f"Verdict Acc={stats['verdict_accuracy']:.2%}, Fact Top-1={ret}"
        )

    misses = [
        r
        for r in records
        if r["predicted_verdict"] != r["expected_verdict"]
        or r["predicted_fact_id"] != r["expected_fact_id"]
    ]
    if misses:
        print("\nMismatches:")
        for m in misses:
            print(
                f"  [{m['language']}] conf={m['confidence']:.4f} "
                f"pred=({m['predicted_verdict']}, {m['predicted_fact_id']}) "
                f"exp=({m['expected_verdict']}, {m['expected_fact_id']}) | {m['text'][:65]}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cross-lingual EN/TA/HI benchmark.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    metrics, records = run_benchmark()
    print_report(metrics, records)
    if args.json_out is not None:
        args.json_out.write_text(
            json.dumps({"metrics": metrics, "records": records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
