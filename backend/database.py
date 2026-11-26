"""Data schemas and SQLite persistence layer for facts, claims, and rumor clusters."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional

from pydantic import BaseModel, Field

from backend.model import detect_language, normalize_claim_text


class Verdict(str, Enum):
    """Supported fact-check verdict classifications."""

    TRUE = "true"
    FALSE = "false"
    MISLEADING = "misleading"
    UNVERIFIED = "unverified"


class EvidenceItem(BaseModel):
    """A matched or related verified fact-check record."""

    fact_id: str
    claim: str
    language: str
    verdict: Verdict
    category: str
    source_name: str
    source_url: str
    published_date: str
    similarity_score: float = Field(ge=-1.0, le=1.0)


class LiveEvidenceItem(BaseModel):
    """Real-time evidence retrieved from trusted fact-check RSS, news, or Wikipedia."""

    title: str
    snippet: str
    source_name: str
    source_url: str
    published_date: str = ""
    provider: str
    inferred_verdict: Optional[Verdict] = None
    similarity_score: float = 0.0


class FactCreateRequest(BaseModel):
    """Payload to add a verified fact-check entry to the knowledge base."""

    claim: str = Field(..., min_length=5, max_length=2000)
    verdict: Verdict
    explanation: str = Field(..., min_length=5, max_length=4000)
    source_name: str = Field(..., min_length=2, max_length=200)
    source_url: str = Field(..., min_length=4, max_length=4000)
    category: str = Field(default="General", max_length=100)
    language: Optional[str] = Field(default=None, max_length=16)
    published_date: Optional[str] = Field(default=None, max_length=32)


class FactRecord(BaseModel):
    """Stored verified fact-check entry."""

    id: str
    claim: str
    normalized_claim: str
    language: str
    verdict: Verdict
    category: str
    explanation: str
    source_name: str
    source_url: str
    published_date: str
    created_at: str


class ClaimCheckRequest(BaseModel):
    """Input claim submitted for multilingual fact-checking and clustering."""

    text: str = Field(..., min_length=3, max_length=4000)
    source_channel: str = Field(default="web", max_length=32)
    submitted_at: Optional[str] = Field(default=None, max_length=64)
    record_claim: bool = True
    use_live_search: Optional[bool] = None


class ClaimCheckResponse(BaseModel):
    """Fact-check verdict, explanation, evidence, and rumor cluster assignment."""

    claim_id: Optional[str] = None
    query_text: str
    normalized_text: str
    detected_language: str
    verdict: Verdict
    confidence: float
    explanation: str
    matched_fact: Optional[EvidenceItem] = None
    related_evidence: list[EvidenceItem] = Field(default_factory=list)
    live_evidence: list[LiveEvidenceItem] = Field(default_factory=list)
    auto_learned_fact: bool = False
    cluster_id: Optional[str] = None
    cluster_claim_count: int = 0
    is_new_cluster: bool = False


class IngestLiveResponse(BaseModel):
    """Summary of live fact-check articles ingested from public RSS feeds."""

    fetched_count: int
    added_count: int
    skipped_duplicates: int
    promoted_clusters: int
    sources: list[str] = Field(default_factory=list)


class SubmittedClaimRecord(BaseModel):
    """A claim logged in the tracker database."""

    id: str
    text: str
    normalized_text: str
    language: str
    source_channel: str
    submitted_at: str
    matched_fact_id: Optional[str] = None
    verdict: Verdict
    similarity_score: float
    cluster_id: str


class RumorClusterSummary(BaseModel):
    """Cross-lingual cluster of semantically similar claims."""

    cluster_id: str
    representative_claim: str
    primary_language: str
    verdict: Verdict
    matched_fact_id: Optional[str] = None
    claim_count: int
    language_counts: dict[str, int] = Field(default_factory=dict)
    first_seen_at: str
    last_seen_at: str


class RumorClusterDetail(RumorClusterSummary):
    """Detailed view of a rumor cluster including member claims and matched fact."""

    claims: list[SubmittedClaimRecord] = Field(default_factory=list)
    matched_fact: Optional[FactRecord] = None


class TimelinePoint(BaseModel):
    """Daily claim count per language for rumor spread charts."""

    date: str
    language: str
    count: int


class AnalyticsResponse(BaseModel):
    """Aggregate statistics across facts, claims, and rumor clusters."""

    total_facts: int
    total_claims: int
    total_clusters: int
    verdict_counts: dict[str, int] = Field(default_factory=dict)
    language_counts: dict[str, int] = Field(default_factory=dict)
    channel_counts: dict[str, int] = Field(default_factory=dict)
    timeline: list[TimelinePoint] = Field(default_factory=list)


def utc_now_iso() -> str:
    """Return the current UTC timestamp formatted in ISO-8601 with Z suffix."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class RumorDatabase:
    """Manages SQLite storage for verified fact-checks, claims, and rumor clusters."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS verified_facts (
                    id TEXT PRIMARY KEY,
                    claim TEXT NOT NULL,
                    normalized_claim TEXT NOT NULL,
                    language TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    category TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    published_date TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS rumor_clusters (
                    id TEXT PRIMARY KEY,
                    representative_claim TEXT NOT NULL,
                    primary_language TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    matched_fact_id TEXT,
                    centroid_json TEXT NOT NULL,
                    claim_count INTEGER NOT NULL DEFAULT 0,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    FOREIGN KEY(matched_fact_id) REFERENCES verified_facts(id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS submitted_claims (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    language TEXT NOT NULL,
                    source_channel TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    matched_fact_id TEXT,
                    verdict TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    cluster_id TEXT NOT NULL,
                    FOREIGN KEY(matched_fact_id) REFERENCES verified_facts(id) ON DELETE SET NULL,
                    FOREIGN KEY(cluster_id) REFERENCES rumor_clusters(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_claims_cluster_id ON submitted_claims(cluster_id);
                CREATE INDEX IF NOT EXISTS idx_claims_submitted_at ON submitted_claims(submitted_at);
                """
            )

    @staticmethod
    def _row_to_fact(row: sqlite3.Row) -> FactRecord:
        return FactRecord(
            id=row["id"],
            claim=row["claim"],
            normalized_claim=row["normalized_claim"],
            language=row["language"],
            verdict=Verdict(row["verdict"]),
            category=row["category"],
            explanation=row["explanation"],
            source_name=row["source_name"],
            source_url=row["source_url"],
            published_date=row["published_date"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_claim(row: sqlite3.Row) -> SubmittedClaimRecord:
        return SubmittedClaimRecord(
            id=row["id"],
            text=row["text"],
            normalized_text=row["normalized_text"],
            language=row["language"],
            source_channel=row["source_channel"],
            submitted_at=row["submitted_at"],
            matched_fact_id=row["matched_fact_id"],
            verdict=Verdict(row["verdict"]),
            similarity_score=float(row["similarity_score"]),
            cluster_id=row["cluster_id"],
        )

    def clear_all(self) -> None:
        """Delete all rows from claims, clusters, and verified facts."""
        with self._connect() as conn:
            conn.execute("DELETE FROM submitted_claims;")
            conn.execute("DELETE FROM rumor_clusters;")
            conn.execute("DELETE FROM verified_facts;")

    def load_seed_facts(self, facts_path: Path) -> int:
        """Load initial verified facts from JSON if database is currently empty."""
        raw_facts = json.loads(Path(facts_path).read_text(encoding="utf-8"))
        for item in raw_facts:
            claim_text = item["claim"]
            self.upsert_fact(
                FactRecord(
                    id=item["id"],
                    claim=claim_text,
                    normalized_claim=normalize_claim_text(claim_text),
                    language=item.get("language") or detect_language(claim_text),
                    verdict=Verdict(item["verdict"]),
                    category=item.get("category", "General"),
                    explanation=item["explanation"],
                    source_name=item["source_name"],
                    source_url=item["source_url"],
                    published_date=item.get("published_date", utc_now_iso()[:10]),
                    created_at=utc_now_iso(),
                )
            )
        return len(raw_facts)

    def upsert_fact(self, fact: FactRecord) -> FactRecord:
        """Insert or update a verified fact record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO verified_facts (
                    id, claim, normalized_claim, language, verdict,
                    category, explanation, source_name, source_url,
                    published_date, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    claim = excluded.claim,
                    normalized_claim = excluded.normalized_claim,
                    language = excluded.language,
                    verdict = excluded.verdict,
                    category = excluded.category,
                    explanation = excluded.explanation,
                    source_name = excluded.source_name,
                    source_url = excluded.source_url,
                    published_date = excluded.published_date;
                """,
                (
                    fact.id,
                    fact.claim,
                    fact.normalized_claim,
                    fact.language,
                    fact.verdict.value,
                    fact.category,
                    fact.explanation,
                    fact.source_name,
                    fact.source_url,
                    fact.published_date,
                    fact.created_at,
                ),
            )
        return fact

    def get_fact(self, fact_id: str) -> Optional[FactRecord]:
        """Fetch a single verified fact by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM verified_facts WHERE id = ?;",
                (fact_id,),
            ).fetchone()
        return self._row_to_fact(row) if row else None

    def list_facts(self, limit: int = 500) -> list[FactRecord]:
        """Return verified facts ordered by publication date."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM verified_facts ORDER BY published_date DESC, id ASC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def fact_exists(self, normalized_claim: str, source_url: str = "") -> bool:
        """Return True if an identical claim or source URL is already stored."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM verified_facts
                WHERE LOWER(normalized_claim) = LOWER(?)
                   OR (? != '' AND source_url = ?)
                LIMIT 1;
                """,
                (normalized_claim, source_url, source_url),
            ).fetchone()
        return row is not None

    def promote_cluster_claims(
        self, cluster_id: str, verdict: Verdict, matched_fact_id: str
    ) -> None:
        """Update unverified claims in a cluster after a matching fact is learned."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE submitted_claims
                SET verdict = ?, matched_fact_id = ?
                WHERE cluster_id = ? AND verdict = 'unverified';
                """,
                (verdict.value, matched_fact_id, cluster_id),
            )

    def create_cluster(
        self,
        cluster_id: str,
        representative_claim: str,
        primary_language: str,
        verdict: Verdict,
        matched_fact_id: Optional[str],
        centroid: list[float],
        timestamp: str,
    ) -> None:
        """Create a new rumor cluster row."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO rumor_clusters (
                    id, representative_claim, primary_language, verdict,
                    matched_fact_id, centroid_json, claim_count,
                    first_seen_at, last_seen_at
                )
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?);
                """,
                (
                    cluster_id,
                    representative_claim,
                    primary_language,
                    verdict.value,
                    matched_fact_id,
                    json.dumps(centroid),
                    timestamp,
                    timestamp,
                ),
            )

    def update_cluster(
        self,
        cluster_id: str,
        centroid: list[float],
        last_seen_at: str,
        verdict: Optional[Verdict] = None,
        matched_fact_id: Optional[str] = None,
        increment_count: bool = True,
    ) -> int:
        """Update cluster centroid, timestamp, optional verdict, and return new claim_count."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT claim_count, first_seen_at, last_seen_at, verdict, matched_fact_id FROM rumor_clusters WHERE id = ?;",
                (cluster_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown cluster_id: {cluster_id}")

            new_count = int(row["claim_count"]) + (1 if increment_count else 0)
            new_first = min(row["first_seen_at"], last_seen_at)
            new_last = max(row["last_seen_at"], last_seen_at)
            new_verdict = verdict.value if verdict is not None else row["verdict"]
            new_fact_id = matched_fact_id if matched_fact_id is not None else row["matched_fact_id"]

            conn.execute(
                """
                UPDATE rumor_clusters
                SET centroid_json = ?,
                    claim_count = ?,
                    first_seen_at = ?,
                    last_seen_at = ?,
                    verdict = ?,
                    matched_fact_id = ?
                WHERE id = ?;
                """,
                (
                    json.dumps(centroid),
                    new_count,
                    new_first,
                    new_last,
                    new_verdict,
                    new_fact_id,
                    cluster_id,
                ),
            )
            return new_count

    def get_cluster_centroids(self) -> list[tuple[str, list[float], int]]:
        """Return (cluster_id, centroid_vector, claim_count) for all clusters."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, centroid_json, claim_count FROM rumor_clusters ORDER BY first_seen_at ASC;"
            ).fetchall()
        return [
            (row["id"], json.loads(row["centroid_json"]), int(row["claim_count"]))
            for row in rows
        ]

    def insert_claim(self, claim: SubmittedClaimRecord) -> SubmittedClaimRecord:
        """Store a submitted claim linked to a rumor cluster."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO submitted_claims (
                    id, text, normalized_text, language, source_channel,
                    submitted_at, matched_fact_id, verdict, similarity_score, cluster_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    claim.id,
                    claim.text,
                    claim.normalized_text,
                    claim.language,
                    claim.source_channel,
                    claim.submitted_at,
                    claim.matched_fact_id,
                    claim.verdict.value,
                    claim.similarity_score,
                    claim.cluster_id,
                ),
            )
        return claim

    def _language_counts_by_cluster(self, conn: sqlite3.Connection) -> dict[str, dict[str, int]]:
        rows = conn.execute(
            """
            SELECT cluster_id, language, COUNT(*) AS cnt
            FROM submitted_claims
            GROUP BY cluster_id, language;
            """
        ).fetchall()
        grouped: dict[str, dict[str, int]] = {}
        for row in rows:
            grouped.setdefault(row["cluster_id"], {})[row["language"]] = int(row["cnt"])
        return grouped

    def list_clusters(self, limit: int = 100) -> list[RumorClusterSummary]:
        """List rumor clusters ordered by popularity and recency."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM rumor_clusters
                ORDER BY claim_count DESC, last_seen_at DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
            lang_map = self._language_counts_by_cluster(conn)

        return [
            RumorClusterSummary(
                cluster_id=row["id"],
                representative_claim=row["representative_claim"],
                primary_language=row["primary_language"],
                verdict=Verdict(row["verdict"]),
                matched_fact_id=row["matched_fact_id"],
                claim_count=int(row["claim_count"]),
                language_counts=lang_map.get(row["id"], {}),
                first_seen_at=row["first_seen_at"],
                last_seen_at=row["last_seen_at"],
            )
            for row in rows
        ]

    def get_cluster_detail(self, cluster_id: str) -> Optional[RumorClusterDetail]:
        """Fetch full details, member claims, and matched fact for a rumor cluster."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM rumor_clusters WHERE id = ?;",
                (cluster_id,),
            ).fetchone()
            if row is None:
                return None

            claim_rows = conn.execute(
                """
                SELECT * FROM submitted_claims
                WHERE cluster_id = ?
                ORDER BY submitted_at ASC;
                """,
                (cluster_id,),
            ).fetchall()

            lang_counts: dict[str, int] = {}
            claims = []
            for claim_row in claim_rows:
                claim = self._row_to_claim(claim_row)
                claims.append(claim)
                lang_counts[claim.language] = lang_counts.get(claim.language, 0) + 1

            matched_fact = None
            if row["matched_fact_id"]:
                fact_row = conn.execute(
                    "SELECT * FROM verified_facts WHERE id = ?;",
                    (row["matched_fact_id"],),
                ).fetchone()
                if fact_row:
                    matched_fact = self._row_to_fact(fact_row)

        return RumorClusterDetail(
            cluster_id=row["id"],
            representative_claim=row["representative_claim"],
            primary_language=row["primary_language"],
            verdict=Verdict(row["verdict"]),
            matched_fact_id=row["matched_fact_id"],
            claim_count=int(row["claim_count"]),
            language_counts=lang_counts,
            first_seen_at=row["first_seen_at"],
            last_seen_at=row["last_seen_at"],
            claims=claims,
            matched_fact=matched_fact,
        )

    def list_recent_claims(self, limit: int = 200) -> list[SubmittedClaimRecord]:
        """Return most recently submitted claims."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM submitted_claims ORDER BY submitted_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [self._row_to_claim(row) for row in rows]

    def get_analytics(self) -> AnalyticsResponse:
        """Compute aggregate statistics and daily spread timeline."""
        with self._connect() as conn:
            total_facts = int(conn.execute("SELECT COUNT(*) FROM verified_facts;").fetchone()[0])
            total_claims = int(conn.execute("SELECT COUNT(*) FROM submitted_claims;").fetchone()[0])
            total_clusters = int(conn.execute("SELECT COUNT(*) FROM rumor_clusters;").fetchone()[0])

            verdict_rows = conn.execute(
                "SELECT verdict, COUNT(*) AS cnt FROM submitted_claims GROUP BY verdict;"
            ).fetchall()
            lang_rows = conn.execute(
                "SELECT language, COUNT(*) AS cnt FROM submitted_claims GROUP BY language;"
            ).fetchall()
            channel_rows = conn.execute(
                "SELECT source_channel, COUNT(*) AS cnt FROM submitted_claims GROUP BY source_channel;"
            ).fetchall()
            timeline_rows = conn.execute(
                """
                SELECT SUBSTR(submitted_at, 1, 10) AS day, language, COUNT(*) AS cnt
                FROM submitted_claims
                GROUP BY day, language
                ORDER BY day ASC, language ASC;
                """
            ).fetchall()

        return AnalyticsResponse(
            total_facts=total_facts,
            total_claims=total_claims,
            total_clusters=total_clusters,
            verdict_counts={r["verdict"]: int(r["cnt"]) for r in verdict_rows},
            language_counts={r["language"]: int(r["cnt"]) for r in lang_rows},
            channel_counts={r["source_channel"]: int(r["cnt"]) for r in channel_rows},
            timeline=[
                TimelinePoint(date=r["day"], language=r["language"], count=int(r["cnt"]))
                for r in timeline_rows
            ],
        )
