"""FAISS vector index management for multilingual verified facts and rumor clusters."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from backend.database import EvidenceItem, FactRecord, RumorDatabase
from backend.model import EmbedderProtocol, l2_normalize


class FaissVectorStore:
    """Manages FAISS IndexFlatIP indices for verified facts and rumor cluster centroids."""

    def __init__(
        self,
        db: RumorDatabase,
        embedder: EmbedderProtocol,
        index_dir: Path,
    ) -> None:
        self.db = db
        self.embedder = embedder
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._facts_index_path = self.index_dir / "facts.faiss"
        self._facts_meta_path = self.index_dir / "facts_ids.json"
        self._facts_model_path = self.index_dir / "facts_model.txt"

        self.fact_ids: list[str] = []
        self.facts_index: Optional[faiss.IndexFlatIP] = None

        self.cluster_ids: list[str] = []
        self.cluster_centroids: list[np.ndarray] = []
        self.cluster_counts: dict[str, int] = {}
        self.clusters_index: Optional[faiss.IndexFlatIP] = None

        self.refresh_indices()

    def refresh_indices(self) -> None:
        """Load or rebuild FAISS indices for verified facts and rumor clusters."""
        with self._lock:
            self._load_or_rebuild_facts_index()
            self._rebuild_clusters_index_from_db()

    def _load_or_rebuild_facts_index(self) -> None:
        facts = self.db.list_facts(limit=10000)
        db_fact_ids = [f.id for f in facts]

        if (
            self._facts_index_path.exists()
            and self._facts_meta_path.exists()
            and db_fact_ids
        ):
            try:
                saved_ids = json.loads(self._facts_meta_path.read_text(encoding="utf-8"))
                saved_model = (
                    self._facts_model_path.read_text(encoding="utf-8").strip()
                    if self._facts_model_path.exists()
                    else None
                )
                expected_model = getattr(self.embedder, "model_name", "custom")
                if (
                    len(saved_ids) == len(db_fact_ids)
                    and set(saved_ids) == set(db_fact_ids)
                    and saved_model == expected_model
                ):
                    index = faiss.read_index(str(self._facts_index_path))
                    if index.ntotal == len(db_fact_ids):
                        self.facts_index = index
                        self.fact_ids = saved_ids
                        return
            except Exception:
                pass

        self.rebuild_facts_index(facts)

    def rebuild_facts_index(self, facts: Optional[list[FactRecord]] = None) -> None:
        """Re-encode all verified facts and persist the FAISS index to disk."""
        with self._lock:
            facts = facts if facts is not None else self.db.list_facts(limit=10000)
            dim = self.embedder.dimension
            index = faiss.IndexFlatIP(dim)
            self.fact_ids = []

            if facts:
                vectors = self.embedder.encode([f.normalized_claim for f in facts])
                index.add(vectors)
                self.fact_ids = [f.id for f in facts]

            self.facts_index = index
            faiss.write_index(index, str(self._facts_index_path))
            self._facts_meta_path.write_text(json.dumps(self.fact_ids), encoding="utf-8")
            model_name = getattr(self.embedder, "model_name", "custom")
            self._facts_model_path.write_text(str(model_name), encoding="utf-8")

    def add_fact_vector(self, fact_id: str, vector: np.ndarray) -> None:
        """Append a newly added fact embedding to the in-memory and on-disk FAISS index."""
        with self._lock:
            if self.facts_index is None:
                self.facts_index = faiss.IndexFlatIP(self.embedder.dimension)
            self.facts_index.add(l2_normalize(vector))
            self.fact_ids.append(fact_id)
            faiss.write_index(self.facts_index, str(self._facts_index_path))
            self._facts_meta_path.write_text(json.dumps(self.fact_ids), encoding="utf-8")
            model_name = getattr(self.embedder, "model_name", "custom")
            self._facts_model_path.write_text(str(model_name), encoding="utf-8")

    def search_facts(self, query_vec: np.ndarray, top_k: int = 3) -> list[EvidenceItem]:
        """Return top-k verified facts ranked by cosine similarity."""
        with self._lock:
            if self.facts_index is None or self.facts_index.ntotal == 0:
                return []

            k = min(top_k, self.facts_index.ntotal)
            scores, indices = self.facts_index.search(l2_normalize(query_vec), k)
            results: list[EvidenceItem] = []

            for score, idx in zip(scores[0], indices[0]):
                if idx < 0 or idx >= len(self.fact_ids):
                    continue
                fact_id = self.fact_ids[idx]
                fact = self.db.get_fact(fact_id)
                if fact is None:
                    continue
                results.append(
                    EvidenceItem(
                        fact_id=fact.id,
                        claim=fact.claim,
                        language=fact.language,
                        verdict=fact.verdict,
                        category=fact.category,
                        source_name=fact.source_name,
                        source_url=fact.source_url,
                        published_date=fact.published_date,
                        similarity_score=round(float(score), 4),
                    )
                )
            return results

    def _rebuild_clusters_index_from_db(self) -> None:
        rows = self.db.get_cluster_centroids()
        self.cluster_ids = []
        self.cluster_centroids = []
        self.cluster_counts = {}

        if self.facts_index is not None and self.facts_index.d > 0:
            dim = int(self.facts_index.d)
        elif rows:
            dim = len(rows[0][1])
        else:
            dim = self.embedder.dimension

        index = faiss.IndexFlatIP(dim)
        valid_vectors: list[np.ndarray] = []
        summaries = None

        for cluster_id, centroid_list, count in rows:
            vec = l2_normalize(np.array(centroid_list, dtype=np.float32))[0]
            if vec.shape[0] != dim:
                if summaries is None:
                    summaries = {c.cluster_id: c for c in self.db.list_clusters(limit=5000)}
                summary = summaries.get(cluster_id)
                if summary is None:
                    continue
                vec = self.embedder.encode([summary.representative_claim])[0]
                self.db.update_cluster(
                    cluster_id=cluster_id,
                    centroid=vec.tolist(),
                    last_seen_at=summary.last_seen_at,
                    increment_count=False,
                )
            self.cluster_ids.append(cluster_id)
            self.cluster_centroids.append(vec)
            self.cluster_counts[cluster_id] = count
            valid_vectors.append(vec)

        if valid_vectors:
            index.add(np.vstack(valid_vectors).astype(np.float32))

        self.clusters_index = index

    def _refresh_clusters_faiss(self) -> None:
        if self.cluster_centroids:
            dim = int(self.cluster_centroids[0].shape[0])
        elif self.facts_index is not None and self.facts_index.d > 0:
            dim = int(self.facts_index.d)
        else:
            dim = self.embedder.dimension
        index = faiss.IndexFlatIP(dim)
        if self.cluster_centroids:
            index.add(np.vstack(self.cluster_centroids).astype(np.float32))
        self.clusters_index = index

    def search_clusters(
        self, query_vec: np.ndarray, top_k: int = 1
    ) -> list[tuple[str, int, float]]:
        """Return (cluster_id, index_pos, cosine_similarity) sorted by similarity."""
        with self._lock:
            if self.clusters_index is None or self.clusters_index.ntotal == 0:
                return []
            k = min(top_k, self.clusters_index.ntotal)
            scores, indices = self.clusters_index.search(l2_normalize(query_vec), k)
            matches: list[tuple[str, int, float]] = []
            for score, idx in zip(scores[0], indices[0]):
                if 0 <= idx < len(self.cluster_ids):
                    matches.append((self.cluster_ids[idx], int(idx), float(score)))
            return matches

    def register_cluster(self, cluster_id: str, centroid: np.ndarray) -> None:
        """Add a new cluster centroid into the FAISS cluster index."""
        with self._lock:
            self.cluster_ids.append(cluster_id)
            self.cluster_centroids.append(l2_normalize(centroid)[0])
            self.cluster_counts[cluster_id] = 1
            self._refresh_clusters_faiss()

    def update_cluster_centroid(
        self, cluster_idx: int, new_centroid: np.ndarray, new_count: int
    ) -> None:
        """Update an existing cluster's centroid vector and refresh FAISS."""
        with self._lock:
            cid = self.cluster_ids[cluster_idx]
            self.cluster_centroids[cluster_idx] = l2_normalize(new_centroid)[0]
            self.cluster_counts[cid] = new_count
            self._refresh_clusters_faiss()
