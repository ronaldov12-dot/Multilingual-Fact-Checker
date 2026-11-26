"""Shared pytest fixtures including a deterministic cross-lingual test embedder."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from backend.database import RumorDatabase
from backend.model import Settings


class DeterministicCrossLingualEmbedder:
    """Fast deterministic embedder modeling shared cross-lingual concepts across EN/TA/HI."""

    model_name = "deterministic-test-embedder"
    dimension = 16

    _CONCEPT_GROUPS: list[tuple[int, tuple[str, ...]]] = [
        (0, ("salt water", "gargling", "உப்பு தண்ணீர்", "नमक का पानी", "viral", "வைரஸ்", "वायरल")),
        (1, ("500", "currency", "note", "rbi", "ரூபாய்", "நோட்டு", "ரிசர்வ் வங்கி", "रुपये", "नोट", "आरबीआई")),
        (2, ("5g", "5ஜி", "tower", "டவர்", "टावर", "radiation", "கதிர்வீச்சு", "रेडिएशन", "bird", "பறவை", "पक्षी")),
        (3, ("metro", "மெட்ரோ", "मेट्रो", "sunday", "ஞாயிறு", "रविवार", "students", "மாணவர்", "छात्र")),
        (4, ("garlic", "turmeric", "dengue")),
        (5, ("solar", "सोलर", "15000", "मुफ्त")),
    ]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            lowered = text.lower()
            matched_concept = False
            for dim_idx, keywords in self._CONCEPT_GROUPS:
                hits = sum(1 for kw in keywords if kw in lowered)
                if hits > 0:
                    vectors[i, dim_idx] += float(hits)
                    matched_concept = True

            if not matched_concept:
                digest = hashlib.sha256(lowered.encode("utf-8")).digest()
                for j in range(6, self.dimension):
                    vectors[i, j] = (digest[j] / 255.0) - 0.5

            norm = np.linalg.norm(vectors[i])
            if norm == 0.0:
                vectors[i, -1] = 1.0
            else:
                vectors[i] /= norm

        return vectors


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Provide isolated temporary paths for SQLite DB and FAISS indices."""
    project_root = Path(__file__).resolve().parent.parent
    return Settings(
        embedding_model="deterministic-test-embedder",
        fact_match_threshold=0.70,
        cluster_match_threshold=0.70,
        database_path=tmp_path / "test_rumors.db",
        faiss_index_dir=tmp_path / "faiss_indices",
        enable_live_search=False,
        seed_facts_path=project_root / "data" / "verified_facts.json",
        seed_rumors_path=project_root / "data" / "sample_rumors.json",
    )


@pytest.fixture()
def test_db(test_settings: Settings) -> RumorDatabase:
    """Provide an initialized temporary SQLite database."""
    return RumorDatabase(test_settings.database_path)


@pytest.fixture()
def fake_embedder() -> DeterministicCrossLingualEmbedder:
    """Provide a deterministic cross-lingual embedder for unit/API tests."""
    return DeterministicCrossLingualEmbedder()
