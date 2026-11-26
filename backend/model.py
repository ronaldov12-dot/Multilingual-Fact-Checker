"""Configuration, text normalization, script language detection, and LaBSE embedding model."""

from __future__ import annotations

import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol

import numpy as np

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "mixed": "Mixed",
    "unknown": "Unknown",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_FORWARD_PREFIX_RE = re.compile(
    r"^(?:forwarded(?:\s+many\s+times)?|fwd?|breaking)\s*[:\-–—]*\s*",
    re.IGNORECASE,
)
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_WHITESPACE_RE = re.compile(r"\s+")


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings loaded from environment variables."""

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    fact_match_threshold: float = float(os.getenv("FACT_MATCH_THRESHOLD", "0.888"))
    cluster_match_threshold: float = float(os.getenv("CLUSTER_MATCH_THRESHOLD", "0.90"))
    database_path: Path = _resolve_path(os.getenv("DATABASE_PATH", "data/rumor_tracker.db"))
    faiss_index_dir: Path = _resolve_path(os.getenv("FAISS_INDEX_DIR", "data/faiss_indices"))
    api_host: str = os.getenv("API_HOST", "127.0.0.1")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    enable_live_search: bool = os.getenv("ENABLE_LIVE_SEARCH", "true").lower() == "true"
    google_fact_check_api_key: str = os.getenv("GOOGLE_FACT_CHECK_API_KEY", "")
    seed_facts_path: Path = PROJECT_ROOT / "data" / "verified_facts.json"
    seed_rumors_path: Path = PROJECT_ROOT / "data" / "sample_rumors.json"


def get_settings() -> Settings:
    """Return a fresh Settings instance reading current environment variables."""
    return Settings(
        embedding_model=os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small"),
        fact_match_threshold=float(os.getenv("FACT_MATCH_THRESHOLD", "0.888")),
        cluster_match_threshold=float(os.getenv("CLUSTER_MATCH_THRESHOLD", "0.90")),
        database_path=_resolve_path(os.getenv("DATABASE_PATH", "data/rumor_tracker.db")),
        faiss_index_dir=_resolve_path(os.getenv("FAISS_INDEX_DIR", "data/faiss_indices")),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=int(os.getenv("API_PORT", "8000")),
        enable_live_search=os.getenv("ENABLE_LIVE_SEARCH", "true").lower() == "true",
        google_fact_check_api_key=os.getenv("GOOGLE_FACT_CHECK_API_KEY", ""),
    )


def normalize_claim_text(text: str) -> str:
    """Clean noisy forward prefixes, tracking URLs, zero-width characters, and whitespace."""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    cleaned = _FORWARD_PREFIX_RE.sub("", cleaned).strip()
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def detect_language(text: str) -> str:
    """Detect whether text is Tamil ('ta'), Hindi ('hi'), English ('en'), or mixed."""
    counts = {"ta": 0, "hi": 0, "en": 0}
    for ch in text:
        code = ord(ch)
        if 0x0B80 <= code <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0900 <= code <= 0x097F:
            counts["hi"] += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            counts["en"] += 1

    total = sum(counts.values())
    if total == 0:
        return "unknown"

    significant_scripts = [lang for lang, count in counts.items() if count / total >= 0.20]
    if len(significant_scripts) > 1:
        indic_count = counts["ta"] + counts["hi"]
        if indic_count > 0 and counts["en"] / total < 0.35:
            return "ta" if counts["ta"] >= counts["hi"] else "hi"
        return "mixed"

    return max(counts, key=counts.__getitem__)


def language_display_name(code: str) -> str:
    """Return a human-readable language label for a language code."""
    return LANGUAGE_NAMES.get(code, code.upper())


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings so inner product equals cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


class EmbedderProtocol(Protocol):
    """Protocol implemented by text embedding backends."""

    @property
    def dimension(self) -> int:
        """Vector dimensionality produced by encode()."""

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape (N, D)."""


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around a multilingual SentenceTransformer model."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: Optional[int] = None
        self._lock = threading.Lock()

    @staticmethod
    def _is_memory_error(exc: BaseException) -> bool:
        return (
            isinstance(exc, MemoryError)
            or getattr(exc, "winerror", None) == 1455
            or "paging file" in str(exc).lower()
        )

    @classmethod
    def _load_model_with_cache(cls, model_name: str):
        from sentence_transformers import SentenceTransformer

        try:
            return SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:
            if cls._is_memory_error(exc):
                raise
            return SentenceTransformer(model_name)

    def _ensure_loaded(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        self._model = self._load_model_with_cache(self.model_name)
                    except Exception as exc:
                        fallback = "intfloat/multilingual-e5-small"
                        if not self._is_memory_error(exc) or self.model_name == fallback:
                            raise
                        self.model_name = fallback
                        self._model = self._load_model_with_cache(fallback)
                    dim_fn = getattr(
                        self._model,
                        "get_embedding_dimension",
                        self._model.get_sentence_embedding_dimension,
                    )
                    self._dimension = int(dim_fn())
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._ensure_loaded()
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return l2_normalize(embeddings)
