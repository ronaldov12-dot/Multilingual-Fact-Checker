"""Verdict generation, real-time RSS/Wikipedia retrieval, and cross-lingual fact-check service."""

from __future__ import annotations

import html
import json
import logging
import re
import threading
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus

import httpx
import numpy as np

from backend.database import (
    ClaimCheckRequest,
    ClaimCheckResponse,
    EvidenceItem,
    FactCreateRequest,
    FactRecord,
    IngestLiveResponse,
    LiveEvidenceItem,
    RumorDatabase,
    SubmittedClaimRecord,
    Verdict,
    utc_now_iso,
)
from backend.faiss_search import FaissVectorStore
from backend.model import (
    EmbedderProtocol,
    SentenceTransformerEmbedder,
    Settings,
    detect_language,
    get_settings,
    l2_normalize,
    language_display_name,
    normalize_claim_text,
)

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

_EN_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
        "did", "do", "does", "for", "from", "get", "getting", "had", "has", "have",
        "he", "her", "his", "how", "i", "if", "in", "into", "is", "it", "its",
        "just", "may", "me", "more", "most", "my", "no", "not", "of", "on", "or",
        "our", "out", "over", "said", "says", "she", "so", "some", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "to", "too", "very", "was", "we", "were", "what", "when", "where",
        "which", "who", "why", "will", "with", "would", "you", "your",
    }
)

_TRUSTED_FACTCHECK_DOMAINS = (
    "altnews.in",
    "boomlive.in",
    "factcheck.pib.gov.in",
    "pib.gov.in",
    "factly.in",
    "vishvasnews.com",
    "newschecker.in",
    "reuters.com",
    "afp.com",
    "factcheck.afp.com",
    "politifact.com",
    "snopes.com",
    "who.int",
)

_FALSE_CUES = (
    "fake", "false", "hoax", "debunk", "fabricated", "morphed", "doctored",
    "edited video", "old video", "not true", "untrue", "bogus", "scam", "phishing",
    "pib fact check", "viral claim is false", "fact check: no,",
    "फर्जी", "गलत", "झूठ", "अफवाह",
    "போலி", "வதந்தி", "உண்மையல்ல", "பொய்",
)
_MISLEADING_CUES = (
    "misleading", "out of context", "without context", "half-truth", "partially false",
    "exaggerated", "misattributed", "भ्रामक", "தவறான தகவல்",
)
_TRUE_CUES = (
    "fact check: true", "confirmed:", "officially announced", "is true", "verified true",
)

RSS_FEEDS: tuple[tuple[str, str, str], ...] = (
    ("Alt News", "https://www.altnews.in/feed/", "en"),
    ("Alt News Hindi", "https://www.altnews.in/hindi/feed/", "hi"),
    (
        "Google News Fact Check (EN)",
        "https://news.google.com/rss/search?q=%22fact+check%22+OR+%22PIB+Fact+Check%22+OR+%22Alt+News%22+OR+%22Boom+Live%22&hl=en-IN&gl=IN&ceid=IN:en",
        "en",
    ),
    (
        "Google News Fact Check (TA)",
        "https://news.google.com/rss/search?q=%E0%AE%AA%E0%AF%8B%E0%AE%B2%E0%AE%BF+%E0%AE%9A%E0%AF%86%E0%AE%AF%E0%AF%8D%E0%AE%A4%E0%AE%BF+OR+%E0%AE%B5%E0%AE%A4%E0%AE%A8%E0%AF%8D%E0%AE%A4%E0%AE%BF+OR+%22fact+check%22&hl=ta&gl=IN&ceid=IN:ta",
        "ta",
    ),
    (
        "Google News Fact Check (HI)",
        "https://news.google.com/rss/search?q=%E0%A4%AB%E0%A5%87%E0%A4%95+%E0%A4%A8%E0%A5%8D%E0%A4%AF%E0%A5%82%E0%A4%9C+OR+%E0%A4%AB%E0%A4%B0%E0%A5%8D%E0%A4%9C%E0%A5%80+OR+%22PIB+Fact+Check%22&hl=hi&gl=IN&ceid=IN:hi",
        "hi",
    ),
)

_DEFAULT_HEADERS = {
    "User-Agent": "MultilingualRumorTracker/1.0 (https://github.com/ronaldov12-dot)"
}


@dataclass(frozen=True)
class IngestedFactCandidate:
    """Structured fact-check entry parsed from a live RSS feed."""

    claim: str
    language: str
    verdict: Verdict
    category: str
    explanation: str
    source_name: str
    source_url: str
    published_date: str


def strip_html(raw: Optional[str]) -> str:
    """Remove HTML tags and unescape entities into clean single-line text."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def parse_rss_date(raw: Optional[str]) -> str:
    """Convert RFC-2822 or ISO date strings to YYYY-MM-DD."""
    if not raw:
        return ""
    try:
        dt = parsedate_to_datetime(raw.strip())
        return dt.strftime("%Y-%m-%d")
    except Exception:
        match = re.search(r"\d{4}-\d{2}-\d{2}", raw)
        return match.group(0) if match else ""


def infer_verdict_from_text(text: str) -> Optional[Verdict]:
    """Infer fact-check verdict from explicit fact-checker wording."""
    lowered = text.lower()
    if any(cue in lowered for cue in _MISLEADING_CUES):
        return Verdict.MISLEADING
    if any(cue in lowered for cue in _FALSE_CUES):
        return Verdict.FALSE
    if any(cue in lowered for cue in _TRUE_CUES):
        return Verdict.TRUE
    return None


def map_rating_to_verdict(rating_text: str) -> Verdict:
    """Normalize a textual rating (e.g. from Google Fact Check API) to Verdict enum."""
    inferred = infer_verdict_from_text(rating_text)
    if inferred is not None:
        return inferred
    lowered = rating_text.lower()
    if "true" in lowered or "correct" in lowered or "accurate" in lowered:
        return Verdict.TRUE
    if "partly" in lowered or "mixed" in lowered or "altered" in lowered:
        return Verdict.MISLEADING
    if "false" in lowered or "pants on fire" in lowered:
        return Verdict.FALSE
    return Verdict.UNVERIFIED


def extract_search_query(text: str, max_terms: int = 8) -> str:
    """Build a compact keyword query preserving Tamil, Hindi, and English tokens."""
    cleaned = normalize_claim_text(text)
    tokens = re.findall(r"[\w\u0900-\u097F\u0B80-\u0BFF]+", cleaned)
    filtered = [
        tok for tok in tokens
        if len(tok) > 1 and tok.lower() not in _EN_STOPWORDS
    ]
    selected = (filtered or tokens)[:max_terms]
    return " ".join(selected)


def is_trusted_source(source_name: str, url: str) -> bool:
    """Check if the source name or URL corresponds to a known fact-check or public authority."""
    haystack = f"{source_name} {url}".lower()
    return any(domain in haystack for domain in _TRUSTED_FACTCHECK_DOMAINS) or (
        "fact check" in haystack or "factcheck" in haystack or "pib" in haystack
    )


class LiveEvidenceRetriever:
    """Fetches real-time fact-checks and live evidence from public RSS and APIs."""

    def __init__(
        self,
        google_fact_check_api_key: str = "",
        client: Optional[httpx.Client] = None,
        timeout_seconds: float = 8.0,
    ) -> None:
        self.google_fact_check_api_key = google_fact_check_api_key.strip()
        self._external_client = client
        self.timeout_seconds = timeout_seconds

    def _get_client(self) -> tuple[httpx.Client, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return (
            httpx.Client(
                timeout=self.timeout_seconds,
                follow_redirects=True,
                headers=_DEFAULT_HEADERS,
            ),
            True,
        )

    @staticmethod
    def _parse_rss_items(xml_text: str, default_source: str) -> list[dict[str, str]]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return []

        parsed: list[dict[str, str]] = []
        for item in root.findall(".//item"):
            title = strip_html(item.findtext("title"))
            link = (item.findtext("link") or "").strip()
            description = strip_html(item.findtext("description"))
            pub_date = parse_rss_date(item.findtext("pubDate"))
            source_el = item.find("source")
            source_name = (
                strip_html(source_el.text)
                if source_el is not None and source_el.text
                else default_source
            )
            source_url = (
                source_el.attrib.get("url", link)
                if source_el is not None
                else link
            )

            if source_name and title.endswith(f" - {source_name}"):
                title = title[: -(len(source_name) + 3)].strip()

            if title and link:
                parsed.append(
                    {
                        "title": title,
                        "link": link,
                        "description": description or title,
                        "pub_date": pub_date,
                        "source_name": source_name or default_source,
                        "source_url": source_url or link,
                    }
                )
        return parsed

    def fetch_latest_fact_checks(
        self, limit_per_feed: int = 8
    ) -> tuple[list[IngestedFactCandidate], list[str]]:
        """Pull live fact-check articles from trusted English, Tamil, and Hindi RSS feeds."""
        candidates: list[IngestedFactCandidate] = []
        active_sources: list[str] = []

        client, should_close = self._get_client()
        try:
            for feed_name, feed_url, hint_lang in RSS_FEEDS:
                try:
                    resp = client.get(feed_url)
                    if resp.status_code != 200:
                        continue
                    items = self._parse_rss_items(resp.text, feed_name)[:limit_per_feed]
                    if not items:
                        continue
                    active_sources.append(feed_name)
                    for item in items:
                        combined = f"{item['title']} {item['description']}"
                        verdict = infer_verdict_from_text(combined)
                        if verdict is None:
                            if "alt news" in feed_name.lower():
                                verdict = Verdict.MISLEADING
                            else:
                                continue

                        detected = detect_language(item["title"])
                        lang = detected if detected in ("en", "ta", "hi") else hint_lang
                        explanation = item["description"]
                        if len(explanation) > 450:
                            explanation = explanation[:447].rstrip() + "..."

                        candidates.append(
                            IngestedFactCandidate(
                                claim=item["title"],
                                language=lang,
                                verdict=verdict,
                                category="Live Fact-Check",
                                explanation=explanation,
                                source_name=item["source_name"],
                                source_url=item["link"],
                                published_date=item["pub_date"],
                            )
                        )
                except Exception as exc:
                    logger.warning("RSS feed fetch failed for %s: %s", feed_name, exc)
        finally:
            if should_close:
                client.close()

        return candidates, active_sources

    def search_live_evidence(
        self,
        claim_text: str,
        detected_language: str,
        max_results: int = 5,
    ) -> list[LiveEvidenceItem]:
        """Query live Google Fact Check API, Google News RSS, and Wikipedia for real-time evidence."""
        query = extract_search_query(claim_text)
        if not query:
            return []

        results: list[LiveEvidenceItem] = []
        client, should_close = self._get_client()
        try:
            if self.google_fact_check_api_key:
                results.extend(self._query_google_fact_check_api(client, query))

            results.extend(self._query_google_news_rss(client, query, detected_language))
            results.extend(self._query_wikipedia(client, query, detected_language))
        finally:
            if should_close:
                client.close()

        seen_urls: set[str] = set()
        deduped: list[LiveEvidenceItem] = []
        for item in results:
            if item.source_url in seen_urls:
                continue
            seen_urls.add(item.source_url)
            deduped.append(item)
            if len(deduped) >= max_results:
                break
        return deduped

    def _query_google_fact_check_api(
        self, client: httpx.Client, query: str
    ) -> list[LiveEvidenceItem]:
        items: list[LiveEvidenceItem] = []
        try:
            resp = client.get(
                "https://factchecktools.googleapis.com/v1alpha1/claims:search",
                params={
                    "query": query,
                    "key": self.google_fact_check_api_key,
                    "pageSize": 4,
                },
            )
            if resp.status_code != 200:
                return items
            for claim_obj in resp.json().get("claims", []):
                claim_str = claim_obj.get("text", "")
                for review in claim_obj.get("claimReview", [])[:1]:
                    publisher = review.get("publisher", {}).get("name", "Fact Checker")
                    rating = review.get("textualRating", "")
                    url = review.get("url", "")
                    title = review.get("title") or claim_str
                    if not url or not title:
                        continue
                    items.append(
                        LiveEvidenceItem(
                            title=title,
                            snippet=f"Claim: {claim_str} | Rating: {rating}".strip(),
                            source_name=publisher,
                            source_url=url,
                            published_date=(review.get("reviewDate") or "")[:10],
                            provider="google_fact_check",
                            inferred_verdict=map_rating_to_verdict(rating),
                        )
                    )
        except Exception as exc:
            logger.warning("Google Fact Check API lookup failed: %s", exc)
        return items

    def _query_google_news_rss(
        self, client: httpx.Client, query: str, detected_language: str
    ) -> list[LiveEvidenceItem]:
        items: list[LiveEvidenceItem] = []
        locale_map = {
            "ta": ("ta", "IN", "IN:ta"),
            "hi": ("hi", "IN", "IN:hi"),
        }
        hl, gl, ceid = locale_map.get(detected_language, ("en-IN", "IN", "IN:en"))
        encoded_q = quote_plus(query)
        urls = [
            (
                "fact_check_rss",
                f"https://news.google.com/rss/search?q={encoded_q}+fact+check&hl=en-IN&gl=IN&ceid=IN:en",
            ),
            (
                "news_rss",
                f"https://news.google.com/rss/search?q={encoded_q}&hl={hl}&gl={gl}&ceid={ceid}",
            ),
        ]

        for provider, url in urls:
            try:
                resp = client.get(url)
                if resp.status_code != 200:
                    continue
                for row in self._parse_rss_items(resp.text, "Google News")[:3]:
                    combined = f"{row['title']} {row['description']}"
                    inferred = infer_verdict_from_text(combined)
                    trusted = is_trusted_source(row["source_name"], row["source_url"])
                    if provider == "fact_check_rss" and not (trusted or inferred):
                        continue
                    items.append(
                        LiveEvidenceItem(
                            title=row["title"],
                            snippet=row["description"][:300],
                            source_name=row["source_name"],
                            source_url=row["link"],
                            published_date=row["pub_date"],
                            provider="fact_check_rss" if trusted else provider,
                            inferred_verdict=inferred if trusted else None,
                        )
                    )
            except Exception as exc:
                logger.warning("Google News RSS lookup failed (%s): %s", provider, exc)
        return items

    def _query_wikipedia(
        self, client: httpx.Client, query: str, detected_language: str
    ) -> list[LiveEvidenceItem]:
        items: list[LiveEvidenceItem] = []
        langs = [detected_language, "en"] if detected_language in ("ta", "hi") else ["en"]
        for lang in langs:
            try:
                resp = client.get(
                    f"https://{lang}.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "format": "json",
                        "srlimit": 2,
                    },
                )
                if resp.status_code != 200:
                    continue
                hits = resp.json().get("query", {}).get("search", [])
                for hit in hits[:2]:
                    title = hit.get("title", "")
                    snippet = strip_html(hit.get("snippet", ""))
                    if not title:
                        continue
                    wiki_url = f"https://{lang}.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
                    items.append(
                        LiveEvidenceItem(
                            title=title,
                            snippet=snippet or title,
                            source_name=f"Wikipedia ({lang.upper()})",
                            source_url=wiki_url,
                            published_date="",
                            provider="wikipedia",
                            inferred_verdict=None,
                        )
                    )
                if items:
                    break
            except Exception as exc:
                logger.warning("Wikipedia API lookup failed (%s): %s", lang, exc)
        return items


class FactCheckService:
    """Orchestrates multilingual embedding, FAISS retrieval, live evidence lookup, and verdicts."""

    def __init__(
        self,
        db: Optional[RumorDatabase] = None,
        embedder: Optional[EmbedderProtocol] = None,
        settings: Optional[Settings] = None,
        index_dir: Optional[Path] = None,
        retriever: Optional[LiveEvidenceRetriever] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db or RumorDatabase(self.settings.database_path)
        self.embedder: EmbedderProtocol = embedder or SentenceTransformerEmbedder(
            self.settings.embedding_model
        )
        self.retriever: LiveEvidenceRetriever = retriever or LiveEvidenceRetriever(
            google_fact_check_api_key=self.settings.google_fact_check_api_key
        )
        self.vector_store = FaissVectorStore(
            db=self.db,
            embedder=self.embedder,
            index_dir=Path(index_dir or self.settings.faiss_index_dir),
        )
        self.fact_match_threshold = self.settings.fact_match_threshold
        self.cluster_match_threshold = self.settings.cluster_match_threshold
        self._lock = threading.RLock()

    def seed_if_empty(self, include_sample_rumors: bool = True, reset: bool = False) -> tuple[int, int]:
        """Seed verified facts and optional historical rumor submissions if DB is empty."""
        if reset:
            self.db.clear_all()
        if self.db.list_facts(limit=1) and not reset:
            return len(self.db.list_facts(limit=10000)), len(self.db.list_clusters(limit=10000))

        self.db.load_seed_facts(self.settings.seed_facts_path)
        self.vector_store.rebuild_facts_index()
        self.vector_store.refresh_indices()

        if include_sample_rumors and Path(self.settings.seed_rumors_path).exists():
            raw_rumors = json.loads(
                Path(self.settings.seed_rumors_path).read_text(encoding="utf-8")
            )
            for rumor in raw_rumors:
                self.check_claim(
                    ClaimCheckRequest(
                        text=rumor["text"],
                        source_channel=rumor.get("source_channel", "web"),
                        submitted_at=rumor.get("submitted_at"),
                        record_claim=True,
                        use_live_search=False,
                    )
                )

        return len(self.db.list_facts(limit=10000)), len(self.db.list_clusters(limit=10000))

    def add_fact(self, payload: FactCreateRequest) -> FactRecord:
        """Persist a verified fact, index into FAISS, and promote matching unverified clusters."""
        fact, _ = self._add_fact_with_promotions(payload)
        return fact

    def _add_fact_with_promotions(self, payload: FactCreateRequest) -> tuple[FactRecord, int]:
        normalized = normalize_claim_text(payload.claim)
        if len(normalized) < 3:
            raise ValueError("Claim text must contain meaningful text.")

        language = payload.language or detect_language(payload.claim)
        published_date = payload.published_date or utc_now_iso()[:10]
        fact = FactRecord(
            id=f"fact-{uuid.uuid4().hex[:8]}",
            claim=payload.claim.strip(),
            normalized_claim=normalized,
            language=language,
            verdict=payload.verdict,
            category=payload.category.strip() or "General",
            explanation=payload.explanation.strip(),
            source_name=payload.source_name.strip(),
            source_url=payload.source_url.strip(),
            published_date=published_date,
            created_at=utc_now_iso(),
        )

        with self._lock:
            self.db.upsert_fact(fact)
            vec = self.embedder.encode([fact.normalized_claim])
            self.vector_store.add_fact_vector(fact.id, vec)
            promoted = self._link_matching_unverified_clusters(fact, vec[0])

        return fact, promoted

    def _link_matching_unverified_clusters(self, fact: FactRecord, fact_vec: np.ndarray) -> int:
        matches = self.vector_store.search_clusters(fact_vec, top_k=20)
        if not matches:
            return 0
        clusters = {c.cluster_id: c for c in self.db.list_clusters(limit=1000)}
        promoted = 0
        for cid, idx, score in matches:
            if score < self.fact_match_threshold:
                continue
            summary = clusters.get(cid)
            if summary and summary.verdict == Verdict.UNVERIFIED:
                self.db.update_cluster(
                    cluster_id=cid,
                    centroid=self.vector_store.cluster_centroids[idx].tolist(),
                    last_seen_at=summary.last_seen_at,
                    verdict=fact.verdict,
                    matched_fact_id=fact.id,
                    increment_count=False,
                )
                self.db.promote_cluster_claims(cid, fact.verdict, fact.id)
                promoted += 1
        return promoted

    def ingest_live_fact_checks(self, limit_per_feed: int = 8) -> IngestLiveResponse:
        """Pull live fact-checks from trusted RSS feeds, deduplicate, and index into FAISS."""
        candidates, sources = self.retriever.fetch_latest_fact_checks(
            limit_per_feed=limit_per_feed
        )
        added = 0
        skipped = 0
        promoted_total = 0

        for cand in candidates:
            norm = normalize_claim_text(cand.claim)
            if len(norm) < 5 or self.db.fact_exists(norm, cand.source_url):
                skipped += 1
                continue
            _, promoted = self._add_fact_with_promotions(
                FactCreateRequest(
                    claim=cand.claim,
                    verdict=cand.verdict,
                    explanation=cand.explanation,
                    source_name=cand.source_name,
                    source_url=cand.source_url,
                    category=cand.category,
                    language=cand.language,
                    published_date=cand.published_date or utc_now_iso()[:10],
                )
            )
            added += 1
            promoted_total += promoted

        return IngestLiveResponse(
            fetched_count=len(candidates),
            added_count=added,
            skipped_duplicates=skipped,
            promoted_clusters=promoted_total,
            sources=sources,
        )

    def _attach_claim_to_cluster(
        self,
        cluster_idx: int,
        claim_vec: np.ndarray,
        timestamp: str,
        verdict: Optional[Verdict],
        matched_fact_id: Optional[str],
    ) -> tuple[str, int, bool]:
        cid = self.vector_store.cluster_ids[cluster_idx]
        count = self.vector_store.cluster_counts[cid]
        updated_centroid = l2_normalize(
            self.vector_store.cluster_centroids[cluster_idx] * count + claim_vec[0]
        )[0]
        new_count = self.db.update_cluster(
            cluster_id=cid,
            centroid=updated_centroid.tolist(),
            last_seen_at=timestamp,
            verdict=verdict,
            matched_fact_id=matched_fact_id,
            increment_count=True,
        )
        self.vector_store.update_cluster_centroid(cluster_idx, updated_centroid, new_count)
        return cid, new_count, False

    def _assign_cluster(
        self,
        normalized_text: str,
        language: str,
        verdict: Verdict,
        matched_fact_id: Optional[str],
        claim_vec: np.ndarray,
        timestamp: str,
    ) -> tuple[str, int, bool]:
        if matched_fact_id is not None:
            for summary in self.db.list_clusters(limit=1000):
                if (
                    summary.matched_fact_id == matched_fact_id
                    and summary.cluster_id in self.vector_store.cluster_ids
                ):
                    idx = self.vector_store.cluster_ids.index(summary.cluster_id)
                    return self._attach_claim_to_cluster(
                        cluster_idx=idx,
                        claim_vec=claim_vec,
                        timestamp=timestamp,
                        verdict=verdict,
                        matched_fact_id=matched_fact_id,
                    )

        matches = self.vector_store.search_clusters(claim_vec, top_k=1)
        if matches:
            _, best_idx, best_score = matches[0]
            if best_score >= self.cluster_match_threshold:
                return self._attach_claim_to_cluster(
                    cluster_idx=best_idx,
                    claim_vec=claim_vec,
                    timestamp=timestamp,
                    verdict=verdict if matched_fact_id is not None else None,
                    matched_fact_id=matched_fact_id,
                )

        new_cid = f"cluster-{uuid.uuid4().hex[:8]}"
        centroid = claim_vec[0]
        self.db.create_cluster(
            cluster_id=new_cid,
            representative_claim=normalized_text,
            primary_language=language,
            verdict=verdict,
            matched_fact_id=matched_fact_id,
            centroid=centroid.tolist(),
            timestamp=timestamp,
        )
        self.vector_store.register_cluster(new_cid, centroid)
        return new_cid, 1, True

    def _build_explanation(
        self,
        detected_language: str,
        verdict: Verdict,
        matched_fact: Optional[EvidenceItem],
        fact_record: Optional[FactRecord],
        top_candidate: Optional[EvidenceItem],
        live_evidence: list[LiveEvidenceItem],
        auto_learned_fact: bool = False,
    ) -> str:
        lang_label = language_display_name(detected_language)
        if matched_fact is not None and fact_record is not None:
            fact_lang_label = language_display_name(fact_record.language)
            cross_lingual_note = (
                f"Matched across languages ({lang_label} claim -> {fact_lang_label} verified fact)"
                if detected_language != fact_record.language
                else f"Matched in {lang_label}"
            )
            learned_note = " [Auto-learned from live fact-check feed]" if auto_learned_fact else ""
            return (
                f"Verdict: {verdict.value.upper()} (similarity {matched_fact.similarity_score:.2f}){learned_note}. "
                f"{cross_lingual_note}. {fact_record.explanation} "
                f"Source: {fact_record.source_name} ({fact_record.source_url})."
            )

        if live_evidence:
            top_live = live_evidence[0]
            return (
                f"Verdict: UNVERIFIED. No pre-verified fact-check met the match threshold "
                f"({self.fact_match_threshold:.2f}), so live trusted sources were queried. "
                f"Closest live reference: '{top_live.title}' from {top_live.source_name} "
                f"(similarity {top_live.similarity_score:.2f}). This {lang_label} claim has been "
                f"logged in the rumor tracker."
            )

        if top_candidate is not None and top_candidate.similarity_score >= 0.40:
            return (
                f"Verdict: UNVERIFIED. No verified fact-check met the confidence threshold "
                f"({self.fact_match_threshold:.2f}). Closest reference is '{top_candidate.claim}' "
                f"(similarity {top_candidate.similarity_score:.2f}) from {top_candidate.source_name}. "
                f"This {lang_label} claim has been grouped into the rumor tracker for monitoring."
            )

        return (
            f"Verdict: UNVERIFIED. No matching verified fact-check was found in the knowledge base. "
            f"This {lang_label} claim has been logged into the rumor tracker to monitor cross-lingual spread."
        )

    def _rank_live_evidence(
        self, claim_vec: np.ndarray, live_items: list[LiveEvidenceItem]
    ) -> list[LiveEvidenceItem]:
        if not live_items:
            return []
        texts = [f"{item.title}. {item.snippet}".strip() for item in live_items]
        item_vecs = self.embedder.encode(texts)
        sims = (item_vecs @ claim_vec[0]).tolist()
        ranked = [
            item.model_copy(update={"similarity_score": round(float(sim), 4)})
            for item, sim in zip(live_items, sims)
        ]
        ranked.sort(key=lambda x: x.similarity_score, reverse=True)
        return ranked

    def _save_or_get_learned_fact(
        self, item: LiveEvidenceItem, fallback_lang: str
    ) -> FactRecord:
        norm = normalize_claim_text(item.title)
        if self.db.fact_exists(norm, item.source_url):
            for existing in self.db.list_facts(limit=500):
                if (
                    existing.source_url == item.source_url
                    or existing.normalized_claim.lower() == norm.lower()
                ):
                    return existing

        assert item.inferred_verdict is not None
        lang = detect_language(item.title)
        fact, _ = self._add_fact_with_promotions(
            FactCreateRequest(
                claim=item.title,
                verdict=item.inferred_verdict,
                explanation=item.snippet or item.title,
                source_name=item.source_name,
                source_url=item.source_url,
                category="Live Auto-Learned",
                language=lang if lang in ("en", "ta", "hi") else fallback_lang,
                published_date=item.published_date or utc_now_iso()[:10],
            )
        )
        return fact

    def check_claim(self, request: ClaimCheckRequest) -> ClaimCheckResponse:
        """Fact-check a multilingual claim and optionally record it in a rumor cluster."""
        normalized = normalize_claim_text(request.text)
        if len(normalized) < 3:
            raise ValueError("Claim text must have at least 3 non-whitespace characters.")

        detected_lang = detect_language(request.text)
        timestamp = request.submitted_at or utc_now_iso()
        should_live_search = (
            request.use_live_search
            if request.use_live_search is not None
            else self.settings.enable_live_search
        )

        with self._lock:
            claim_vec = self.embedder.encode([normalized])
            candidates = self.vector_store.search_facts(claim_vec, top_k=3)

        top_candidate = candidates[0] if candidates else None
        matched_fact: Optional[EvidenceItem] = None
        fact_record: Optional[FactRecord] = None
        verdict = Verdict.UNVERIFIED
        related = candidates
        live_evidence: list[LiveEvidenceItem] = []
        auto_learned_fact = False

        if (
            top_candidate is not None
            and top_candidate.similarity_score >= self.fact_match_threshold
        ):
            matched_fact = top_candidate
            verdict = top_candidate.verdict
            with self._lock:
                fact_record = self.db.get_fact(top_candidate.fact_id)
            confidence = max(0.0, min(1.0, float(top_candidate.similarity_score)))
            related = candidates[1:]
        else:
            confidence = (
                max(0.0, float(top_candidate.similarity_score))
                if top_candidate is not None
                else 0.0
            )
            if should_live_search:
                raw_live = self.retriever.search_live_evidence(
                    claim_text=normalized,
                    detected_language=detected_lang,
                )
                with self._lock:
                    live_evidence = self._rank_live_evidence(claim_vec, raw_live)

                for item in live_evidence:
                    if (
                        item.provider in ("google_fact_check", "fact_check_rss")
                        and item.inferred_verdict
                        in (Verdict.TRUE, Verdict.FALSE, Verdict.MISLEADING)
                        and item.similarity_score >= self.fact_match_threshold
                    ):
                        learned = self._save_or_get_learned_fact(item, detected_lang)
                        fact_record = learned
                        verdict = learned.verdict
                        confidence = max(0.0, min(1.0, float(item.similarity_score)))
                        matched_fact = EvidenceItem(
                            fact_id=learned.id,
                            claim=learned.claim,
                            language=learned.language,
                            verdict=learned.verdict,
                            category=learned.category,
                            source_name=learned.source_name,
                            source_url=learned.source_url,
                            published_date=learned.published_date,
                            similarity_score=round(confidence, 4),
                        )
                        auto_learned_fact = True
                        break

                if matched_fact is None and live_evidence:
                    confidence = max(confidence, max(0.0, live_evidence[0].similarity_score))

        explanation = self._build_explanation(
            detected_language=detected_lang,
            verdict=verdict,
            matched_fact=matched_fact,
            fact_record=fact_record,
            top_candidate=top_candidate,
            live_evidence=live_evidence,
            auto_learned_fact=auto_learned_fact,
        )

        claim_id: Optional[str] = None
        cluster_id: Optional[str] = None
        cluster_claim_count = 0
        is_new_cluster = False

        if request.record_claim:
            with self._lock:
                cluster_id, cluster_claim_count, is_new_cluster = self._assign_cluster(
                    normalized_text=normalized,
                    language=detected_lang,
                    verdict=verdict,
                    matched_fact_id=matched_fact.fact_id if matched_fact else None,
                    claim_vec=claim_vec,
                    timestamp=timestamp,
                )
                claim_id = f"claim-{uuid.uuid4().hex[:10]}"
                self.db.insert_claim(
                    SubmittedClaimRecord(
                        id=claim_id,
                        text=request.text.strip(),
                        normalized_text=normalized,
                        language=detected_lang,
                        source_channel=request.source_channel.strip() or "web",
                        submitted_at=timestamp,
                        matched_fact_id=matched_fact.fact_id if matched_fact else None,
                        verdict=verdict,
                        similarity_score=round(confidence, 4),
                        cluster_id=cluster_id,
                    )
                )

        return ClaimCheckResponse(
            claim_id=claim_id,
            query_text=request.text,
            normalized_text=normalized,
            detected_language=detected_lang,
            verdict=verdict,
            confidence=round(confidence, 4),
            explanation=explanation,
            matched_fact=matched_fact,
            related_evidence=related,
            live_evidence=live_evidence,
            auto_learned_fact=auto_learned_fact,
            cluster_id=cluster_id,
            cluster_claim_count=cluster_claim_count,
            is_new_cluster=is_new_cluster,
        )
