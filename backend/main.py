"""FastAPI entrypoint serving REST APIs and the HTML/CSS/JS frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.database import (
    AnalyticsResponse,
    ClaimCheckRequest,
    ClaimCheckResponse,
    FactCreateRequest,
    FactRecord,
    IngestLiveResponse,
    RumorClusterDetail,
    RumorClusterSummary,
    RumorDatabase,
    SubmittedClaimRecord,
)
from backend.model import PROJECT_ROOT, EmbedderProtocol, Settings, get_settings
from backend.verdict import FactCheckService, LiveEvidenceRetriever


def create_app(
    db: Optional[RumorDatabase] = None,
    embedder: Optional[EmbedderProtocol] = None,
    settings: Optional[Settings] = None,
    auto_seed: bool = True,
    retriever: Optional[LiveEvidenceRetriever] = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    app_settings = settings or get_settings()

    def _init_services(target_app: FastAPI) -> None:
        if getattr(target_app.state, "service", None) is not None:
            return
        target_db = db or RumorDatabase(app_settings.database_path)
        target_service = FactCheckService(
            db=target_db,
            embedder=embedder,
            settings=app_settings,
            retriever=retriever,
        )
        if auto_seed and not target_db.list_facts(limit=1):
            target_service.seed_if_empty(include_sample_rumors=True, reset=False)

        target_app.state.db = target_db
        target_app.state.service = target_service
        target_app.state.settings = app_settings

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        _init_services(fastapi_app)
        yield

    app = FastAPI(
        title="Multilingual Fact-Checker & Rumor Tracker API",
        description=(
            "Cross-lingual claim verification and rumor clustering across Tamil, Hindi, and English "
            "using LaBSE, FAISS, and live RSS/Wikipedia retrieval."
        ),
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_services(request: Request) -> tuple[RumorDatabase, FactCheckService]:
        if getattr(request.app.state, "service", None) is None:
            _init_services(request.app)
        return request.app.state.db, request.app.state.service

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        database, _ = _get_services(request)
        analytics = database.get_analytics()
        return {
            "status": "ok",
            "embedding_model": app_settings.embedding_model,
            "total_facts": analytics.total_facts,
            "total_clusters": analytics.total_clusters,
            "total_claims": analytics.total_claims,
        }

    @app.post("/check-claim", response_model=ClaimCheckResponse)
    def check_claim(payload: ClaimCheckRequest, request: Request) -> ClaimCheckResponse:
        _, service = _get_services(request)
        try:
            return service.check_claim(payload)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @app.get("/facts", response_model=list[FactRecord])
    def list_facts(request: Request, limit: int = 500) -> list[FactRecord]:
        database, _ = _get_services(request)
        return database.list_facts(limit=limit)

    @app.post("/facts", response_model=FactRecord, status_code=status.HTTP_201_CREATED)
    def add_fact(payload: FactCreateRequest, request: Request) -> FactRecord:
        _, service = _get_services(request)
        try:
            return service.add_fact(payload)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

    @app.get("/clusters", response_model=list[RumorClusterSummary])
    def list_clusters(request: Request, limit: int = 100) -> list[RumorClusterSummary]:
        database, _ = _get_services(request)
        return database.list_clusters(limit=limit)

    @app.get("/clusters/{cluster_id}", response_model=RumorClusterDetail)
    def get_cluster(cluster_id: str, request: Request) -> RumorClusterDetail:
        database, _ = _get_services(request)
        detail = database.get_cluster_detail(cluster_id)
        if detail is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Rumor cluster '{cluster_id}' not found.",
            )
        return detail

    @app.get("/claims/recent", response_model=list[SubmittedClaimRecord])
    def list_recent_claims(request: Request, limit: int = 200) -> list[SubmittedClaimRecord]:
        database, _ = _get_services(request)
        return database.list_recent_claims(limit=limit)

    @app.get("/analytics", response_model=AnalyticsResponse)
    def analytics(request: Request) -> AnalyticsResponse:
        database, _ = _get_services(request)
        return database.get_analytics()

    @app.post("/ingest-live", response_model=IngestLiveResponse)
    def ingest_live(request: Request, limit_per_feed: int = 8) -> IngestLiveResponse:
        _, service = _get_services(request)
        return service.ingest_live_fact_checks(limit_per_feed=limit_per_feed)

    frontend_dir: Path = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run("backend.main:app", host=cfg.api_host, port=cfg.api_port, reload=True)
