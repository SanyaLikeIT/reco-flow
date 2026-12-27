"""One FastAPI application for offline model serving and operational interactions."""

import logging
import time
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from recoflow.api.database import (
    Base,
    DatasetState,
    Interaction,
    Item,
    Outbox,
    Profile,
    make_engine,
)
from recoflow.api.events import EventConflict, enqueue_event, process_event
from recoflow.api.logging import configure_logging
from recoflow.api.registry import ArtifactRegistry
from recoflow.api.schemas import (
    EventResponse,
    HistoryResponse,
    InteractionEvent,
    ItemResponse,
    RecommendationResponse,
)
from recoflow.api.settings import Settings

logger = logging.getLogger("recoflow.api")


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        database = make_url(settings.database_url)
        if database.drivername.startswith("sqlite") and database.database not in {None, ":memory:"}:
            Path(database.database).parent.mkdir(parents=True, exist_ok=True)
        app.state.engine = make_engine(settings.database_url)
        Base.metadata.create_all(app.state.engine)
        app.state.registry = None
        try:
            app.state.registry = ArtifactRegistry(settings.artifact_dir, settings.prepared_dir)
        except (ValueError, OSError, KeyError):
            logger.exception("artifact_initialization_failed")
        yield
        app.state.engine.dispose()

    app = FastAPI(title="RecoFlow API", version="0.1.0", lifespan=lifespan)
    counters, total_ms, metrics_lock = Counter(), [0.0], Lock()

    @app.middleware("http")
    async def request_log(request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration = (time.perf_counter() - start) * 1000
        route = getattr(request.scope.get("route"), "path", "unmatched")
        with metrics_lock:
            counters[f"{request.method} {route} {response.status_code}"] += 1
            total_ms[0] += duration
        logger.info(
            "http_request",
            extra={
                "method": request.method,
                "route": route,
                "status": response.status_code,
                "duration_ms": round(duration, 3),
            },
        )
        return response

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request, _error):
        logger.error("database_operation_failed")
        return JSONResponse(status_code=503, content={"detail": "Database unavailable"})

    def database_session():
        with Session(app.state.engine) as session:
            yield session

    def registry():
        value = app.state.registry
        if value is None or not value.models:
            raise HTTPException(503, "Trained model artifacts are unavailable")
        return value

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(db: Annotated[Session, Depends(database_session)]):
        db.execute(text("SELECT 1"))
        artifacts = registry()
        state = db.get(DatasetState, "interactions")
        if not state or state.digest != artifacts.frozen["data_sha256"]:
            raise HTTPException(503, "Database profiles do not match the model dataset")
        return {
            "status": "ready",
            "models": len(artifacts.models),
            "events_mode": settings.events_mode,
        }

    @app.get("/models")
    def available_models():
        return registry().available()

    @app.get("/domains", response_model=list[str])
    def domains(db: Annotated[Session, Depends(database_session)]):
        return db.scalars(select(Item.domain).distinct().order_by(Item.domain)).all()

    @app.get("/users", response_model=list[str])
    def users(
        db: Annotated[Session, Depends(database_session)],
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        return db.scalars(
            select(Profile.user_id).order_by(Profile.user_id).offset(offset).limit(limit)
        ).all()

    @app.get("/items", response_model=list[ItemResponse])
    def items(
        db: Annotated[Session, Depends(database_session)],
        domain: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ):
        query = select(Item).order_by(Item.item_id).limit(limit)
        if domain:
            query = query.where(Item.domain == domain)
        return db.scalars(query).all()

    @app.get("/users/{user_id}/history", response_model=list[HistoryResponse])
    def history(
        user_id: str,
        db: Annotated[Session, Depends(database_session)],
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    ):
        if not db.get(Profile, user_id):
            raise HTTPException(404, "Unknown profile")
        rows = db.execute(
            select(Interaction, Item)
            .join(Item)
            .where(Interaction.user_id == user_id)
            .order_by(Interaction.occurred_at_ms.desc(), Interaction.event_id)
            .limit(limit)
        ).all()
        return [
            {
                "event_id": row.event_id,
                "item": item,
                "occurred_at_ms": row.occurred_at_ms,
                "event_type": row.event_type,
                "source": row.source,
            }
            for row, item in reversed(rows)
        ]

    @app.get("/recommendations", response_model=RecommendationResponse)
    def recommendations(
        user_id: str,
        model: str,
        db: Annotated[Session, Depends(database_session)],
        domain: str | None = None,
        k: Annotated[int, Query(ge=1, le=100)] = 10,
    ):
        if not db.get(Profile, user_id):
            raise HTTPException(404, "Unknown profile")
        artifacts = registry()
        if model not in artifacts.models:
            raise HTTPException(404, "Unknown model")
        rows = db.scalars(
            select(Interaction)
            .where(Interaction.user_id == user_id)
            .order_by(Interaction.occurred_at_ms, Interaction.event_id)
        ).all()
        context = [row.item_id for row in rows]
        start = time.perf_counter()
        try:
            ranked, length, chosen_domain = artifacts.recommend(model, context, domain, k)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        return {
            "user_id": user_id,
            "model": model,
            "domain": chosen_domain,
            "items": ranked,
            "history_length": length,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    @app.post("/interactions", status_code=202, response_model=EventResponse)
    def record_interaction(
        value: InteractionEvent, db: Annotated[Session, Depends(database_session)]
    ):
        if not db.get(Profile, value.user_id) or not db.get(Item, value.item_id):
            raise HTTPException(404, "Unknown profile or item")
        try:
            if settings.events_mode == "kafka":
                created = enqueue_event(db, value)
                state = "queued"
            else:
                created = process_event(db, value)
                state = "recorded"
            db.commit()
        except EventConflict as error:
            db.rollback()
            raise HTTPException(409, str(error)) from error
        return {"event_id": str(value.event_id), "status": state if created else "duplicate"}

    @app.get("/evaluations")
    def evaluations():
        try:
            return registry().evaluations()
        except (ValueError, OSError) as exc:
            raise HTTPException(503, "Evaluation report unavailable or inconsistent") from exc

    @app.get("/metrics")
    def operational_metrics(db: Annotated[Session, Depends(database_session)]):
        with metrics_lock:
            snapshot, elapsed = dict(counters), total_ms[0]
        return {
            "http_requests": snapshot,
            "http_duration_ms_total": elapsed,
            "profiles": db.scalar(select(func.count()).select_from(Profile)),
            "catalog_items": db.scalar(select(func.count()).select_from(Item)),
            "interactions": db.scalar(select(func.count()).select_from(Interaction)),
            "outbox_pending": db.scalar(
                select(func.count()).select_from(Outbox).where(Outbox.published.is_(False))
            ),
        }

    return app


app = create_app()
