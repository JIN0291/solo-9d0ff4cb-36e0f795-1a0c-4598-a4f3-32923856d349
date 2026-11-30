"""FastAPI app: batched classification with per-row LoRA adapters."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .artifacts import discover_adapters, load_adapter, load_base
from .adapters import AdapterLoadError, AdapterStore
from .model import LinearClassifier
from .schemas import (
    AdapterResidency,
    BatchTiming,
    ErrorDetail,
    PredictRequest,
    PredictResponse,
    PredictResult,
)
from .service import BatchError, Predictor, new_batch_id

LOG = logging.getLogger("adapter_classifier")


def _make_loader(adapter_root: Path, base: LinearClassifier):
    """Load an adapter and validate it against the one base model."""

    async def _load(name: str):
        weights = await load_adapter(adapter_root, name)
        if weights.a.shape[0] != base.n_features or weights.b.shape[1] != base.n_classes:
            raise AdapterLoadError(
                name,
                f"adapter shapes a={weights.a.shape} b={weights.b.shape} "
                f"do not match base ({base.n_features} in, {base.n_classes} out)",
            )
        return weights

    return _load


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def create_app(
    *,
    artifact_dir: str | os.PathLike | None = None,
    adapter_dir: str | os.PathLike | None = None,
    residency_capacity: int | None = None,
    load_delay_ms: int | None = None,
) -> FastAPI:
    artifacts = Path(
        artifact_dir or os.environ.get("ARTIFACT_DIR", "/app/artifacts")
    )
    adapters = Path(
        adapter_dir or os.environ.get("ADAPTER_DIR", "/app/artifacts/adapters")
    )
    capacity = (
        residency_capacity
        if residency_capacity is not None
        else _env_int("ADAPTER_RESIDENCY_CAPACITY", 2)
    )
    delay = (
        load_delay_ms
        if load_delay_ms is not None
        else _env_int("ADAPTER_LOAD_DELAY_MS", 0)
    )
    if capacity < 1:
        raise ValueError("ADAPTER_RESIDENCY_CAPACITY must be >= 1")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        base, labels = load_base(artifacts)
        # One copy of the base weights for the whole process.
        store = AdapterStore(
            capacity,
            _make_loader(adapters, base),
            load_delay_ms=delay,
        )
        predictor = Predictor(base, store, labels)
        app.state.predictor = predictor
        app.state.store = store
        app.state.adapter_names = discover_adapters(adapters)
        LOG.info(
            "base model loaded from %s (features=%d classes=%d); %d adapter files; capacity=%d",
            artifacts,
            base.n_features,
            base.n_classes,
            len(app.state.adapter_names),
            capacity,
        )
        yield

    app = FastAPI(
        title="Batched LoRA Classifier",
        version="1.0.0",
        description=(
            "NumPy linear classifier with per-row LoRA adapters and a shared "
            "residency budget. Rows are scored in input order, identical to "
            "one-at-a-time inference. A batch may touch more distinct adapters "
            "than the residency cap; adapters are leased per row and slots are "
            "recycled. Loading adapters occupy a slot; a failed load releases "
            "it and fails the batch; in-use adapters are never evicted."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health(request: Request) -> dict:
        store: AdapterStore = request.app.state.store
        snap = await store.snapshot()
        return {
            "status": "ok",
            "base_model": {
                "features": request.app.state.predictor.n_features,
                "classes": len(request.app.state.predictor.labels),
            },
            "adapter_files": request.app.state.adapter_names,
            "residency_capacity": snap["capacity"],
        }

    @app.get(
        "/adapters",
        response_model=AdapterResidency,
        summary="Current adapter residency / slot usage",
    )
    async def adapter_residency(request: Request) -> dict:
        return await request.app.state.store.snapshot()

    @app.post(
        "/predict",
        response_model=PredictResponse,
        summary="Score one batch; each row names its adapter",
        responses={
            400: {"model": ErrorDetail, "description": "Bad feature vector"},
            422: {"model": ErrorDetail, "description": "Schema validation error"},
            503: {
                "model": ErrorDetail,
                "description": "Adapter could not load; batch rejected",
            },
        },
    )
    async def predict(req: PredictRequest, request: Request) -> PredictResponse:
        batch_id = req.batch_id or new_batch_id()
        predictor: Predictor = request.app.state.predictor
        items = [(row.adapter, row.features, row.external_id) for row in req.items]
        try:
            results, timing = await predictor.predict_batch(
                items, return_probabilities=req.return_probabilities
            )
        except BatchError as exc:
            status = 400 if exc.code == "invalid_features" else 503
            LOG.warning("batch %s failed: %s (%s)", batch_id, exc.code, exc.message)
            return JSONResponse(
                status_code=status,
                content={
                    "detail": {
                        "code": exc.code,
                        "message": exc.message,
                        "adapter": exc.adapter,
                        "index": exc.index,
                        "batch_id": batch_id,
                    }
                },
            )

        snapshot = await request.app.state.store.snapshot()
        return PredictResponse(
            batch_id=batch_id,
            results=[PredictResult(**r) for r in results],
            timing=BatchTiming(**timing),
            residency=snapshot,
        )

    @app.exception_handler(AdapterLoadError)
    async def _adapter_error(_: Request, exc: AdapterLoadError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": {"code": "adapter_load_failed", "message": str(exc), "adapter": exc.adapter}},
        )

    return app


app = create_app()
