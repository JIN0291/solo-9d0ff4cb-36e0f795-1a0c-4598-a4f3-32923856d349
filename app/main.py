"""FastAPI app: batched classification with per-row LoRA adapters."""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from .artifacts import discover_adapters, load_adapter, load_base
from .adapters import AdapterLoadError, AdapterStore
from .model import LinearClassifier
from .registry import PredictionRegistry, ReviewError, new_prediction_id
from .schemas import (
    AdapterResidency,
    BatchTiming,
    ConfusionMatrixResponse,
    ErrorDetail,
    PredictionRecord,
    PredictRequest,
    PredictResponse,
    PredictResult,
    ReviewRequest,
    ReviewResponse,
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
    registry_db: str | os.PathLike | None = None,
) -> FastAPI:
    artifacts = Path(
        artifact_dir or os.environ.get("ARTIFACT_DIR", "/app/artifacts")
    )
    adapters = Path(
        adapter_dir or os.environ.get("ADAPTER_DIR", "/app/artifacts/adapters")
    )
    db_path = Path(
        registry_db
        or os.environ.get("REGISTRY_DB", "/app/data/predictions.sqlite3")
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
        registry = PredictionRegistry(db_path)
        app.state.predictor = predictor
        app.state.store = store
        app.state.registry = registry
        app.state.adapter_names = discover_adapters(adapters)
        LOG.info(
            "base model loaded from %s (features=%d classes=%d); %d adapter files; capacity=%d",
            artifacts,
            base.n_features,
            base.n_classes,
            len(app.state.adapter_names),
            capacity,
        )
        try:
            yield
        finally:
            registry.close()

    app = FastAPI(
        title="Batched LoRA Classifier",
        version="1.1.0",
        description=(
            "NumPy linear classifier with per-row LoRA adapters and a shared "
            "residency budget. Rows are scored in input order, identical to "
            "one-at-a-time inference. A batch may touch more distinct adapters "
            "than the residency cap; adapters are leased per row and slots are "
            "recycled. Loading adapters occupy a slot; a failed load releases "
            "it and fails the batch; in-use adapters are never evicted. "
            "Every scored row is persisted with a prediction id and the exact "
            "adapter weight version used, so human review labels can be "
            "attached (even after a restart) and confusion matrices compared "
            "across same-named adapter weight swaps."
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
            "registry_db": str(db_path),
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
        registry: PredictionRegistry = request.app.state.registry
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

        # The whole batch was scored successfully: register every row,
        # stamping each with its own id and the weight version actually used.
        now = time.time()
        registered: list[PredictResult] = []
        persist_rows: list[dict] = []
        for row in results:
            prediction_id = new_prediction_id()
            row["prediction_id"] = prediction_id
            row["created_at"] = now
            persist_rows.append({"batch_id": batch_id, **row})
            registered.append(PredictResult(**row))
        registry.register_predictions(persist_rows)

        snapshot = await request.app.state.store.snapshot()
        return PredictResponse(
            batch_id=batch_id,
            results=registered,
            timing=BatchTiming(**timing),
            residency=snapshot,
        )

    @app.post(
        "/reviews",
        response_model=ReviewResponse,
        summary="Attach (or update) a human review label for one prediction",
        responses={
            404: {"model": ErrorDetail, "description": "Unknown prediction id"},
            409: {"model": ErrorDetail, "description": "Same revision, different label"},
            422: {"model": ErrorDetail, "description": "Schema validation error"},
        },
    )
    async def submit_review(rev_req: ReviewRequest, request: Request):
        predictor: Predictor = request.app.state.predictor
        n_classes = len(predictor.labels)
        if not 0 <= rev_req.review_label < n_classes:
            return JSONResponse(
                status_code=422,
                content={
                    "detail": {
                        "code": "invalid_label",
                        "message": (
                            f"review_label must be in [0, {n_classes - 1}] "
                            f"for this {n_classes}-class model"
                        ),
                        "prediction_id": rev_req.prediction_id,
                        "incoming_label": rev_req.review_label,
                    }
                },
            )

        registry: PredictionRegistry = request.app.state.registry
        try:
            outcome = registry.apply_review(
                rev_req.prediction_id, rev_req.revision, rev_req.review_label
            )
        except ReviewError as exc:
            content: dict = {
                "code": exc.code,
                "message": exc.message,
                "prediction_id": rev_req.prediction_id,
                "revision": rev_req.revision,
                "incoming_label": rev_req.review_label,
            }
            if exc.code == "revision_conflict":
                content["stored_label"] = exc.stored_label  # type: ignore[attr-defined]
            return JSONResponse(
                status_code=exc.status_code, content={"detail": content}
            )

        return ReviewResponse(
            prediction_id=rev_req.prediction_id,
            status=outcome["status"],
            reason=outcome["reason"],
            revision=rev_req.revision,
            review_label=rev_req.review_label,
            stored_revision=outcome.get("stored_revision"),
            stored_label=outcome.get("stored_label"),
        )

    @app.get(
        "/predictions/{prediction_id}",
        response_model=PredictionRecord,
        summary="Look up one registered prediction and its latest review",
        responses={404: {"model": ErrorDetail, "description": "Unknown id"}},
    )
    async def get_prediction(prediction_id: str, request: Request):
        registry: PredictionRegistry = request.app.state.registry
        record = registry.get_prediction(prediction_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={
                    "detail": {
                        "code": "prediction_not_found",
                        "message": f"unknown prediction id {prediction_id!r}",
                        "prediction_id": prediction_id,
                    }
                },
            )
        return PredictionRecord(**record)

    @app.get(
        "/confusion-matrix",
        response_model=ConfusionMatrixResponse,
        summary="Confusion matrix for one adapter name + weight version",
        responses={
            404: {
                "model": ErrorDetail,
                "description": "No predictions registered for that pair",
            }
        },
    )
    async def confusion_matrix(
        request: Request,
        adapter: str = Query(..., description="Adapter name, e.g. 'finance'."),
        weight_version: str = Query(
            ..., description="Exact weight version hash returned by /predict."
        ),
    ):
        predictor: Predictor = request.app.state.predictor
        registry: PredictionRegistry = request.app.state.registry
        result = registry.confusion_matrix(
            adapter, weight_version, len(predictor.labels)
        )
        if result is None:
            return JSONResponse(
                status_code=404,
                content={
                    "detail": {
                        "code": "unknown_adapter_version",
                        "message": (
                            f"no registered predictions for adapter {adapter!r} "
                            f"at weight_version {weight_version!r}"
                        ),
                        "adapter": adapter,
                    }
                },
            )
        return ConfusionMatrixResponse(**result)

    @app.exception_handler(AdapterLoadError)
    async def _adapter_error(_: Request, exc: AdapterLoadError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": {"code": "adapter_load_failed", "message": str(exc), "adapter": exc.adapter}},
        )

    return app


app = create_app()
