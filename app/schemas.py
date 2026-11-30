"""Schemas for the batch inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from .adapters import ADAPTER_NAME_RE


class BatchItem(BaseModel):
    adapter: str = Field(
        ...,
        description="Name of the LoRA adapter to apply to this row.",
        examples=["finance"],
    )
    features: list[float] = Field(
        ...,
        min_length=1,
        description="Feature vector; length must equal the base model input dim.",
        examples=[[0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]],
    )
    external_id: str | None = Field(
        default=None,
        description="Opaque caller-supplied row id, echoed back in the result.",
    )

    @field_validator("adapter")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        if not ADAPTER_NAME_RE.match(value):
            raise ValueError(
                "adapter must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
            )
        return value


class PredictRequest(BaseModel):
    items: list[BatchItem] = Field(
        ..., min_length=1, max_length=2048, description="Rows in input order."
    )
    return_probabilities: bool = Field(
        default=False, description="Include softmax probabilities per row."
    )
    batch_id: str | None = Field(
        default=None, max_length=128, description="Optional caller batch id."
    )


class PredictResult(BaseModel):
    index: int
    prediction_id: str = Field(
        description="Server-issued id used to attach a human review later."
    )
    external_id: str | None
    adapter: str
    label: int
    label_name: str
    weight_version: str = Field(
        description="Content hash of the exact adapter weights used for this "
        "row. Same weights reloaded produce the same version; swapping the "
        "same-named file on disk produces a new one."
    )
    logits: list[float]
    probabilities: list[float] | None = None


class BatchTiming(BaseModel):
    total_ms: float
    residency_wait_ms: float
    compute_ms: float


class PredictResponse(BaseModel):
    batch_id: str | None
    results: list[PredictResult]
    timing: BatchTiming
    residency: dict = Field(
        description="Adapter residency snapshot taken after the batch finished."
    )


class AdapterResidency(BaseModel):
    capacity: int
    occupied: int
    resident_count: int
    loading_count: int
    waiting: dict[str, int] = Field(
        default_factory=dict,
        description="Adapter name -> number of callers waiting for that load.",
    )
    resident: list[dict]
    loading: list[str]
    stats: dict


class ErrorDetail(BaseModel):
    code: str
    message: str
    adapter: str | None = None
    index: int | None = None
    batch_id: str | None = None
    prediction_id: str | None = None
    revision: int | None = None
    stored_label: int | None = None
    incoming_label: int | None = None


class ReviewRequest(BaseModel):
    prediction_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Id returned by POST /predict for the row being reviewed.",
    )
    review_label: int = Field(
        ...,
        ge=0,
        description="Human-corrected class index (0-based; validated against "
        "the base model's class count by the server).",
    )
    revision: int = Field(
        ...,
        ge=0,
        description="Monotonic revision of the human decision for this "
        "prediction. Older revisions are ignored; equal revision with a "
        "different label conflicts.",
    )


class ReviewResponse(BaseModel):
    prediction_id: str
    status: str = Field(
        description="'stored' when the review was recorded, 'ignored' for a "
        "stale revision or an identical retry."
    )
    reason: str | None = Field(
        default=None,
        description="When ignored: 'stale_revision' or 'duplicate_retry'.",
    )
    revision: int
    review_label: int
    stored_revision: int | None = None
    stored_label: int | None = None


class PredictionRecord(BaseModel):
    prediction_id: str
    batch_id: str
    adapter: str
    weight_version: str
    label: int = Field(description="Model-predicted label.")
    label_name: str
    row_index: int
    external_id: str | None
    created_at: float
    review_revision: int | None = None
    review_label: int | None = Field(
        default=None, description="Latest human review label, if any."
    )


class ConfusionMatrixResponse(BaseModel):
    adapter: str
    weight_version: str
    matrix: list[list[int]] = Field(
        description="Rows = predicted label, columns = latest human review "
        "label; each reviewed prediction contributes exactly one cell."
    )
    predictions_total: int
    reviewed_total: int
    unreviewed_total: int
