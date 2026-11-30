"""Tiny NumPy linear classifier with optional rank-r LoRA adapters.

A base model is a single (D_in, N_CLASSES) matrix.  An adapter is a
low-rank update (A: D_in x rank, B: rank x N_CLASSES) whose effective
weight is ``W_base + A @ B``.  Everything is pure NumPy so a "model" is
just a couple of small arrays that can be loaded from disk atomically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdapterWeights:
    name: str
    a: np.ndarray  # (D_in, rank)
    b: np.ndarray  # (rank, N_CLASSES)

    def delta(self) -> np.ndarray:
        return self.a @ self.b


def weight_version(weights: AdapterWeights) -> str:
    """Stable content id for the exact weights a row was scored with.

    The digest covers the adapter name, dtypes, shapes and the raw bytes of
    both factor matrices.  Re-loading an unchanged same-named file yields the
    same version; replacing the file with different arrays yields a different
    one, even though the adapter name on disk did not change.
    """
    digest = hashlib.sha256()
    digest.update(weights.name.encode("utf-8"))
    digest.update(b"\x00")
    for array in (weights.a, weights.b):
        canonical = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(str(canonical.dtype).encode("ascii"))
        digest.update(str(canonical.shape).encode("ascii"))
        digest.update(canonical.tobytes())
    return "sha256:" + digest.hexdigest()


class LinearClassifier:
    """Base weights plus an optional adapter, evaluated with NumPy."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray):
        if weight.ndim != 2:
            raise ValueError("base weight must be 2-D (D_in, N_CLASSES)")
        if bias.shape != (weight.shape[1],):
            raise ValueError("bias shape must match output classes")
        self._weight = np.asarray(weight, dtype=np.float64)
        self._bias = np.asarray(bias, dtype=np.float64)

    @property
    def n_features(self) -> int:
        return self._weight.shape[0]

    @property
    def n_classes(self) -> int:
        return self._weight.shape[1]

    def effective_weight(self, adapter: AdapterWeights | None) -> np.ndarray:
        if adapter is None:
            return self._weight
        if adapter.a.shape[0] != self.n_features:
            raise ValueError("adapter input dim does not match base model")
        if adapter.b.shape[1] != self.n_classes:
            raise ValueError("adapter output dim does not match base model")
        return self._weight + adapter.a @ adapter.b

    def logits(self, features: np.ndarray, adapter: AdapterWeights | None) -> np.ndarray:
        weight = self.effective_weight(adapter)
        return features @ weight + self._bias

    def predict(self, features: np.ndarray, adapter: AdapterWeights | None) -> np.ndarray:
        return np.argmax(self.logits(features, adapter), axis=-1)

    def probabilities(self, features: np.ndarray, adapter: AdapterWeights | None) -> np.ndarray:
        logits = self.logits(features, adapter)
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        exp = np.exp(logits)
        return exp / np.sum(exp, axis=-1, keepdims=True)
