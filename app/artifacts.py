"""Loading base weights and LoRA adapters from the local filesystem."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import numpy as np

from .adapters import ADAPTER_NAME_RE, AdapterLoadError
from .model import AdapterWeights, LinearClassifier


def _load_npz_array(path: Path, key: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        if key not in data:
            raise KeyError(f"{path.name} is missing array {key!r}")
        return np.array(data[key], dtype=np.float64)


def load_base(artifact_dir: Path) -> tuple[LinearClassifier, list[str]]:
    meta_path = artifact_dir / "model.json"
    meta = json.loads(meta_path.read_text())
    weight = _load_npz_array(artifact_dir / "base_weight.npz", "weight")
    bias = _load_npz_array(artifact_dir / "base_weight.npz", "bias")
    classifier = LinearClassifier(weight, bias)
    labels = list(meta["labels"])
    if len(labels) != classifier.n_classes:
        raise ValueError(
            f"{len(labels)} labels but base model has {classifier.n_classes} classes"
        )
    return classifier, labels


def adapter_dir(adapter_root: Path, name: str) -> Path:
    if not ADAPTER_NAME_RE.match(name):
        raise AdapterLoadError(name, "invalid adapter name")
    return adapter_root / f"{name}.npz"


def load_adapter_sync(adapter_root: Path, name: str) -> AdapterWeights:
    """Blocking adapter read; call via ``asyncio.to_thread`` from the API."""
    path = adapter_dir(adapter_root, name)
    if not path.is_file():
        raise AdapterLoadError(name, f"adapter file not found: {path.name}")
    try:
        with np.load(path, allow_pickle=False) as data:
            if "a" not in data or "b" not in data:
                raise ValueError("adapter archive needs arrays 'a' and 'b'")
            a = np.array(data["a"], dtype=np.float64)
            b = np.array(data["b"], dtype=np.float64)
    except Exception as exc:  # noqa: BLE001 - corruption is a load failure
        raise AdapterLoadError(name, f"cannot read {path.name}: {exc}") from exc

    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise AdapterLoadError(
            name, f"bad adapter shapes: a={a.shape}, b={b.shape}"
        )
    return AdapterWeights(name=name, a=a, b=b)


async def load_adapter(adapter_root: Path, name: str) -> AdapterWeights:
    return await asyncio.to_thread(load_adapter_sync, adapter_root, name)


def discover_adapters(adapter_root: Path) -> list[str]:
    if not adapter_root.is_dir():
        return []
    names = []
    for entry in adapter_root.iterdir():
        if entry.suffix == ".npz" and ADAPTER_NAME_RE.match(entry.stem):
            names.append(entry.stem)
    return sorted(names)


def adapter_artifact_names(adapter_root: Path, name: str) -> str:
    path = adapter_dir(adapter_root, name)
    return os.fspath(path)
