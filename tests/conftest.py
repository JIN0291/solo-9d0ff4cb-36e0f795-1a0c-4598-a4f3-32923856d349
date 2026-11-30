"""Shared fixtures: build artifacts into a temp dir and mount the app."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from tools.build_artifacts import ADAPTERS, build  # noqa: E402


@pytest.fixture(scope="session")
def artifact_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("artifacts")
    build(out)
    return out


@pytest.fixture()
def make_client(artifact_root: Path, tmp_path: Path):
    clients: list[TestClient] = []

    def _make(capacity: int = 2, load_delay_ms: int = 0) -> TestClient:
        app = create_app(
            artifact_dir=artifact_root,
            adapter_dir=artifact_root / "adapters",
            residency_capacity=capacity,
            load_delay_ms=load_delay_ms,
            registry_db=tmp_path / "registry.sqlite3",
        )
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield _make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture()
def client(make_client) -> TestClient:
    return make_client(capacity=2)


FEATURES = [0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, -0.8]
FEATURES_B = [0.2, 0.1, -0.3, 0.5, 0.2, -0.1, 0.4, 0.3]
FEATURES_C = [0.3, -0.1, 0.2, 0.1, 0.4, -0.6, 0.1, 0.2]

ADAPTER_NAMES = sorted(ADAPTERS)
