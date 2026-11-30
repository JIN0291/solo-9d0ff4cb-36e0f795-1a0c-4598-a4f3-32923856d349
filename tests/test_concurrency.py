"""Concurrent batches against the real ASGI app (shared residency budget)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import numpy as np

from app.main import create_app
from tests.conftest import FEATURES, FEATURES_B, FEATURES_C


def item(adapter, features=FEATURES):
    return {"adapter": adapter, "features": features}


async def _run(app, payloads):
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test", timeout=30
        ) as client:
            max_occupied = 0
            max_resident = 0
            stop = asyncio.Event()

            async def sampler():
                nonlocal max_occupied, max_resident
                while not stop.is_set():
                    snap = (await client.get("/adapters")).json()
                    max_occupied = max(max_occupied, snap["occupied"])
                    max_resident = max(max_resident, snap["resident_count"])
                    await asyncio.sleep(0.005)

            sampler_task = asyncio.create_task(sampler())
            responses = await asyncio.gather(
                *(client.post("/predict", json=p) for p in payloads)
            )
            stop.set()
            await sampler_task
            snap = (await client.get("/adapters")).json()
            return responses, snap, max_occupied, max_resident


def test_concurrent_batches_never_exceed_shared_capacity(artifact_root: Path, tmp_path: Path):
    app = create_app(
        artifact_dir=artifact_root,
        adapter_dir=artifact_root / "adapters",
        residency_capacity=2,
        load_delay_ms=80,
        registry_db=tmp_path / "registry.sqlite3",
    )
    batch_a = {"items": [item("finance", f) for f in (FEATURES, FEATURES_B, FEATURES_C, FEATURES)]}
    batch_b = {
        "items": [
            item("logistics", FEATURES_B),
            item("support", FEATURES_C),
            item("risk", FEATURES),
            item("logistics", FEATURES),
        ]
    }
    batch_c = {"items": [item("support", FEATURES), item("finance", FEATURES_C)]}

    responses, snap, max_occupied, max_resident = asyncio.run(
        _run(app, [batch_a, batch_b, batch_c])
    )

    assert [r.status_code for r in responses] == [200, 200, 200], [
        r.text for r in responses
    ]
    assert max_occupied <= 2, f"residency budget exceeded: {max_occupied}"
    assert max_resident <= 2
    assert snap["loading_count"] == 0
    assert snap["resident_count"] <= 2
    # Capacity 2 with 4 distinct adapters across 3 interleaved batches means
    # evictions and reloads are expected; every distinct adapter must still
    # have been loaded, and duplicate simultaneous loads must be coalesced.
    assert snap["stats"]["loads_total"] >= 4
    assert snap["stats"]["cache_hits"] > 0

    # Every row still matches offline one-at-a-time reference inference.
    from app.artifacts import load_adapter_sync, load_base

    base, _labels = load_base(artifact_root)
    for response, batch in zip(responses, (batch_a, batch_b, batch_c)):
        results = response.json()["results"]
        assert [r["adapter"] for r in results] == [
            it["adapter"] for it in batch["items"]
        ]
        assert [r["index"] for r in results] == list(range(len(batch["items"])))
        for result, it in zip(results, batch["items"]):
            weights = load_adapter_sync(artifact_root / "adapters", it["adapter"])
            expected = base.logits(np.asarray(it["features"]), weights)
            assert np.allclose(result["logits"], expected, atol=0, rtol=1e-12)
            assert result["label"] == int(np.argmax(expected))
