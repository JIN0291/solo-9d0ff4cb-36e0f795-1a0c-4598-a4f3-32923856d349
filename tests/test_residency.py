"""Behavioural tests for adapter residency (no HTTP)."""

from __future__ import annotations

import asyncio

import numpy as np

from app.adapters import AdapterLoadError, AdapterStore
from app.model import AdapterWeights

D_IN, N_CLASSES, RANK = 8, 4, 3


def make_weights(name: str) -> AdapterWeights:
    seed = sum(ord(c) for c in name)
    rng = np.random.default_rng(seed)
    return AdapterWeights(
        name=name,
        a=rng.normal(size=(D_IN, RANK)),
        b=rng.normal(size=(RANK, N_CLASSES)),
    )


def acquire(store: AdapterStore, name: str):
    """Return (context_manager, weights) so it can be released explicitly."""

    async def _open():
        cm = store.lease(name)
        weights = await cm.__aenter__()
        return cm, weights

    return _open()


async def release(cm) -> None:
    await cm.__aexit__(None, None, None)


def run(coro):
    return asyncio.run(coro)


def test_waiter_does_not_block_hit_on_pinned_adapter():
    """A request queued for a free slot must not delay a cache hit.

    Capacity 1 holds "hot" under an active lease; a request for "other" has
    to wait.  Re-leasing "hot" (a resident hit) must complete immediately.
    """

    async def main():
        async def loader(name: str) -> AdapterWeights:
            return make_weights(name)

        store = AdapterStore(1, loader)
        cm_hot, _ = await acquire(store, "hot")
        waiting = asyncio.create_task(acquire(store, "other"))
        await asyncio.sleep(0.02)
        assert not waiting.done()

        cm_hot2, _ = await asyncio.wait_for(acquire(store, "hot"), timeout=0.5)
        await release(cm_hot2)
        snap = await store.snapshot()
        assert waiting.done() is False  # still waiting, as it should be
        assert any(row["name"] == "hot" and row["pins"] == 1 for row in snap["resident"])

        await release(cm_hot)
        cm_other, _ = await asyncio.wait_for(waiting, timeout=1)
        await release(cm_other)
        return True

    assert run(main()) is True


def test_same_adapter_is_loaded_once_under_concurrency():
    calls: list[str] = []

    async def loader(name: str) -> AdapterWeights:
        calls.append(name)
        await asyncio.sleep(0.05)
        return make_weights(name)

    async def main():
        store = AdapterStore(2, loader)
        holders = await asyncio.gather(
            *(acquire(store, "shared") for _ in range(10)),
            *(acquire(store, "other") for _ in range(5)),
        )
        snap = await store.snapshot()
        for cm, _ in holders:
            await release(cm)
        return snap

    snap = run(main())
    assert sorted(calls) == ["other", "shared"]
    assert snap["stats"]["loads_total"] == 2
    assert snap["resident_count"] == 2


def test_loading_occupies_a_slot_and_failure_returns_it():
    entered = asyncio.Event()
    release_load = asyncio.Event()

    async def loader(name: str) -> AdapterWeights:
        if name == "live":
            entered.set()
            await release_load.wait()
            return make_weights(name)
        raise RuntimeError("disk on fire")

    async def main():
        store = AdapterStore(1, loader)
        live_task = asyncio.create_task(acquire(store, "live"))
        await entered.wait()
        snap_during = await store.snapshot()
        # Capacity 1 is held by the in-flight load, so a second distinct
        # adapter cannot start loading yet.
        queued = asyncio.create_task(acquire(store, "queued"))
        await asyncio.sleep(0.02)
        assert not queued.done()
        release_load.set()
        cm_live, _ = await live_task
        await release(cm_live)
        with_error = None
        try:
            await queued
        except AdapterLoadError as exc:
            with_error = exc
        return snap_during, with_error, await store.snapshot()

    during, error, after = run(main())
    assert during["loading_count"] == 1
    assert during["occupied"] == 1
    assert error is not None and error.adapter == "queued"
    assert after["loading_count"] == 0
    assert after["occupied"] <= 1
    assert after["stats"]["load_failures"] == 1


def test_in_use_adapter_is_never_evicted():
    async def loader(name: str) -> AdapterWeights:
        await asyncio.sleep(0.01)
        return make_weights(name)

    async def main():
        store = AdapterStore(2, loader)
        cm_pinned, _ = await acquire(store, "pinned")
        cm_filler, _ = await acquire(store, "filler")  # both pinned, full
        waiter = asyncio.create_task(acquire(store, "third"))
        await asyncio.sleep(0.05)
        blocked = not waiter.done()
        # Releasing one pin lets "third" in; "pinned" must stay because it is
        # still leased.
        await release(cm_filler)
        cm_third, _ = await asyncio.wait_for(waiter, timeout=1)
        snap = await store.snapshot()
        names = {row["name"] for row in snap["resident"]}
        await release(cm_third)
        await release(cm_pinned)
        return blocked, names

    blocked, names = run(main())
    assert blocked is True
    assert "pinned" in names


def test_waiter_for_resident_adapter_does_not_queue_behind_loading_caller():
    """A caller that only needs resident adapters gets through immediately."""

    async def main():
        gate = asyncio.Event()

        async def loader(name: str) -> AdapterWeights:
            if name == "cold":
                await gate.wait()
            return make_weights(name)

        store = AdapterStore(2, loader)
        cm_warm, _ = await acquire(store, "warm")
        await release(cm_warm)

        stuck_task = asyncio.create_task(acquire(store, "cold"))
        await asyncio.sleep(0.02)
        # The warm path must not wait behind the in-flight cold load.
        cm_warm2, _ = await asyncio.wait_for(acquire(store, "warm"), timeout=0.5)
        await release(cm_warm2)
        stuck_task.cancel()
        try:
            await stuck_task
        except (asyncio.CancelledError, AdapterLoadError):
            pass
        # The shared load outlives the cancelled waiter; let it finish so the
        # loop closes cleanly and the slot is published.
        gate.set()
        for _ in range(100):
            if (await store.snapshot())["loading_count"] == 0:
                break
            await asyncio.sleep(0.01)
        return True

    assert run(main()) is True


def test_unpinned_adapters_are_evicted_lru_before_blocking():
    async def loader(name: str) -> AdapterWeights:
        return make_weights(name)

    async def main():
        store = AdapterStore(2, loader)
        for name in ("one", "two"):
            cm, _ = await acquire(store, name)
            await release(cm)
        # Both are unpinned and idle; "three" should reuse a slot immediately.
        cm_three, _ = await asyncio.wait_for(acquire(store, "three"), timeout=0.5)
        snap = await store.snapshot()
        names = {row["name"] for row in snap["resident"]}
        await release(cm_three)
        return names, snap

    names, snap = run(main())
    assert "three" in names
    assert len(names) == 2
    assert snap["stats"]["evictions"] >= 1


def test_batch_uses_more_adapters_than_capacity_with_exact_values():
    async def loader(name: str) -> AdapterWeights:
        await asyncio.sleep(0.01)
        return make_weights(name)

    names = ["a1", "a2", "a3", "a4"]

    async def main():
        store = AdapterStore(1, loader)
        expected = []
        for name in names:
            cm, weights = await acquire(store, name)
            expected.append(weights.delta().copy())
            await release(cm)
        return expected, await store.snapshot()

    expected, snap = run(main())
    for weights, name in zip(expected, names):
        assert np.array_equal(weights, make_weights(name).delta())
    assert snap["capacity"] == 1
    assert snap["resident_count"] == 1
