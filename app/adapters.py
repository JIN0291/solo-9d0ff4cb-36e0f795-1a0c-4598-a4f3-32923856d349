"""Residency manager for LoRA adapters.

Rules implemented here:

* adapter weights are loaded at most once per resident name (single copy);
* a load reserves a residency slot before it starts ("loading counts");
* a failed load releases its reservation and raises ``AdapterLoadError``;
* eviction only considers adapters with zero pins and no waiters,
  least-recently-used first;
* a caller that needs a new slot waits on a condition without holding the
  lock, so a caller that only needs an already-resident adapter is never
  blocked behind it;
* a batch may touch more distinct adapters than the capacity because each
  row releases its lease as soon as that row has been computed.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from .model import AdapterWeights, weight_version

logger = logging.getLogger(__name__)

ADAPTER_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

AdapterLoader = Callable[[str], Awaitable[AdapterWeights]]


class AdapterLoadError(RuntimeError):
    """Raised when an adapter cannot be loaded; fails the whole batch."""

    def __init__(self, adapter: str, reason: str):
        super().__init__(f"failed to load adapter {adapter!r}: {reason}")
        self.adapter = adapter
        self.reason = reason


@dataclass
class ResidentEntry:
    weights: AdapterWeights
    pins: int = 0
    last_used: int = 0
    loaded_at: float = field(default_factory=time.monotonic)

    @property
    def in_use(self) -> bool:
        return self.pins > 0


def _retrieve_exception(task: asyncio.Task) -> None:
    """Prevent "exception was never retrieved" noise for abandoned loads."""
    if not task.cancelled():
        task.exception()


class AdapterStore:
    def __init__(
        self,
        capacity: int,
        loader: AdapterLoader,
        *,
        load_delay_ms: int = 0,
    ):
        if capacity < 1:
            raise ValueError("adapter residency capacity must be >= 1")
        self._capacity = capacity
        self._loader = loader
        self._load_delay = max(0, load_delay_ms) / 1000.0

        self._cond = asyncio.Condition()
        self._resident: dict[str, ResidentEntry] = {}
        self._loading: dict[str, asyncio.Task] = {}
        self._waiters: dict[str, int] = {}
        self._reserved_slots = 0  # slots held by in-flight loads
        self._tick = 0

        self._hits = 0
        self._misses = 0
        self._loads = 0
        self._load_failures = 0
        self._evictions = 0

    # ------------------------------------------------------------------ API

    @asynccontextmanager
    async def lease(self, name: str) -> AsyncIterator[AdapterWeights]:
        """Pin an adapter for the duration of the block.

        The pin is released on exit, whether the block succeeded or not.
        """
        entry = await self._acquire(name)
        try:
            yield entry.weights
        finally:
            await self._release(name)

    async def snapshot(self) -> dict:
        async with self._cond:
            now = time.monotonic()
            resident = [
                {
                    "name": name,
                    "pins": entry.pins,
                    "in_use": entry.in_use,
                    "rank": int(entry.weights.a.shape[1]),
                    "weight_version": weight_version(entry.weights),
                    "resident_seconds": round(now - entry.loaded_at, 3),
                }
                for name, entry in sorted(self._resident.items())
            ]
            return {
                "capacity": self._capacity,
                "occupied": len(self._resident) + self._reserved_slots,
                "resident_count": len(self._resident),
                "loading_count": len(self._loading),
                "waiting": dict(sorted(self._waiters.items())),
                "resident": resident,
                "loading": sorted(self._loading),
                "stats": {
                    "cache_hits": self._hits,
                    "cache_misses": self._misses,
                    "loads_total": self._loads,
                    "load_failures": self._load_failures,
                    "evictions": self._evictions,
                },
            }

    # ------------------------------------------------------------ internals

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _occupied_locked(self) -> int:
        return len(self._resident) + self._reserved_slots

    def _evict_lru_unpinned_locked(self) -> bool:
        candidates = [
            (entry.last_used, name)
            for name, entry in self._resident.items()
            if entry.pins == 0 and self._waiters.get(name, 0) == 0
        ]
        if not candidates:
            return False
        _, name = min(candidates)
        del self._resident[name]
        self._evictions += 1
        logger.info("evicted adapter %s (unpinned, LRU)", name)
        return True

    def _drop_waiter_locked(self, name: str) -> None:
        remaining = self._waiters.get(name, 0) - 1
        if remaining > 0:
            self._waiters[name] = remaining
        else:
            self._waiters.pop(name, None)

    async def _acquire(self, name: str) -> ResidentEntry:
        if not ADAPTER_NAME_RE.match(name):
            raise AdapterLoadError(name, "invalid adapter name")

        registered = False  # this call is counted in self._waiters[name]
        try:
            while True:
                async with self._cond:
                    entry = self._resident.get(name)
                    if entry is not None:
                        entry.pins += 1
                        entry.last_used = self._next_tick()
                        if registered:
                            self._drop_waiter_locked(name)
                            registered = False
                        self._hits += 1
                        return entry

                    task = self._loading.get(name)
                    if task is None:
                        # Make room if needed.  Eviction only touches unpinned
                        # adapters with no callers waiting on them.
                        while self._occupied_locked() >= self._capacity:
                            if not self._evict_lru_unpinned_locked():
                                break
                        if self._occupied_locked() >= self._capacity:
                            # Capacity is fully held by in-use/loading
                            # adapters.  wait() releases the lock, so callers
                            # that only need resident adapters still proceed.
                            await self._cond.wait()
                            continue
                        # Reserve the slot *before* starting the load so an
                        # in-flight load counts against the shared budget.
                        self._reserved_slots += 1
                        self._misses += 1
                        task = asyncio.create_task(
                            self._load_and_publish(name),
                            name=f"adapter-load:{name}",
                        )
                        self._loading[name] = task
                        task.add_done_callback(_retrieve_exception)
                        logger.info("loading adapter %s", name)

                    if not registered:
                        self._waiters[name] = self._waiters.get(name, 0) + 1
                        registered = True

                # Somebody (possibly this call) is loading the adapter.
                # Shield the shared task so one cancelled waiter does not
                # cancel the load for the others.
                await asyncio.shield(task)
                # Success: loop again to pin the now-resident entry.
        finally:
            if registered:
                async with self._cond:
                    self._drop_waiter_locked(name)
                    self._cond.notify_all()

    async def _load_and_publish(self, name: str) -> None:
        reason = "load cancelled"
        try:
            if self._load_delay:
                await asyncio.sleep(self._load_delay)
            weights = await self._loader(name)
            if weights.name != name:
                raise ValueError(
                    f"loader returned adapter {weights.name!r} for {name!r}"
                )
        except asyncio.CancelledError:
            await self._fail(name, reason)
            raise
        except AdapterLoadError as exc:
            await self._fail(name, exc.reason)
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as AdapterLoadError
            reason = str(exc) or type(exc).__name__
            await self._fail(name, reason)
            raise AdapterLoadError(name, reason) from exc

        async with self._cond:
            self._loading.pop(name, None)
            self._reserved_slots -= 1
            self._resident[name] = ResidentEntry(
                weights=weights, pins=0, last_used=self._next_tick()
            )
            self._loads += 1
            self._cond.notify_all()
        logger.info("adapter %s resident", name)

    async def _fail(self, name: str, reason: str) -> None:
        async with self._cond:
            self._loading.pop(name, None)
            self._reserved_slots -= 1
            self._load_failures += 1
            self._cond.notify_all()
        logger.warning("adapter %s failed to load: %s", name, reason)

    async def _release(self, name: str) -> None:
        async with self._cond:
            entry = self._resident.get(name)
            if entry is not None and entry.pins > 0:
                entry.pins -= 1
                entry.last_used = self._next_tick()
            self._cond.notify_all()
