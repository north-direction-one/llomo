"""On-demand loading for the single-model modes (embedding, reranking).

Generation has :class:`~llomo.engine.model_registry.ModelRegistry`, which boots
an engine the first time a request names it. Embedding and reranking instances
serve exactly one pinned model, so they had no registry — and therefore loaded
that model in the app's lifespan, at startup, whether or not anyone ever asked
it to embed anything.

``LazyRunner`` gives those two modes the same on-demand behaviour: an instance
nobody is embedding with costs a Python process, and the weights are mapped by
the first `/embed` or `/rerank` request. Set ``LLOMO_PRELOAD=1`` to go back to
loading at startup — worth it when the first request's latency matters more
than idle memory.
"""
from __future__ import annotations

import asyncio
from typing import Callable, Generic, Optional, TypeVar

from fastapi.concurrency import run_in_threadpool

R = TypeVar("R")


class LazyRunner(Generic[R]):
    """Holds a runner that is built on first use and kept afterwards."""

    def __init__(self, factory: Callable[[], R]) -> None:
        self._factory = factory
        self._runner: Optional[R] = None
        self._lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._runner is not None

    @property
    def current(self) -> Optional[R]:
        """The runner if it happens to be loaded — for callers that must not
        trigger a load (metadata endpoints, health checks)."""
        return self._runner

    async def get(self) -> R:
        """The runner, building it on first call.

        Concurrent first requests all wait on one build rather than racing to
        map the same weights several times.
        """
        if self._runner is not None:
            return self._runner
        async with self._lock:
            if self._runner is None:
                # Loading is blocking ctypes/mmap work — off the event loop, so
                # health checks and everything else stay responsive meanwhile.
                self._runner = await run_in_threadpool(self._factory)
            return self._runner

    def load_sync(self) -> R:
        """Eager build, for `LLOMO_PRELOAD` at startup (nothing is serving yet)."""
        if self._runner is None:
            self._runner = self._factory()
        return self._runner

    def shutdown(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            shutdown = getattr(runner, "shutdown", None)
            if callable(shutdown):
                shutdown()
