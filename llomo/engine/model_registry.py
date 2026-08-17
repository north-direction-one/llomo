"""Lazy, on-demand multi-model serving for generation mode.

One process, one port, many `.gguf` files. `ModelRegistry` scans `models_dir`
for a catalog of servable names, then boots a dedicated `AsyncLLMEngine` per
name the first time it's requested (`get`), keeping it resident afterwards.

`LLOMO_LORA_MODELS` adds extra catalog entries that reuse an existing entry's
`.gguf` path with their own LoRA adapter (see `config._parse_lora_models`) —
the underlying weights are mmap'd, so the OS page cache shares them between
the plain and adapted engines rather than holding two copies in RAM. Only the
(much smaller) per-engine KV cache and adapter buffers are duplicated, and
only once a request actually names the adapted variant.

Each model gets its own engine thread, scheduler and KV cache — running
several at once means several llama.cpp contexts competing for the same CPU
threads. That's an acceptable tradeoff for "several models available, used
one at a time"; it is not free concurrency across models.
"""
from __future__ import annotations

import asyncio
import dataclasses
import os
import re
import time
from typing import Dict, List, Optional

from fastapi.concurrency import run_in_threadpool

from ..config import EngineConfig
from .async_engine import AsyncLLMEngine


def normalize_name(name: str) -> str:
    """Fold naming variants (`gemma2:2b`, `gemma2-2b`, `GEMMA2-2B`) together."""
    return name.strip().lower().replace(":", "-")


class UnknownModelError(KeyError):
    pass


class ModelRegistry:
    def __init__(self, config: EngineConfig) -> None:
        self._base_config = config
        self._catalog: Dict[str, str] = self._scan(config.models_dir, config.models_exclude)
        # Per-catalog-entry LoRA overrides (`LLOMO_LORA_MODELS`): each adds a
        # new name that reuses an existing entry's `.gguf` path (shared weight
        # pages via mmap — no second copy of the base model in RAM) with its
        # own adapter, instead of the single global `config.lora`. Lazily
        # booted like any other catalog entry, so the base stays the only
        # thing resident until a request actually names the adapted variant.
        self._lora_overrides: Dict[str, tuple[str, float]] = {}
        for name, entry in config.lora_models.items():
            base_key = normalize_name(entry.base)
            if base_key not in self._catalog:
                raise UnknownModelError(
                    f"lora-model '{name}' references unknown base model '{entry.base}' "
                    f"(available: {', '.join(sorted(self._catalog)) or 'none'})"
                )
            key = normalize_name(name)
            self._catalog[key] = self._catalog[base_key]
            self._lora_overrides[key] = (entry.lora, entry.scale)
        self._engines: Dict[str, AsyncLLMEngine] = {}
        # Last time each model was asked for — drives LRU eviction under
        # `max_loaded_models`. Kept here rather than on the engine so it
        # updates even when the engine is already resident.
        self._touched: Dict[str, float] = {}
        self._lock = asyncio.Lock()
        self._default: Optional[str] = None
        if config.default_model:
            key = normalize_name(config.default_model)
            if key not in self._catalog:
                raise UnknownModelError(
                    f"default model '{config.default_model}' not found in "
                    f"{config.models_dir} (available: {', '.join(sorted(self._catalog)) or 'none'})"
                )
            self._default = key
        elif len(self._catalog) == 1:
            self._default = next(iter(self._catalog))

    @staticmethod
    def _scan(models_dir: str, exclude_pattern: str) -> Dict[str, str]:
        catalog: Dict[str, str] = {}
        if not os.path.isdir(models_dir):
            return catalog
        exclude = re.compile(exclude_pattern, re.IGNORECASE) if exclude_pattern else None
        for fname in sorted(os.listdir(models_dir)):
            if not fname.lower().endswith(".gguf"):
                continue
            if exclude is not None and exclude.search(fname):
                continue
            stem = fname[: -len(".gguf")]
            catalog[normalize_name(stem)] = os.path.join(models_dir, fname)
        return catalog

    @property
    def default_name(self) -> Optional[str]:
        return self._default

    def names(self) -> List[str]:
        """Every model that can be served (loaded or not)."""
        return sorted(self._catalog)

    def loaded_names(self) -> List[str]:
        """Models currently resident in memory."""
        return sorted(self._engines)

    def is_loaded(self, name: str) -> bool:
        return normalize_name(name) in self._engines

    def get_loaded(self, name: str) -> Optional[AsyncLLMEngine]:
        return self._engines.get(normalize_name(name))

    async def get(self, name: str) -> AsyncLLMEngine:
        """Return the engine for `name`, booting it on first use."""
        key = normalize_name(name)
        if key not in self._catalog:
            raise UnknownModelError(name)
        self._touched[key] = time.monotonic()
        engine = self._engines.get(key)
        if engine is not None:
            return engine
        async with self._lock:
            # Re-check: another request may have finished loading while we waited.
            engine = self._engines.get(key)
            if engine is None:
                # Make room *before* mapping another few GB, not after.
                await self._evict_for(key)
                engine = await self._load(key)
                self._engines[key] = engine
            return engine

    async def _evict_for(self, incoming: str) -> None:
        """Drop least-recently-used idle engines to honour `max_loaded_models`.

        Called with the registry lock held, just before a new engine is built,
        so the cap describes what is resident at any moment rather than what
        was resident before the newest load.

        Busy engines are skipped, never interrupted: a model mid-generation is
        someone's request in flight, and freeing memory is not worth dropping
        it. That means the cap can be briefly exceeded while another model is
        answering — the next load tries again, and the memory comes back as
        soon as that engine goes quiet.
        """
        limit = self._base_config.max_loaded_models
        if limit <= 0:
            return
        while len(self._engines) + 1 > limit:
            victim = self._lru_idle(exclude=incoming)
            if victim is None:
                # Everything resident is working. Let the load through rather
                # than fail a request over memory we can't reclaim right now.
                return
            engine = self._engines.pop(victim)
            self._touched.pop(victim, None)
            await run_in_threadpool(engine.shutdown)

    def _lru_idle(self, exclude: str) -> Optional[str]:
        idle = [
            key
            for key, engine in self._engines.items()
            if key != exclude and not _is_busy(engine)
        ]
        if not idle:
            return None
        return min(idle, key=lambda k: self._touched.get(k, 0.0))

    def _config_for(self, key: str) -> EngineConfig:
        path = self._catalog[key]
        override = self._lora_overrides.get(key)
        extra = {"lora": override[0], "lora_scale": override[1]} if override else {}
        return dataclasses.replace(
            self._base_config, model=path, served_model_name=key, embedding=False, **extra
        )

    async def _load(self, key: str) -> AsyncLLMEngine:
        cfg = self._config_for(key)
        # Model load (mmap + llama.cpp context init) is blocking CPU/IO work —
        # keep it off the event loop so other already-loaded models keep serving.
        engine = await run_in_threadpool(AsyncLLMEngine, cfg)
        engine.start()  # cheap; must run on this (the event) loop's thread
        return engine

    def load_sync(self, name: str) -> AsyncLLMEngine:
        """Eager, blocking load used at startup for `default_model`.

        Builds and registers the engine but does not `.start()` it — the
        caller must do that itself once its event loop is running.
        """
        key = normalize_name(name)
        if key not in self._catalog:
            raise UnknownModelError(name)
        cfg = self._config_for(key)
        engine = AsyncLLMEngine(cfg)
        self._engines[key] = engine
        self._touched[key] = time.monotonic()
        return engine

    async def unload(self, name: str) -> bool:
        """Free a resident model's memory, returning False if it wasn't loaded.

        The catalog entry stays — the model is still servable, and the next
        request naming it boots it again through `get`, exactly as if it had
        never been loaded. This is the counterpart the registry was missing:
        without it a model, once requested, stayed resident for the life of the
        process (including `default_model`, loaded eagerly at startup).

        Tearing down releases the llama.cpp context and weights via
        `ModelRunner.shutdown` (`model_free`/`ctx_free`), and joins the engine
        thread — blocking work, so it runs off the event loop. Callers are
        expected to check `stats()` first if they care about in-flight
        requests: this does not wait for them, and anything still streaming
        from the engine ends when its thread stops.
        """
        key = normalize_name(name)
        async with self._lock:
            engine = self._engines.pop(key, None)
            self._touched.pop(key, None)
        if engine is None:
            return False
        await run_in_threadpool(engine.shutdown)
        return True

    def shutdown(self) -> None:
        for engine in self._engines.values():
            engine.shutdown()


def _is_busy(engine: AsyncLLMEngine) -> bool:
    """Whether an engine has work in flight — the same check `/models/unload`
    makes before reclaiming memory. Treats an unreadable stats dict as busy:
    when in doubt, don't pull the model out from under a request."""
    try:
        stats = engine.stats()
    except Exception:
        return True
    return bool(stats.get("running") or stats.get("waiting"))
