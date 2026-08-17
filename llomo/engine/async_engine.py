"""Async wrapper around :class:`LLMEngine`.

llama.cpp's context is single-threaded and the engine loop is CPU-bound, so the
engine runs on its own dedicated thread. Requests arrive from the asyncio event
loop (the web server) and results flow back to per-request asyncio queues. The
two worlds are bridged carefully:

  * inbound: requests are pushed onto a thread-safe ``queue.Queue`` and drained
    by the engine thread (so the scheduler is only ever touched by one thread);
  * outbound: ``loop.call_soon_threadsafe`` hands each :class:`RequestOutput`
    back to the right asyncio queue.
"""
from __future__ import annotations

import asyncio
import queue
import threading
from dataclasses import dataclass
from typing import AsyncIterator, Dict, Optional

from ..config import EngineConfig
from ..sampling_params import SamplingParams
from .llm_engine import LLMEngine, RequestOutput


@dataclass
class _NewRequest:
    request_id: str
    prompt_text: str
    sampling_params: SamplingParams


class AsyncLLMEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.engine = LLMEngine(config)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._inbox: "queue.Queue[_NewRequest]" = queue.Queue()
        self._streams: Dict[str, asyncio.Queue] = {}
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, name="llomo-engine", daemon=True)

        # --- counters for /metrics (Feature 7) ---
        self._m_requests = 0
        self._m_finished = 0
        self._m_aborted = 0
        self._m_errors = 0
        self._m_prompt_tokens = 0
        self._m_output_tokens = 0
        self._m_cached_tokens = 0

    # --- lifecycle ---
    def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._wakeup.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        self.engine.shutdown()

    @property
    def model_name(self) -> str:
        return self.config.name

    def stats(self) -> dict:
        return self.engine.stats()

    def metrics(self) -> dict:
        """Cumulative + live counters for Prometheus scraping."""
        return {
            "requests_total": self._m_requests,
            "requests_finished_total": self._m_finished,
            "requests_aborted_total": self._m_aborted,
            "requests_errors_total": self._m_errors,
            "prompt_tokens_total": self._m_prompt_tokens,
            "output_tokens_total": self._m_output_tokens,
            "cached_tokens_total": self._m_cached_tokens,
            "scheduler": self.engine.stats(),
        }

    # --- public API ---
    async def generate(
        self, request_id: str, prompt_text: str, sampling_params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        out_q: asyncio.Queue = asyncio.Queue()
        self._streams[request_id] = out_q
        self._m_requests += 1
        self._inbox.put(_NewRequest(request_id, prompt_text, sampling_params))
        self._wakeup.set()
        try:
            while True:
                item: RequestOutput = await out_q.get()
                yield item
                if item.finished:
                    break
        finally:
            self._streams.pop(request_id, None)

    def abort(self, request_id: str) -> None:
        self.engine.abort(request_id)
        self._wakeup.set()

    # --- engine thread ---
    def _run_loop(self) -> None:
        idle_sleep = 0.005
        while not self._stop.is_set():
            self._drain_inbox()
            if not self.engine.scheduler.has_work():
                # Sleep until a new request wakes us (or a short timeout).
                self._wakeup.wait(timeout=0.1)
                self._wakeup.clear()
                continue
            try:
                outputs = self.engine.step()
            except Exception as exc:  # surface engine errors to all live streams
                self._broadcast_error(str(exc))
                continue
            for out in outputs:
                self._dispatch(out)
            if not outputs:
                # Busy but produced nothing (e.g. pure prefill chunk); yield CPU.
                self._stop.wait(timeout=idle_sleep)

    def _drain_inbox(self) -> None:
        while True:
            try:
                req = self._inbox.get_nowait()
            except queue.Empty:
                return
            err = self.engine.add_request(req.request_id, req.prompt_text, req.sampling_params)
            if err is not None:
                self._dispatch(err)

    def _dispatch(self, out: RequestOutput) -> None:
        if out.finished:
            self._m_finished += 1
            self._m_prompt_tokens += out.prompt_tokens
            self._m_output_tokens += out.output_tokens
            self._m_cached_tokens += out.cached_tokens
            if out.error:
                self._m_errors += 1
            elif out.finish_reason == "abort":
                self._m_aborted += 1
        q = self._streams.get(out.request_id)
        if q is not None and self._loop is not None:
            self._loop.call_soon_threadsafe(q.put_nowait, out)

    def _broadcast_error(self, message: str) -> None:
        for rid in list(self._streams):
            self._dispatch(
                RequestOutput(request_id=rid, finished=True, finish_reason="error", error=message)
            )
