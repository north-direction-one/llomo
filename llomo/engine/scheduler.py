"""The continuous-batching scheduler.

Each engine step the scheduler answers one question: *which tokens, from which
sequences, should this CPU pass compute?* It does so under three budgets, the
same ones vLLM juggles:

  * **lanes** — at most ``max_num_seqs`` sequences can be in flight (the
    context's ``n_seq_max``);
  * **tokens** — at most ``max_num_batched_tokens`` tokens per ``llama_decode``
    (the latency/throughput knob);
  * **blocks** — the paged KV budget enforced by the :class:`BlockManager`.

Policy: running sequences are served first (one decode token each) so latency
stays low, then spare token budget admits waiting requests and advances their
prefill — chunked, so a 4k-token prompt never stalls everyone else. Prefix
caching is consulted at admission to skip already-computed prefixes.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

from ..config import EngineConfig
from .block_manager import BlockManager
from .prefix_cache import PrefixCache
from .sequence import Sequence, SequenceStatus


@dataclass
class ScheduledSpan:
    """A contiguous run of tokens from one sequence to feed this step."""

    seq: Sequence
    start: int  # first position (inclusive)
    end: int  # one past last position
    want_logits: bool  # sample after decoding this span?

    @property
    def is_prefill(self) -> bool:
        return self.start < self.seq.prompt_len


class Scheduler:
    def __init__(self, config: EngineConfig, runner) -> None:
        self.config = config
        self.runner = runner
        self.block_manager = BlockManager(config.num_gpu_blocks, config.block_size)

        # Lane pool: each id is a llama.cpp sequence slot in the shared context.
        self._free_lanes: Deque[int] = deque(range(config.max_num_seqs))

        self.prefix_cache: Optional[PrefixCache] = None
        if config.enable_prefix_caching:
            self.prefix_cache = PrefixCache(
                self.block_manager,
                release_lane=self._release_lane,
                block_size=config.block_size,
                max_entries=max(1, config.max_num_seqs - 1),
            )

        self.waiting: Deque[Sequence] = deque()
        self.running: List[Sequence] = []
        self._aborted: set[str] = set()

    # ------------------------------------------------------------------ #
    # Queue management
    # ------------------------------------------------------------------ #
    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def abort(self, request_id: str) -> None:
        self._aborted.add(request_id)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    def _release_lane(self, lane: int) -> None:
        """Return a lane to the pool, wiping whatever KV it still holds.

        The wipe belongs here rather than at the call sites, and it is not
        optional. llama.cpp requires a sequence's positions to stay
        consecutive, so a lane handed out with a previous occupant's KV still
        in it fails the *next* prefill outright -- "the tokens of sequence N in
        the input batch have inconsistent sequence positions ... the last
        position stored in the memory module is X, the tokens have a starting
        position of Y=0" -- and every subsequent request on that lane fails the
        same way, because nothing ever clears it. The instance looks dead while
        answering /health perfectly.

        `finish_seq` always remembered to do this; `PrefixCache._evict_one`
        never did, which is invisible until eviction actually runs.
        """
        self.runner.kv_remove(lane, -1, -1)
        self._free_lanes.append(lane)

    # ------------------------------------------------------------------ #
    # Admission
    # ------------------------------------------------------------------ #
    def _acquire_lane(self) -> Optional[int]:
        """A free KV lane, reclaiming one from the prefix cache if need be.

        Cached prefixes hold lanes (``PrefixCache.maybe_insert`` takes a
        finished sequence's rather than copying its KV), so on a busy server the
        cache and live traffic compete for the same pool. A cached prefix is an
        optimization; an admitted request is work — so the request wins.
        """
        if self._free_lanes:
            return self._free_lanes.popleft()
        if self.prefix_cache is not None and self.prefix_cache.release_lru():
            return self._free_lanes.popleft()
        return None

    def _try_admit(self, seq: Sequence) -> bool:
        """Move a WAITING sequence into RUNNING, reserving its resources.

        Returns False (leaving the sequence untouched in WAITING) when there is
        no lane or not enough KV blocks for its prompt.
        """
        lane = self._acquire_lane()
        if lane is None:
            return False

        # Reserve blocks for the whole prompt up front (prefill writes all of it,
        # including any positions we copy from the prefix cache).
        if not self.block_manager.can_allocate(seq.prompt_len):
            self._release_lane(lane)
            return False

        # Matched only once the lane is ours: acquiring one can evict a cache
        # entry, and matching first risks pointing at the entry that eviction
        # then drops.
        matched_src: Optional[int] = None
        matched_len = 0
        if self.prefix_cache is not None:
            hit = self.prefix_cache.match(seq.prompt_token_ids)
            if hit is not None:
                matched_src, matched_len = hit

        seq.seq_id = lane
        self.block_manager.allocate(seq, seq.prompt_len)

        if matched_src is not None and matched_len > 0:
            # Copy the shared prefix's KV into this lane; skip recomputing it.
            self.runner.kv_copy(matched_src, lane, 0, matched_len)
            seq.num_computed_tokens = matched_len
            seq.num_cached_tokens = matched_len

        self.runner.create_sampler(seq.seq_uid, seq.sampling_params)
        seq.status = SequenceStatus.RUNNING
        self.running.append(seq)
        return True

    # ------------------------------------------------------------------ #
    # The per-step plan
    # ------------------------------------------------------------------ #
    def schedule(self) -> List[ScheduledSpan]:
        # Drop aborted sequences first.
        if self._aborted:
            self._reap_aborted()

        token_budget = self.config.max_num_batched_tokens
        spans: List[ScheduledSpan] = []

        # 1) Serve in-flight sequences (decode + continuing prefill chunks).
        for seq in self.running:
            if token_budget <= 0:
                break
            remaining = seq.num_uncomputed_tokens()
            if remaining <= 0:
                continue
            take = min(remaining, token_budget)
            if not self.config.enable_chunked_prefill and seq.num_computed_tokens < seq.prompt_len:
                # Whole-prompt prefill only fits if the budget can hold it.
                if remaining > token_budget:
                    continue
                take = remaining
            start = seq.num_computed_tokens
            end = start + take
            # Ensure KV blocks exist for the tokens we're about to compute.
            if not self.block_manager.allocate(seq, end):
                continue  # out of blocks this step; try again later
            spans.append(ScheduledSpan(seq, start, end, want_logits=(end == seq.total_len)))
            token_budget -= take

        # 2) Admit waiting requests with the leftover token budget.
        while self.waiting and token_budget > 0 and len(self.running) < self.config.max_num_seqs:
            seq = self.waiting[0]
            if seq.request_id in self._aborted:
                self.waiting.popleft()
                continue
            if not self._try_admit(seq):
                break  # head-of-line blocked on resources; preserve FIFO order
            self.waiting.popleft()
            remaining = seq.num_uncomputed_tokens()
            take = min(remaining, token_budget)
            start = seq.num_computed_tokens
            end = start + take
            if not self.block_manager.allocate(seq, end):
                # Shouldn't happen (we reserved prompt blocks), but be safe.
                continue
            spans.append(ScheduledSpan(seq, start, end, want_logits=(end == seq.total_len)))
            token_budget -= take

        return spans

    def _reap_aborted(self) -> None:
        still_running = []
        for seq in self.running:
            if seq.request_id in self._aborted:
                seq.finish(SequenceStatus.FINISHED_ABORTED, "abort")
                self.finish_seq(seq)
            else:
                still_running.append(seq)
        self.running = still_running
        self.waiting = deque(s for s in self.waiting if s.request_id not in self._aborted)
        self._aborted.clear()

    # ------------------------------------------------------------------ #
    # Finishing
    # ------------------------------------------------------------------ #
    def remove_finished(self) -> None:
        """Pull finished sequences out of the running set and free them."""
        still_running = []
        for seq in self.running:
            if seq.status.is_finished:
                self.finish_seq(seq)
            else:
                still_running.append(seq)
        self.running = still_running

    def finish_seq(self, seq: Sequence) -> None:
        self.runner.free_sampler(seq.seq_uid)

        cached = False
        if (
            self.prefix_cache is not None
            and seq.status != SequenceStatus.FINISHED_ABORTED
            and seq.seq_id is not None
        ):
            cached = self._try_cache(seq)

        if not cached and seq.seq_id is not None:
            # `_release_lane` wipes the KV — that is its contract now.
            self._release_lane(seq.seq_id)
            self.block_manager.free(seq)
            seq.seq_id = None

    def _try_cache(self, seq: Sequence) -> bool:
        n = (seq.prompt_len // self.config.block_size) * self.config.block_size
        if n < self.config.block_size:
            return False
        # Trim the decode tail's KV so the lane holds exactly the prompt prefix,
        # then donate the lane to the prefix cache.
        self.runner.kv_remove(seq.seq_id, n, -1)
        return self.prefix_cache.maybe_insert(seq)

    # ------------------------------------------------------------------ #
    def stats(self) -> dict:
        s = {
            "waiting": self.num_waiting,
            "running": self.num_running,
            "free_lanes": len(self._free_lanes),
            "kv": self.block_manager.stats(),
        }
        if self.prefix_cache is not None:
            s["prefix_cache"] = self.prefix_cache.stats()
        return s
