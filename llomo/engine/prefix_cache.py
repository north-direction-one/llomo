"""Prefix caching: reuse the KV of shared prompt prefixes.

Many requests share a prefix — a long system prompt, a few-shot preamble, an
ongoing chat history. Recomputing that prefix's attention for every request is
pure waste. This cache stores the KV of previously-seen prefixes and copies it
into a new sequence's lane, so prefill only runs over the *novel* suffix.

Mechanics, all block-aligned so the bookkeeping matches the paged cache:

  * **Insertion (lane donation).** When a sequence finishes, instead of dropping
    its prompt KV we hand its lane to the cache: trim the decode tail, pin the
    prompt blocks, and remember the prompt token ids. No copy needed.
  * **Lookup (longest match).** A new request scans for the cached entry sharing
    the longest block-aligned prefix with its prompt.
  * **Reuse.** The scheduler copies KV from the cached lane into the new lane
    (``ModelRunner.kv_copy``) and marks those tokens already-computed.
  * **Eviction (LRU).** When full, the least-recently-used entry's lane and
    blocks are returned to the engine.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional, Tuple

from .block_manager import BlockManager
from .sequence import Sequence


class _Entry:
    __slots__ = ("token_ids", "seq_id", "block_ids", "length", "last_used", "hits")

    def __init__(self, token_ids: List[int], seq_id: int, block_ids: List[int], length: int):
        self.token_ids = token_ids
        self.seq_id = seq_id
        self.block_ids = block_ids
        self.length = length
        self.last_used = time.monotonic()
        self.hits = 0


def _common_prefix_len(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PrefixCache:
    def __init__(
        self,
        block_manager: BlockManager,
        release_lane: Callable[[int], None],
        block_size: int,
        max_entries: int = 32,
    ) -> None:
        self._bm = block_manager
        self._release_lane = release_lane
        self.block_size = block_size
        self.max_entries = max_entries
        self._entries: List[_Entry] = []
        self.total_hits = 0
        self.total_saved_tokens = 0

    # --- lookup ---
    def match(self, prompt_token_ids: List[int]) -> Optional[Tuple[int, int]]:
        """Return ``(src_seq_id, matched_len)`` for the longest cached prefix.

        ``matched_len`` is block-aligned and strictly less than the prompt length
        (we always leave at least one token to actually prefill, otherwise the
        sequence would have no token to sample logits from).
        """
        best: Optional[_Entry] = None
        best_len = 0
        for e in self._entries:
            cpl = _common_prefix_len(e.token_ids, prompt_token_ids)
            cpl = (cpl // self.block_size) * self.block_size
            cpl = min(cpl, e.length, len(prompt_token_ids) - 1)
            if cpl > best_len:
                best_len = cpl
                best = e
        if best is None or best_len <= 0:
            return None
        best.last_used = time.monotonic()
        best.hits += 1
        self.total_hits += 1
        self.total_saved_tokens += best_len
        return best.seq_id, best_len

    # --- insertion ---
    def maybe_insert(self, seq: Sequence) -> bool:
        """Donate a finished sequence's lane to the cache.

        Returns True if the lane/blocks are now owned by the cache (the caller
        must NOT free them); False if the caller should free normally.
        """
        if seq.seq_id is None:
            return False
        n = (seq.prompt_len // self.block_size) * self.block_size
        if n < self.block_size:
            return False  # too short to be worth caching
        prefix = seq.prompt_token_ids[:n]
        # Already have an entry covering this exact prefix? Skip.
        for e in self._entries:
            if e.length >= n and e.token_ids[:n] == prefix:
                return False

        if len(self._entries) >= self.max_entries:
            self._evict_one()

        n_blocks = self._bm.blocks_for_tokens(n)
        keep_blocks = seq.block_ids[:n_blocks]
        extra_blocks = seq.block_ids[n_blocks:]

        # Free the decode tail's KV and its blocks; pin the prefix blocks.
        # (KV trim is done by the engine via ModelRunner before calling us.)
        seq_extra = Sequence.__new__(Sequence)
        seq_extra.block_ids = extra_blocks
        self._bm.free(seq_extra)
        self._bm.pin(keep_blocks)

        self._entries.append(_Entry(prefix, seq.seq_id, keep_blocks, n))
        # Mark the lane as donated so the caller leaves it with the cache.
        seq.block_ids = []
        seq.seq_id = None
        return True

    def release_lru(self) -> bool:
        """Hand the least-recently-used entry's lane back to the scheduler.

        Cached prefixes hold real KV lanes, and until this existed nothing gave
        one back except an insert overflowing ``max_entries``. With the cache
        sized at ``max_num_seqs - 1``, steady state was one usable lane and
        concurrency collapsed to serial. Returns False when the cache is empty
        and has nothing to give.
        """
        if not self._entries:
            return False
        self._evict_one()
        return True

    def _evict_one(self) -> None:
        if not self._entries:
            return
        victim = min(self._entries, key=lambda e: e.last_used)
        self._entries.remove(victim)
        self._bm.unpin(victim.block_ids)
        self._release_lane(victim.seq_id)

    def stats(self) -> dict:
        return {
            "entries": len(self._entries),
            "max_entries": self.max_entries,
            "total_hits": self.total_hits,
            "tokens_saved": self.total_saved_tokens,
        }
