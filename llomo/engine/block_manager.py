"""Paged KV-cache block manager (PagedAttention-equivalent bookkeeping).

llama.cpp owns the actual KV tensors, addressed per ``seq_id`` and token
position. What it does *not* give us is an admission-control / capacity layer:
nothing stops you from overcommitting the context and corrupting state. That is
exactly the job vLLM's block manager does, and the reason it can pack many
sequences into one device without fragmentation.

This class provides that layer. The KV budget (``n_ctx`` tokens) is divided into
fixed-size *blocks*. A sequence is admitted only if enough free blocks exist to
hold its current tokens, and it grows block-by-block as it decodes. Because
allocation is block-granular and freed blocks return to a shared pool, memory
never fragments the way naive per-request contiguous reservations would.

The numbers here drive scheduling decisions; they are intentionally a
*model* of the underlying llama.cpp KV usage rather than the storage itself.

This class's shared-pool model matches llama.cpp exactly when the context is
built with `kv_unified` (llomo's default): n_ctx really is one pool, any
sequence may draw from it, and the admission control here is what keeps
concurrent sequences from overcommitting it. That is a change — without the
flag llama.cpp slices n_ctx evenly across n_seq_max lanes, and this class's
total-pool accounting was optimistic, saved only by `LLMEngine.add_request`
rejecting anything over `n_ctx // max_num_seqs` up front. That fallback is
still in place for bindings too old to have the flag.

One thing this deliberately does not model: when prefix caching hands a cached
prefix to a new sequence, the two share the underlying KV cells, but both
sequences' blocks are still counted separately here. That errs toward admitting
less than the hardware could hold, which is the safe direction.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List

from .sequence import Sequence


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.num_blocks = num_blocks
        # Free list of block ids. A deque so alloc/free are O(1) and we tend to
        # hand back recently-freed blocks (cache-friendly).
        self._free: Deque[int] = deque(range(num_blocks))
        # Blocks pinned by the prefix cache (kept alive for reuse). Counted as
        # used but not owned by any live sequence.
        self._pinned: Dict[int, int] = {}  # block_id -> refcount

    # --- capacity queries ---
    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - self.num_free_blocks

    @property
    def usage(self) -> float:
        if self.num_blocks == 0:
            return 0.0
        return self.num_used_blocks / self.num_blocks

    def blocks_for_tokens(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, num_tokens: int) -> bool:
        return self.blocks_for_tokens(num_tokens) <= self.num_free_blocks

    # --- sequence allocation ---
    def allocate(self, seq: Sequence, num_tokens: int) -> bool:
        """Reserve enough blocks for ``num_tokens`` of this sequence.

        Returns False without mutating state if there is not enough room, so the
        scheduler can simply leave the request WAITING.
        """
        needed = self.blocks_for_tokens(num_tokens) - len(seq.block_ids)
        if needed <= 0:
            return True
        if needed > self.num_free_blocks:
            return False
        for _ in range(needed):
            seq.block_ids.append(self._free.popleft())
        return True

    def append_slots(self, seq: Sequence) -> bool:
        """Ensure the sequence has a block for its newest token (decode step)."""
        return self.allocate(seq, seq.total_len)

    def free(self, seq: Sequence) -> None:
        for block_id in seq.block_ids:
            if block_id in self._pinned:
                continue  # still pinned by the prefix cache
            self._free.append(block_id)
        seq.block_ids = []

    # --- prefix-cache pinning ---
    def pin(self, block_ids: List[int]) -> None:
        for b in block_ids:
            self._pinned[b] = self._pinned.get(b, 0) + 1

    def unpin(self, block_ids: List[int]) -> None:
        for b in block_ids:
            n = self._pinned.get(b, 0)
            if n <= 1:
                self._pinned.pop(b, None)
                self._free.append(b)
            else:
                self._pinned[b] = n - 1

    def stats(self) -> dict:
        return {
            "total_blocks": self.num_blocks,
            "used_blocks": self.num_used_blocks,
            "free_blocks": self.num_free_blocks,
            "pinned_blocks": len(self._pinned),
            "block_size": self.block_size,
            "usage": round(self.usage, 4),
        }
