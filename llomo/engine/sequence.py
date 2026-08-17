"""Per-request sequence state.

A ``Sequence`` is the unit the scheduler reasons about. It owns the request's
token history, its assigned llama.cpp sequence id (the KV-cache "lane"), and the
paged blocks backing it. The lifecycle mirrors vLLM:

    WAITING -> RUNNING -> FINISHED

with prefill happening (possibly in chunks) during the first RUNNING steps and
one token appended per decode step thereafter.
"""
from __future__ import annotations

import enum
import itertools
import time
from typing import List, Optional

from ..sampling_params import SamplingParams

_counter = itertools.count()


class SequenceStatus(enum.Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED_STOPPED = "finished_stopped"  # hit a stop string / eos
    FINISHED_LENGTH = "finished_length"  # hit max_tokens
    FINISHED_ABORTED = "finished_aborted"  # client disconnected / cancelled

    @property
    def is_finished(self) -> bool:
        return self in (
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH,
            SequenceStatus.FINISHED_ABORTED,
        )


class Sequence:
    def __init__(
        self,
        request_id: str,
        prompt_token_ids: List[int],
        sampling_params: SamplingParams,
    ) -> None:
        self.seq_uid = next(_counter)
        self.request_id = request_id
        self.sampling_params = sampling_params

        self.prompt_token_ids: List[int] = list(prompt_token_ids)
        self.output_token_ids: List[int] = []

        self.status = SequenceStatus.WAITING
        self.arrival_time = time.monotonic()

        # llama.cpp sequence id ("KV lane"); assigned by the scheduler at admission.
        self.seq_id: Optional[int] = None
        # Paged blocks backing this sequence.
        self.block_ids: List[int] = []

        # How many prompt tokens already have their KV computed. With prefix
        # caching this can start > 0 (KV copied from a cached prefix). With
        # chunked prefill it climbs in steps until it reaches the prompt length.
        self.num_computed_tokens = 0
        # Prefix-cache bookkeeping: how many prompt tokens were reused.
        self.num_cached_tokens = 0

        self.finish_reason: Optional[str] = None

    # --- token views ---
    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def output_len(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.output_len

    def all_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids

    def get_token_id(self, pos: int) -> int:
        if pos < self.prompt_len:
            return self.prompt_token_ids[pos]
        return self.output_token_ids[pos - self.prompt_len]

    # --- prefill progress ---
    @property
    def is_prefill_done(self) -> bool:
        return self.num_computed_tokens >= self.prompt_len

    def num_prompt_tokens_remaining(self) -> int:
        return max(0, self.prompt_len - self.num_computed_tokens)

    # --- decode ---
    def num_uncomputed_tokens(self) -> int:
        """Tokens that exist but whose KV has not been computed yet.

        During prefill this is the un-ingested prompt tail. During decode it is
        exactly 1: the token we just sampled, awaiting its forward pass.
        """
        return self.total_len - self.num_computed_tokens

    def advance_computed(self, n: int) -> None:
        """Mark ``n`` more tokens as having their KV in the cache."""
        self.num_computed_tokens += n

    def append_output_token(self, token_id: int) -> None:
        # KV for this token is not computed until it is fed through decode, so we
        # deliberately do NOT touch num_computed_tokens here.
        self.output_token_ids.append(token_id)

    def finish(self, status: SequenceStatus, reason: str) -> None:
        self.status = status
        self.finish_reason = reason

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Sequence(req={self.request_id}, seq_id={self.seq_id}, "
            f"status={self.status.value}, prompt={self.prompt_len}, "
            f"out={self.output_len}, computed={self.num_computed_tokens})"
        )
