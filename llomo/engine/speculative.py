"""Speculative decoding: a small draft model proposes, the big one verifies.

On a weak CPU, decode is slow and strictly serial — one token per forward pass —
so single-user latency is dominated by the number of target-model passes. A small
draft model can propose ``k`` tokens cheaply; the target model then verifies all
``k`` in a *single* fused pass. Every draft token the target accepts is a token
we got without a separate target pass, so latency drops by the acceptance rate.

This implementation is **lossless under greedy decoding**: a drafted token is
accepted only when it equals the target model's own argmax at that position, so
the emitted sequence is identical to plain greedy decoding — just faster. The
engine therefore only routes greedy, single-sequence decode here (see
``LLMEngine._should_speculate``); sampled or batched decode uses the normal path,
where continuous batching already provides the throughput.

The per-step dance for a sequence whose target KV currently covers ``[0, p)`` and
whose last (not-yet-ingested) token is ``x`` at position ``p``:

  1. **Sync** the draft KV to also cover ``[0, p)`` (feeding any tokens it lags).
  2. **Draft** ``k`` tokens greedily: feed ``x``, sample ``d1``; feed ``d1``,
     sample ``d2``; … (the draft is autoregressive, so this is k small passes).
  3. **Verify** in one target pass over ``[x, d1, …, dk]`` at positions
     ``[p, …, p+k]``, asking for logits at every position. ``t[i]`` = target
     argmax after token ``i``.
  4. **Accept** the longest prefix where ``d[i] == t[i]``; append those plus one
     *bonus* token ``t[a]`` (the target's own next token — free, since we already
     computed its logits). Trim the rejected KV tail from both models.
"""
from __future__ import annotations

from typing import Dict, List

from .sequence import Sequence


class SpeculativeDecoder:
    """Drives draft/verify for one sequence at a time.

    Both ``target`` and ``draft`` are :class:`~llomo.engine.model_runner.ModelRunner`
    -shaped objects (the fakes in the tests implement the same surface): they
    expose ``decode``, ``verify_argmax``, ``kv_remove`` and ``is_eog``.
    """

    DRAFT_LANE = 0  # the draft context serves one sequence; it only needs lane 0

    def __init__(self, k: int, target, draft, sync_chunk: int = 512) -> None:
        self.k = max(1, k)
        self.target = target
        self.draft = draft
        self.sync_chunk = max(1, sync_chunk)
        # How many leading tokens the draft model has KV for, per sequence.
        self._draft_computed: Dict[int, int] = {}

    # ------------------------------------------------------------------ #
    def step_sequence(self, seq: Sequence) -> List[int]:
        """Advance ``seq`` by one speculative step.

        Returns the list of newly produced output tokens (the accepted drafts
        plus the bonus token), in order. Updates ``seq.num_computed_tokens`` and
        both models' KV caches; does **not** append to the sequence (the engine
        does that, so it can apply stop/eos/length checks per token).
        """
        p = seq.num_computed_tokens
        x = seq.get_token_id(p)  # last token, KV not yet computed anywhere

        self._sync_draft(seq, p)
        drafts = self._draft_tokens(seq, x, p)

        # --- verify: one fused target pass over [x, d1, ..., dk] ---
        tokens = [x] + drafts
        items = [(seq.seq_id, tok, p + i, True) for i, tok in enumerate(tokens)]
        self.target.decode(items)
        # t[i] is the target's greedy token *after* consuming tokens[i].
        t = [self.target.verify_argmax(i) for i in range(len(tokens))]

        # --- accept the longest matching prefix ---
        a = 0
        for i, d in enumerate(drafts):
            if d == t[i]:
                a += 1
            else:
                break
        bonus = t[a]  # always valid: a <= len(drafts) == len(t) - 1
        accepted = drafts[:a] + [bonus]

        # --- trim KV tails to the accepted prefix ---
        keep = p + 1 + a  # positions [0, keep) are now committed in the target
        self.target.kv_remove(seq.seq_id, keep, -1)
        seq.num_computed_tokens = keep

        draft_have = self._draft_computed.get(seq.seq_uid, p)
        draft_keep = min(keep, draft_have)
        self.draft.kv_remove(self.DRAFT_LANE, draft_keep, -1)
        self._draft_computed[seq.seq_uid] = draft_keep

        return accepted

    # ------------------------------------------------------------------ #
    def drop(self, seq: Sequence) -> None:
        """Release the draft KV for a finished/aborted sequence."""
        if self._draft_computed.pop(seq.seq_uid, None) is not None:
            self.draft.kv_remove(self.DRAFT_LANE, -1, -1)

    # ------------------------------------------------------------------ #
    def _sync_draft(self, seq: Sequence, p: int) -> None:
        """Make the draft KV cover exactly ``[0, p)`` before we draft from ``x``."""
        have = self._draft_computed.get(seq.seq_uid)
        if have is None:
            # First step for this sequence: the draft lane is shared, so wipe any
            # KV left by a previous (possibly aborted) sequence before refilling.
            self.draft.kv_remove(self.DRAFT_LANE, -1, -1)
            have = 0
        if have > p:  # draft ran ahead (rejected tail not yet trimmed) — roll back
            self.draft.kv_remove(self.DRAFT_LANE, p, -1)
            have = p
        # Feed the gap, chunked to respect the draft context's batch capacity.
        start = have
        while start < p:
            end = min(start + self.sync_chunk, p)
            items = [
                (self.DRAFT_LANE, seq.get_token_id(pos), pos, False)
                for pos in range(start, end)
            ]
            self.draft.decode(items)
            start = end
        self._draft_computed[seq.seq_uid] = p

    def _draft_tokens(self, seq: Sequence, x: int, p: int) -> List[int]:
        """Greedily roll the draft model forward ``k`` tokens from ``x``."""
        drafts: List[int] = []
        cur_tok, cur_pos = x, p
        for _ in range(self.k):
            self.draft.decode([(self.DRAFT_LANE, cur_tok, cur_pos, True)])
            self._draft_computed[seq.seq_uid] = cur_pos + 1
            nxt = self.draft.verify_argmax(0)
            drafts.append(nxt)
            if self.draft.is_eog(nxt):
                break  # no point drafting past the draft's own end-of-text
            cur_tok, cur_pos = nxt, cur_pos + 1
        return drafts
