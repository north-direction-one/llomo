"""The engine core: one ``step()`` drives the whole fleet of requests forward.

A step = ask the scheduler for a plan, pack every sequence's tokens into one
fused batch, run a single ``llama_decode``, sample a token for each sequence that
finished its prefill, and emit incremental output. This is the loop that turns
llama.cpp (built for one stream at a time) into a continuous-batching server.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import List, Optional

from ..config import EngineConfig
from ..sampling_params import SamplingParams
from .model_runner import ModelRunner
from .scheduler import ScheduledSpan, Scheduler
from .sequence import Sequence, SequenceStatus
from .speculative import SpeculativeDecoder


@dataclass
class RequestOutput:
    """An incremental update for one request, emitted as generation proceeds."""

    request_id: str
    delta_text: str = ""
    delta_token_ids: List[int] = field(default_factory=list)
    finished: bool = False
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    error: Optional[str] = None


class LLMEngine:
    def __init__(self, config: EngineConfig, runner=None, draft_runner=None) -> None:
        self.config = config
        # ``runner`` is injectable so tests can drive the scheduler/step loop with
        # a fake in place of the real (llama.cpp-backed) ModelRunner.
        self.runner = runner if runner is not None else ModelRunner(config)
        # Prefix caching copies partial KV ranges, which llama.cpp only permits
        # on a unified cache — on the sliced one it aborts the process rather
        # than returning an error (see ModelRunner.supports_prefix_copy). If the
        # runner didn't get a unified cache, turn the feature off instead.
        if config.enable_prefix_caching and not getattr(
            self.runner, "supports_prefix_copy", True
        ):
            print(
                "[llomo] prefix caching disabled: this context has a sliced KV "
                "cache, where a partial seq_cp() aborts llama.cpp. Set "
                "LLOMO_KV_UNIFIED=1 (the default) to use it. Other features "
                "are unaffected."
            )
            config.enable_prefix_caching = False
        self.scheduler = Scheduler(config, self.runner)
        # Per-sequence detokenization bookkeeping: how much text we've emitted.
        self._emitted_len: dict[int, int] = {}

        # Speculative decoding (Feature 6): optional draft model. ``draft_runner``
        # is injectable for tests; otherwise we build one from the draft GGUF.
        self._spec: Optional[SpeculativeDecoder] = None
        if config.enable_speculative:
            if draft_runner is None and runner is None:
                draft_runner = self._build_draft_runner()
            if draft_runner is not None:
                self._spec = SpeculativeDecoder(
                    config.num_speculative_tokens,
                    self.runner,
                    draft_runner,
                    sync_chunk=config.max_num_batched_tokens,
                )

    def _build_draft_runner(self) -> ModelRunner:
        # The draft serves one sequence with a plain (f16, no-LoRA) context.
        draft_config = dataclasses.replace(
            self.config,
            model=self.config.speculative_model,
            max_num_seqs=1,
            kv_cache_type_k="f16",
            kv_cache_type_v="f16",
            lora=None,
            speculative_model=None,
        )
        return ModelRunner(draft_config)

    # ------------------------------------------------------------------ #
    # Request intake (called on the engine thread)
    # ------------------------------------------------------------------ #
    def add_request(
        self, request_id: str, prompt_text: str, sampling_params: SamplingParams
    ) -> Optional[RequestOutput]:
        # Most chat templates emit the model's BOS themselves — Gemma's begins
        # with `{{ bos_token }}` — and llama.cpp's tokenizer prepends another
        # unless told not to, leaving every chat prompt starting with two. It
        # says so on every request ("the final prompt starts with 2 BOS tokens.
        # Are you sure this is what you want?"), and no, we are not: a doubled
        # BOS is a prompt prefix the model never saw in training.
        #
        # Deciding from the text rather than from the endpoint keeps both paths
        # right: a template that omits BOS still gets one, and a raw /generate
        # prompt that happens to carry its own doesn't get a second.
        bos = getattr(self.runner, "bos_token_str", "") or ""
        add_special = not (bos and prompt_text.startswith(bos))
        token_ids = self.runner.tokenize(prompt_text, add_special=add_special)
        # Validate the prompt here so an oversized one fails immediately and
        # clearly, instead of being admitted and then failing deep inside
        # decode() with a cryptic native error after already reserving (and,
        # until it finishes/aborts, holding) resources.
        #
        # What the ceiling *is* depends on the KV layout the runner got. With a
        # unified cache (the default) n_ctx is one shared pool and a single
        # request may use all of it; with llama.cpp's default sliced layout the
        # context's `n_seq_max` lanes each get a fixed, equal share and a
        # request's own `llama_decode()` fails ("failed to find a memory slot")
        # past `n_ctx // max_num_seqs`, even with every other lane idle. Ask the
        # runner rather than assume — an older binding has no unified flag.
        unified = getattr(self.runner, "kv_unified", False)
        max_len = self.config.max_model_len or self.config.n_ctx
        if unified:
            why = f"n_ctx={self.config.n_ctx} -- raise n_ctx to allow longer prompts"
        else:
            max_len = min(max_len, self.config.n_ctx // self.config.max_num_seqs)
            why = (
                f"n_ctx={self.config.n_ctx} split across max_num_seqs="
                f"{self.config.max_num_seqs} lanes -- raise n_ctx, lower "
                "max_num_seqs, or enable LLOMO_KV_UNIFIED to allow longer prompts"
            )
        if len(token_ids) >= max_len:
            return RequestOutput(
                request_id=request_id,
                finished=True,
                finish_reason="error",
                error=(
                    f"prompt has {len(token_ids)} tokens, exceeds this server's "
                    f"per-request limit of {max_len} ({why})"
                ),
            )
        if len(token_ids) + sampling_params.max_tokens > max_len:
            sampling_params.max_tokens = max(1, max_len - len(token_ids))
        seq = Sequence(request_id, token_ids, sampling_params)
        self.scheduler.add(seq)
        return None

    def abort(self, request_id: str) -> None:
        self.scheduler.abort(request_id)

    # ------------------------------------------------------------------ #
    # One iteration
    # ------------------------------------------------------------------ #
    def step(self) -> List[RequestOutput]:
        if self._spec is not None and self._should_speculate():
            return self._spec_step()
        return self._normal_step()

    def _should_speculate(self) -> bool:
        """Speculative decoding pays off for a lone greedy decoder.

        With a single in-flight request there is no batch to amortize over, so
        cutting target passes is the win. With more (or any waiting) requests,
        continuous batching already keeps the CPU busy and we use the normal
        path. We also require the prompt to be fully prefilled and greedy
        sampling, which keeps speculation lossless.
        """
        sched = self.scheduler
        if sched.num_running != 1 or sched.num_waiting != 0:
            return False
        seq = sched.running[0]
        return (
            seq.status == SequenceStatus.RUNNING
            and seq.is_prefill_done
            and seq.sampling_params.greedy
        )

    def _spec_step(self) -> List[RequestOutput]:
        seq = self.scheduler.running[0]
        # Speculation writes up to k extra tokens of KV before trimming; make
        # sure the paged budget can hold them, else fall back to a normal step.
        needed = seq.num_computed_tokens + self._spec.k + 1
        if needed > (self.config.max_model_len or self.config.n_ctx):
            return self._normal_step()
        if not self.scheduler.block_manager.allocate(seq, needed):
            return self._normal_step()

        accepted = self._spec.step_sequence(seq)
        outputs: List[RequestOutput] = []
        for token in accepted:
            out = self._process_sampled(seq, token)
            outputs.append(out)
            if out.finished:
                break
        if seq.status.is_finished:
            self._spec.drop(seq)
        self.scheduler.remove_finished()
        return outputs

    def _normal_step(self) -> List[RequestOutput]:
        spans = self.scheduler.schedule()
        if not spans:
            return []

        # Pack tokens from every scheduled sequence into one batch.
        items = []
        for sp in spans:
            seq = sp.seq
            last = sp.end - 1
            for pos in range(sp.start, sp.end):
                want = sp.want_logits and pos == last
                items.append((seq.seq_id, seq.get_token_id(pos), pos, want))

        try:
            logit_index = self.runner.decode(items)
        except Exception as exc:
            return self._abort_batch(spans, str(exc))

        for sp in spans:
            sp.seq.advance_computed(sp.end - sp.start)

        outputs: List[RequestOutput] = []
        for sp in spans:
            if not sp.want_logits:
                continue  # mid-prefill chunk: nothing to sample yet
            seq = sp.seq
            token = self.runner.sample(seq.seq_uid, logit_index[seq.seq_id])
            outputs.append(self._process_sampled(seq, token))

        self.scheduler.remove_finished()
        return outputs

    def _abort_batch(self, spans: List[ScheduledSpan], message: str) -> List[RequestOutput]:
        """Recover from a fused-batch `decode()` failure (KV exhaustion, a
        native binding error, ...): every sequence in `spans` shares the one
        broken decode call, so none of them can be individually retried.

        Without this, the failing sequences stay in `scheduler.running`
        un-advanced (we never reach `advance_computed`): the next tick
        re-schedules and re-fails the exact same batch, forever -- leaking
        their KV blocks and lanes until the instance runs out of capacity for
        *new* requests too. Aborting them here frees those resources and gives
        each request its own error instead of only a best-effort broadcast.
        """
        outputs: List[RequestOutput] = []
        for sp in spans:
            seq = sp.seq
            if seq.status.is_finished:
                continue  # already flagged by an earlier span this batch
            seq.finish(SequenceStatus.FINISHED_ABORTED, "error")
            outputs.append(
                RequestOutput(
                    request_id=seq.request_id,
                    finished=True,
                    finish_reason="error",
                    error=message,
                    prompt_tokens=seq.prompt_len,
                    output_tokens=seq.output_len,
                )
            )
        self.scheduler.remove_finished()
        return outputs

    # ------------------------------------------------------------------ #
    def _process_sampled(self, seq: Sequence, token: int) -> RequestOutput:
        params = seq.sampling_params
        finished = False
        finish_reason: Optional[str] = None

        is_eog = self.runner.is_eog(token)
        if is_eog and not params.ignore_eos:
            # End-of-generation: stop without emitting the control token.
            seq.finish(SequenceStatus.FINISHED_STOPPED, "stop")
            finished, finish_reason = True, "stop"
        else:
            seq.append_output_token(token)
            if seq.output_len >= params.max_tokens:
                seq.finish(SequenceStatus.FINISHED_LENGTH, "length")
                finished, finish_reason = True, "length"

        # Detokenize the full output and compute the unseen delta. Re-decoding the
        # whole (short) completion avoids splitting multi-byte UTF-8 sequences.
        full_text = self.runner.detokenize(seq.output_token_ids)
        emitted = self._emitted_len.get(seq.seq_uid, 0)

        if not finished and params.stop:
            stop_at = _find_stop(full_text, params.stop)
            if stop_at is not None:
                full_text = full_text[:stop_at]
                seq.finish(SequenceStatus.FINISHED_STOPPED, "stop")
                finished, finish_reason = True, "stop"

        # While still generating, hold back any trailing text that could be the
        # start of a stop string, so a partial marker (e.g. "<|im") never leaks
        # before we know whether it completes into a real stop. Flush it on
        # finish (when no stop matched, the held-back tail is genuine output).
        if finished or not params.stop:
            visible_end = len(full_text)
        else:
            visible_end = _safe_emit_len(full_text, params.stop)
        delta = full_text[emitted:visible_end] if visible_end > emitted else ""
        self._emitted_len[seq.seq_uid] = emitted + len(delta)

        out = RequestOutput(
            request_id=seq.request_id,
            delta_text=delta,
            delta_token_ids=[token] if not is_eog else [],
            finished=finished,
            finish_reason=finish_reason,
            prompt_tokens=seq.prompt_len,
            output_tokens=seq.output_len,
            cached_tokens=seq.num_cached_tokens,
        )
        if finished:
            self._emitted_len.pop(seq.seq_uid, None)
        return out

    def stats(self) -> dict:
        s = self.scheduler.stats()
        if self._spec is not None:
            s["speculative"] = True
        return s

    def shutdown(self) -> None:
        self.runner.shutdown()
        if self._spec is not None:
            self._spec.draft.shutdown()


def _find_stop(text: str, stops: List[str]) -> Optional[int]:
    earliest: Optional[int] = None
    for s in stops:
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    return earliest


def _safe_emit_len(text: str, stops: List[str]) -> int:
    """Chars of ``text`` safe to emit now without splitting a future stop match.

    Returns ``len(text)`` minus the longest trailing run of ``text`` that is a
    *proper* prefix of any stop string (the next tokens might complete it).
    """
    hold = 0
    for s in stops:
        limit = min(len(s) - 1, len(text))
        for k in range(limit, hold, -1):
            if s.startswith(text[-k:]):
                hold = k
                break
    return len(text) - hold
