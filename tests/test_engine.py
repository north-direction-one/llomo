"""Tests for the scheduler and the step loop, using the fake runner.

These exercise the headline features end to end without a real model:
continuous batching, chunked prefill, admission/queueing, prefix-cache reuse,
and stop conditions.
"""
from __future__ import annotations

from llomo.config import EngineConfig
from llomo.engine.llm_engine import LLMEngine
from llomo.engine.scheduler import Scheduler
from llomo.engine.sequence import Sequence, SequenceStatus
from llomo.sampling_params import SamplingParams

from .fake_runner import FakeRunner


def _config(**kw) -> EngineConfig:
    base = dict(
        model="fake.gguf",
        n_ctx=512,
        block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
    )
    base.update(kw)
    return EngineConfig(**base)


# --------------------------------------------------------------------------- #
# Scheduler: admission honors the lane budget (continuous batching cap)
# --------------------------------------------------------------------------- #
def test_scheduler_caps_at_max_num_seqs():
    sched = Scheduler(_config(max_num_seqs=2), FakeRunner())
    for i in range(3):
        sched.add(Sequence(f"r{i}", [1] * 10, SamplingParams(max_tokens=5)))
    spans = sched.schedule()
    assert len(spans) == 2
    assert sched.num_running == 2
    assert sched.num_waiting == 1
    assert all(sp.is_prefill and sp.want_logits for sp in spans)


def test_scheduler_batches_multiple_sequences_into_one_step():
    sched = Scheduler(_config(max_num_seqs=4, max_num_batched_tokens=128), FakeRunner())
    for i in range(3):
        sched.add(Sequence(f"r{i}", [1] * 5, SamplingParams()))
    spans = sched.schedule()
    # All three admitted and packed into the same scheduling step.
    assert {sp.seq.request_id for sp in spans} == {"r0", "r1", "r2"}


# --------------------------------------------------------------------------- #
# Scheduler: chunked prefill splits a long prompt across steps
# --------------------------------------------------------------------------- #
def test_chunked_prefill_splits_long_prompt():
    sched = Scheduler(_config(max_num_seqs=1, max_num_batched_tokens=8), FakeRunner())
    seq = Sequence("r", [1] * 20, SamplingParams())
    sched.add(seq)

    sp = sched.schedule()[0]
    assert (sp.start, sp.end, sp.want_logits) == (0, 8, False)
    seq.advance_computed(8)

    sp = sched.schedule()[0]
    assert (sp.start, sp.end, sp.want_logits) == (8, 16, False)
    seq.advance_computed(8)

    sp = sched.schedule()[0]
    # Final chunk reaches the prompt end -> logits requested for first sample.
    assert (sp.start, sp.end, sp.want_logits) == (16, 20, True)


# --------------------------------------------------------------------------- #
# Scheduler: token budget bounds a single step
# --------------------------------------------------------------------------- #
def test_token_budget_limits_step():
    sched = Scheduler(_config(max_num_seqs=8, max_num_batched_tokens=12), FakeRunner())
    for i in range(4):
        sched.add(Sequence(f"r{i}", [1] * 5, SamplingParams()))
    spans = sched.schedule()
    assert sum(sp.end - sp.start for sp in spans) <= 12


# --------------------------------------------------------------------------- #
# Prefix caching: a shared prefix is reused via kv_copy
# --------------------------------------------------------------------------- #
def test_prefix_cache_reuses_shared_prefix():
    runner = FakeRunner()
    sched = Scheduler(
        _config(enable_prefix_caching=True, max_num_seqs=3, n_ctx=512), runner
    )

    # First request: run prefill to completion, finish, donate prefix to cache.
    s0 = Sequence("r0", list(range(32)), SamplingParams())
    sched.add(s0)
    sched.schedule()
    s0.advance_computed(s0.num_uncomputed_tokens())
    s0.finish(SequenceStatus.FINISHED_STOPPED, "stop")
    sched.remove_finished()
    assert sched.prefix_cache.stats()["entries"] == 1

    # Second request shares the 32-token prefix.
    s1 = Sequence("r1", list(range(32)) + [999], SamplingParams())
    sched.add(s1)
    sched.schedule()
    assert s1.num_cached_tokens == 32
    assert runner.kv_copied, "expected a kv_copy for the reused prefix"
    src, dst, p0, p1 = runner.kv_copied[-1]
    assert (p0, p1) == (0, 32) and src != dst


def test_cached_prefixes_give_lanes_back_under_load():
    """Regression: cached prefixes hold KV lanes, and nothing used to hand one
    back except an insert overflowing `max_entries`. Sized at
    `max_num_seqs - 1`, the cache would settle holding every lane but one and
    concurrency would collapse to serial -- a prefix cache is supposed to make
    the server faster, not narrower."""
    runner = FakeRunner()
    sched = Scheduler(_config(enable_prefix_caching=True, max_num_seqs=2, n_ctx=512), runner)
    assert sched.prefix_cache.max_entries == 1

    # One request runs to completion and donates its lane to the cache.
    s0 = Sequence("r0", list(range(32)), SamplingParams())
    sched.add(s0)
    sched.schedule()
    s0.advance_computed(s0.num_uncomputed_tokens())
    s0.finish(SequenceStatus.FINISHED_STOPPED, "stop")
    sched.remove_finished()
    assert sched.prefix_cache.stats()["entries"] == 1
    assert len(sched._free_lanes) == 1  # the cache is sitting on the other one

    # Both lanes' worth of new work must still get in: the second request
    # reclaims the cached prefix's lane rather than waiting behind it.
    for i in (1, 2):
        sched.add(Sequence(f"r{i}", [500 + i, 600 + i, 700 + i], SamplingParams()))
    sched.schedule()

    assert sched.num_running == 2, "second request was starved by the prefix cache"
    assert sched.num_waiting == 0
    assert sched.prefix_cache.stats()["entries"] == 0  # evicted to free the lane


def test_a_lane_reclaimed_from_the_prefix_cache_is_wiped_before_reuse():
    """Regression for a hard, self-perpetuating failure.

    Lanes returned to the pool must carry no KV. llama.cpp requires a
    sequence's positions to stay consecutive, so admitting a fresh request onto
    a lane that still holds a cached prefix's KV fails that decode outright
    ("inconsistent sequence positions ... starting position of Y = 0") — and
    keeps failing, because nothing clears the lane afterwards. Every request
    routed there 400s while /health still answers, so the instance looks up.

    `finish_seq` always wiped; `PrefixCache._evict_one` handed the lane straight
    back, which only surfaces once eviction actually runs.
    """
    runner = FakeRunner()
    sched = Scheduler(_config(enable_prefix_caching=True, max_num_seqs=2, n_ctx=512), runner)

    # Fill the cache so the only way to admit anything else is to evict.
    s0 = Sequence("r0", list(range(32)), SamplingParams())
    sched.add(s0)
    sched.schedule()
    s0.advance_computed(s0.num_uncomputed_tokens())
    s0.finish(SequenceStatus.FINISHED_STOPPED, "stop")
    sched.remove_finished()
    donated = sched.prefix_cache._entries[0].seq_id

    runner.kv_removed.clear()
    for i in (1, 2):
        sched.add(Sequence(f"r{i}", [500 + i, 600 + i], SamplingParams()))
    sched.schedule()

    # The reclaimed lane must have been fully cleared (-1, -1 = whole lane).
    assert (donated, -1, -1) in runner.kv_removed, (
        f"lane {donated} was reused without wiping its KV: {runner.kv_removed}"
    )


class BosRunner(FakeRunner):
    """Records how `add_special` was chosen, and speaks a model with a BOS."""

    bos_token_str = "<bos>"

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.add_special_calls: list[bool] = []

    def tokenize(self, text, add_special=True, parse_special=True):
        self.add_special_calls.append(add_special)
        return super().tokenize(text, add_special, parse_special)


def test_prompt_that_already_carries_bos_is_not_given_a_second_one():
    """Chat templates emit the model's BOS themselves (Gemma's starts with
    `{{ bos_token }}`), and llama.cpp prepends another unless told not to —
    which it warns about on every single request. Two BOS tokens are a prompt
    prefix the model never saw in training."""
    runner = BosRunner(script=[1], eog_token=0)
    engine = LLMEngine(_config(), runner=runner)

    engine.add_request("x", "<bos><start_of_turn>user\nhi", SamplingParams(max_tokens=4))

    assert runner.add_special_calls == [False]


def test_prompt_without_bos_still_gets_one():
    """The other half: a template that omits BOS, or a raw /generate prompt,
    must still be given the special tokens llama.cpp would normally add."""
    runner = BosRunner(script=[1], eog_token=0)
    engine = LLMEngine(_config(), runner=runner)

    engine.add_request("x", "Once upon a time", SamplingParams(max_tokens=4))

    assert runner.add_special_calls == [True]


# --------------------------------------------------------------------------- #
# Step loop: full generation terminates on EOG
# --------------------------------------------------------------------------- #
def _run_to_finish(engine: LLMEngine, max_steps: int = 100):
    collected = []
    for _ in range(max_steps):
        outs = engine.step()
        collected.extend(outs)
        if any(o.finished for o in outs):
            break
    return collected


def test_engine_generates_until_eog():
    runner = FakeRunner(script=[201, 202, 203], eog_token=0)
    engine = LLMEngine(_config(), runner=runner)
    engine.add_request("a", "hello world", SamplingParams(max_tokens=10))

    outs = _run_to_finish(engine)
    final = next(o for o in outs if o.finished)
    assert final.finish_reason == "stop"
    assert final.output_tokens == 3
    full = "".join(o.delta_text for o in outs)
    assert full == runner.detokenize([201, 202, 203])
    # Sequence freed -> back to idle.
    assert not engine.scheduler.has_work()


def test_engine_stops_on_max_tokens():
    runner = FakeRunner(script=[7] * 50, eog_token=0)  # never emits EOG
    engine = LLMEngine(_config(), runner=runner)
    engine.add_request("b", "hi", SamplingParams(max_tokens=4))

    outs = _run_to_finish(engine)
    final = next(o for o in outs if o.finished)
    assert final.finish_reason == "length"
    assert final.output_tokens == 4


def test_engine_two_requests_run_concurrently():
    runner = FakeRunner(script=[5, 6], eog_token=0)
    engine = LLMEngine(_config(max_num_seqs=2), runner=runner)
    engine.add_request("a", "one two", SamplingParams(max_tokens=10))
    engine.add_request("b", "three four", SamplingParams(max_tokens=10))

    outs = _run_to_finish(engine)
    finished = {o.request_id for o in outs if o.finished}
    assert finished == {"a", "b"}
    # The first decode batch after prefill should carry both sequences together.
    multi_seq_batches = [
        b for b in runner.decoded_batches if len({item[0] for item in b}) > 1
    ]
    assert multi_seq_batches, "expected continuous batching across the two requests"
