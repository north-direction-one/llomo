"""Regression test for a decode()-failure resource leak.

Bug: when `ModelRunner.decode()` raised (e.g. the native "failed to find a
memory slot" / GGML_ASSERT-class failures seen against a real llama.cpp
build), `LLMEngine._normal_step()` let the exception propagate straight out.
The caller (`AsyncLLMEngine._run_loop`) only broadcast an error to open
streams -- it never touched `scheduler.running`, so the sequences that were
part of the failed batch stayed there forever: un-advanced, still holding
their KV blocks and lane. Every following tick rescheduled and re-failed the
same stuck batch, permanently leaking capacity until the instance could admit
no new requests at all (confirmed against a real llama.cpp build: `used_blocks`
grew and never came back down across repeated failures).

Fix: `_normal_step()` now catches a decode() failure and aborts every sequence
in the failed batch via `_abort_batch`, freeing their blocks/lane and emitting
a proper per-request error output.
"""
from __future__ import annotations

from llomo.config import EngineConfig
from llomo.engine.llm_engine import LLMEngine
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


class FlakyRunner(FakeRunner):
    """A FakeRunner whose decode() raises on specific calls (0-indexed)."""

    def __init__(self, fail_on_calls: set[int], **kw) -> None:
        super().__init__(**kw)
        self.fail_on_calls = fail_on_calls
        self.decode_call_count = 0

    def decode(self, items):
        call = self.decode_call_count
        self.decode_call_count += 1
        if call in self.fail_on_calls:
            raise RuntimeError("llama_decode failed (rc=1)")
        return super().decode(items)


def test_decode_failure_does_not_leak_blocks_or_lanes():
    runner = FlakyRunner(fail_on_calls={0}, script=[1, 2, 3], eog_token=0)
    engine = LLMEngine(_config(), runner=runner)
    engine.add_request("a", "hello world", SamplingParams(max_tokens=10))

    outs = engine.step()  # the one and only decode() call fails

    assert len(outs) == 1
    out = outs[0]
    assert out.finished is True
    assert out.finish_reason == "error"
    assert "rc=1" in (out.error or "")

    # No sequence left stuck in the scheduler...
    assert engine.scheduler.num_running == 0
    assert engine.scheduler.num_waiting == 0
    assert not engine.scheduler.has_work()
    # ...and every block + lane was actually freed, not just abandoned.
    bm = engine.scheduler.block_manager
    assert bm.num_used_blocks == 0
    assert len(engine.scheduler._free_lanes) == engine.config.max_num_seqs


def test_engine_keeps_working_after_a_decode_failure():
    """The specific symptom this bug caused: after one failed request, every
    later request kept re-hitting a stuck, leaked batch and failing too."""
    runner = FlakyRunner(fail_on_calls={0}, script=[1, 2, 3], eog_token=0)
    engine = LLMEngine(_config(), runner=runner)

    engine.add_request("bad", "this one fails", SamplingParams(max_tokens=10))
    first = engine.step()
    assert first[0].finish_reason == "error"

    engine.add_request("good", "this one should work", SamplingParams(max_tokens=10))
    outs = []
    for _ in range(20):
        outs.extend(engine.step())
        if any(o.finished for o in outs):
            break

    final = next(o for o in outs if o.finished)
    assert final.request_id == "good"
    assert final.finish_reason == "stop"  # ran the fake script to EOG normally


def test_add_request_rejects_prompts_over_the_per_lane_ceiling():
    """The sliced-KV fallback: without a unified cache, `n_ctx` is divided
    evenly across `max_num_seqs` lanes (confirmed empirically -- a single fresh
    request already fails decode() past n_ctx // max_num_seqs, even with every
    other lane idle), so a prompt under n_ctx but over that per-lane share must
    be rejected immediately at intake, not admitted and left to fail deep
    inside decode().

    FakeRunner reports no `kv_unified`, which is exactly what an older
    llama-cpp-python without the flag looks like -- so this covers the fallback
    that `kv_unified=True` (see the unified tests below) normally replaces."""
    runner = FakeRunner(script=[1], eog_token=0)
    # n_ctx=512, max_num_seqs=4 -> per-lane ceiling is 128 tokens.
    engine = LLMEngine(_config(max_num_seqs=4), runner=runner)

    too_long_prompt = " ".join(f"w{i}" for i in range(200))  # well under n_ctx=512
    out = engine.add_request("x", too_long_prompt, SamplingParams(max_tokens=5))

    assert out is not None
    assert out.finished is True
    assert out.finish_reason == "error"
    assert "128" in out.error  # names the real (per-lane), not the raw n_ctx, ceiling
    assert not engine.scheduler.has_work()  # never touched the scheduler


def test_add_request_accepts_prompts_within_the_per_lane_ceiling():
    runner = FakeRunner(script=[1], eog_token=0)
    engine = LLMEngine(_config(max_num_seqs=4), runner=runner)  # ceiling: 128

    short_prompt = " ".join(f"w{i}" for i in range(50))
    out = engine.add_request("x", short_prompt, SamplingParams(max_tokens=5))

    assert out is None  # accepted, queued
    assert engine.scheduler.num_waiting == 1


class UnifiedRunner(FakeRunner):
    """A FakeRunner on a unified KV cache — one pool, not per-lane slices."""

    kv_unified = True


def test_unified_kv_lets_one_request_use_the_whole_context():
    """With `kv_unified` the lanes share one pool, so the per-lane ceiling that
    the sliced layout imposes must not be applied: a 200-token prompt fits in
    n_ctx=512 even though n_ctx // max_num_seqs is only 128."""
    engine = LLMEngine(_config(max_num_seqs=4), runner=UnifiedRunner(script=[1], eog_token=0))

    prompt = " ".join(f"w{i}" for i in range(200))  # over 128, under 512
    out = engine.add_request("x", prompt, SamplingParams(max_tokens=5))

    assert out is None  # accepted, queued
    assert engine.scheduler.num_waiting == 1


def test_unified_kv_still_rejects_prompts_over_the_whole_context():
    """The pool is shared, not infinite — n_ctx is still a real ceiling."""
    engine = LLMEngine(_config(max_num_seqs=4), runner=UnifiedRunner(script=[1], eog_token=0))

    prompt = " ".join(f"w{i}" for i in range(600))  # over n_ctx=512
    out = engine.add_request("x", prompt, SamplingParams(max_tokens=5))

    assert out is not None
    assert out.finish_reason == "error"
    assert "512" in out.error
    assert "lanes" not in out.error  # the sliced explanation would be wrong here
    assert not engine.scheduler.has_work()


def test_decode_failure_mid_batch_aborts_every_sequence_in_it():
    """A fused-batch failure affects ALL sequences packed into that batch, not
    just one -- every one of them must be cleaned up, not just the first."""
    runner = FlakyRunner(fail_on_calls={0}, script=[1, 2], eog_token=0)
    engine = LLMEngine(_config(max_num_seqs=4), runner=runner)
    engine.add_request("a", "one", SamplingParams(max_tokens=5))
    engine.add_request("b", "two", SamplingParams(max_tokens=5))
    engine.add_request("c", "three", SamplingParams(max_tokens=5))

    outs = engine.step()

    errored_ids = {o.request_id for o in outs if o.finish_reason == "error"}
    assert errored_ids == {"a", "b", "c"}
    assert engine.scheduler.num_running == 0
    assert engine.scheduler.block_manager.num_used_blocks == 0
