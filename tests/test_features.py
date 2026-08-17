"""Tests for Features 4-7: KV-cache quantization config, speculative decoding,
Prometheus metrics rendering, and LoRA/spec wiring — all without a real model.
"""
from __future__ import annotations

import asyncio
from typing import List

import pytest

from llomo.__main__ import build_config
from llomo.chat import chat_stops
from llomo.config import (
    EngineConfig,
    LoraModelEntry,
    _parse_gpu_layers,
    _parse_lora_models,
    _parse_tensor_split,
)
from llomo.engine.lazy_runner import LazyRunner
from llomo.engine.llm_engine import LLMEngine, _safe_emit_len
from llomo.engine.model_registry import ModelRegistry, UnknownModelError
from llomo.engine.model_runner import GGML_TYPES, ggml_type
from llomo.engine.sequence import Sequence
from llomo.engine.speculative import SpeculativeDecoder
from llomo.entrypoints.api.server import _render_prometheus
from llomo.sampling_params import SamplingParams

from .fake_runner import FakeRunner


# --------------------------------------------------------------------------- #
# Feature 4: KV-cache quantization config
# --------------------------------------------------------------------------- #
def test_ggml_type_mapping_and_unknown():
    assert ggml_type("f16") == GGML_TYPES["f16"]
    assert ggml_type("Q4_0") == GGML_TYPES["q4_0"]  # case-insensitive
    with pytest.raises(RuntimeError):
        ggml_type("nope")


def test_quantized_value_cache_forces_flash_attn():
    cfg = EngineConfig(model="x.gguf", kv_cache_type_v="q8_0")
    assert cfg.flash_attn is True
    assert cfg.kv_quantized is True


def test_f16_cache_leaves_flash_attn_off():
    cfg = EngineConfig(model="x.gguf")
    assert cfg.flash_attn is False
    assert cfg.kv_quantized is False


# --------------------------------------------------------------------------- #
# GPU support: CPU -> weak (partial) -> high-end (all) -> multi-GPU
# --------------------------------------------------------------------------- #
def test_parse_gpu_layers():
    assert _parse_gpu_layers("0") == 0          # CPU
    assert _parse_gpu_layers("16") == 16        # weak GPU: partial offload
    assert _parse_gpu_layers("auto") == -1      # high-end GPU: all
    assert _parse_gpu_layers("all") == -1
    assert _parse_gpu_layers("-1") == -1


def test_parse_tensor_split():
    assert _parse_tensor_split("0.6,0.4") == [0.6, 0.4]
    assert _parse_tensor_split("0.5 0.5") == [0.5, 0.5]  # space-separated too
    assert _parse_tensor_split(None) is None
    assert _parse_tensor_split("") is None


def test_gpu_offload_property():
    assert EngineConfig(model="m.gguf").gpu_offload is False           # default CPU
    assert EngineConfig(model="m.gguf", n_gpu_layers=20).gpu_offload is True
    assert EngineConfig(model="m.gguf", n_gpu_layers=-1).gpu_offload is True


def test_cli_parses_gpu_flags():
    cfg = build_config([
        "--model", "m.gguf",
        "--n-gpu-layers", "auto",
        "--tensor-split", "0.7,0.3",
        "--main-gpu", "1",
        "--split-mode", "row",
    ])
    assert cfg.n_gpu_layers == -1
    assert cfg.tensor_split == [0.7, 0.3]
    assert cfg.main_gpu == 1
    assert cfg.split_mode == "row"


def test_cli_defaults_to_cpu():
    cfg = build_config(["--model", "m.gguf"])
    assert cfg.n_gpu_layers == 0
    assert cfg.gpu_offload is False


# --------------------------------------------------------------------------- #
# Regression: --no-prefix-caching / --no-chunked-prefill must respect the
# env-var-derived default, not silently force the feature back on. Both flags
# are bare `action="store_true"`, whose implicit default is False; without
# `default=not defaults.enable_prefix_caching` (etc.) passed explicitly,
# LLOMO_PREFIX_CACHING=0 (or any env var) would be overridden back to True by
# every CLI invocation, including a bare `python -m llomo` with no flags.
# --------------------------------------------------------------------------- #
def test_cli_with_no_flags_respects_prefix_caching_default(monkeypatch):
    monkeypatch.setenv("LLOMO_PREFIX_CACHING", "0")
    cfg = build_config(["--model", "m.gguf"])
    assert cfg.enable_prefix_caching is False


def test_cli_flag_can_still_force_prefix_caching_off(monkeypatch):
    monkeypatch.delenv("LLOMO_PREFIX_CACHING", raising=False)
    cfg = build_config(["--model", "m.gguf", "--no-prefix-caching"])
    assert cfg.enable_prefix_caching is False


def test_cli_with_no_flags_respects_chunked_prefill_default(monkeypatch):
    monkeypatch.setenv("LLOMO_CHUNKED_PREFILL", "0")
    cfg = build_config(["--model", "m.gguf"])
    assert cfg.enable_chunked_prefill is False


# --------------------------------------------------------------------------- #
# Feature 6: speculative decoding config + algorithm
# --------------------------------------------------------------------------- #
def test_enable_speculative_flag():
    assert EngineConfig(model="x.gguf").enable_speculative is False
    cfg = EngineConfig(model="x.gguf", speculative_model="draft.gguf")
    assert cfg.enable_speculative is True
    assert cfg.num_speculative_tokens >= 1


class _SpecRunner:
    """Minimal target/draft surface with a scripted argmax call queue."""

    def __init__(self, argmax: List[int], eog: int = 0) -> None:
        self._argmax = list(argmax)
        self.eog = eog
        self.removed: List[tuple] = []
        self.decoded: List[list] = []

    def decode(self, items):
        self.decoded.append(list(items))
        return {}

    def verify_argmax(self, i: int) -> int:
        return self._argmax.pop(0)

    def kv_remove(self, seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.removed.append((seq_id, p0, p1))

    def is_eog(self, t: int) -> bool:
        return t == self.eog


def _decode_seq(prompt_len: int, x: int, lane: int = 1) -> Sequence:
    seq = Sequence("r", list(range(prompt_len)), SamplingParams(temperature=0))
    seq.seq_id = lane
    seq.num_computed_tokens = prompt_len  # prefill done
    seq.append_output_token(x)            # last token, KV not yet computed
    return seq


def test_spec_full_acceptance_emits_k_plus_one():
    p = 4
    draft = _SpecRunner(argmax=[11, 12, 13])
    target = _SpecRunner(argmax=[11, 12, 13, 99])  # all drafts match + bonus
    dec = SpeculativeDecoder(k=3, target=target, draft=draft)
    seq = _decode_seq(p, x=10)

    accepted = dec.step_sequence(seq)
    assert accepted == [11, 12, 13, 99]
    assert seq.num_computed_tokens == p + 4
    # target KV trimmed to the committed prefix
    assert target.removed[-1] == (1, p + 4, -1)
    # draft lane wiped on first use, then trimmed to what it had ingested
    assert draft.removed[0] == (0, -1, -1)


def test_spec_partial_acceptance():
    p = 4
    draft = _SpecRunner(argmax=[11, 12, 13])
    target = _SpecRunner(argmax=[11, 55, 0, 0])  # d1 ok, d2 rejected -> bonus 55
    dec = SpeculativeDecoder(k=3, target=target, draft=draft)
    seq = _decode_seq(p, x=10)

    accepted = dec.step_sequence(seq)
    assert accepted == [11, 55]
    assert seq.num_computed_tokens == p + 2
    assert target.removed[-1] == (1, p + 2, -1)


def test_spec_reject_first_emits_only_bonus():
    p = 4
    draft = _SpecRunner(argmax=[11, 12, 13])
    target = _SpecRunner(argmax=[77, 0, 0, 0])  # nothing matches -> bonus 77
    dec = SpeculativeDecoder(k=3, target=target, draft=draft)
    seq = _decode_seq(p, x=10)

    accepted = dec.step_sequence(seq)
    assert accepted == [77]
    assert seq.num_computed_tokens == p + 1


def test_spec_draft_eog_truncates_proposals():
    p = 4
    # draft proposes 11 then EOG(0): only two proposals despite k=3.
    draft = _SpecRunner(argmax=[11, 0])
    target = _SpecRunner(argmax=[11, 22, 33])  # tokens = [x, 11, 0] -> len 3
    dec = SpeculativeDecoder(k=3, target=target, draft=draft)
    seq = _decode_seq(p, x=10)

    accepted = dec.step_sequence(seq)
    # d1=11 matches t0=11 (a=1); d2=0 != t1=22 -> bonus 22
    assert accepted == [11, 22]
    assert seq.num_computed_tokens == p + 2


# --------------------------------------------------------------------------- #
# Feature 6: end-to-end through the engine (spec path activates for lone greedy)
# --------------------------------------------------------------------------- #
def _spec_config(**kw) -> EngineConfig:
    base = dict(
        model="fake.gguf",
        n_ctx=512,
        block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        speculative_model="draft.gguf",
        num_speculative_tokens=4,
    )
    base.update(kw)
    return EngineConfig(**base)


def test_engine_uses_speculative_path_and_finishes():
    target = FakeRunner(script=[55], eog_token=0)  # first token from prefill
    target.argmax_script = [101, 102]              # then spec emits 101, 102, EOG
    draft = FakeRunner(eog_token=0)
    draft.argmax_script = [999] * 200              # always proposes 999 (rejected)

    engine = LLMEngine(_spec_config(), runner=target, draft_runner=draft)
    assert engine._spec is not None

    engine.add_request("a", "hi there", SamplingParams(temperature=0, max_tokens=20))

    collected = []
    used_spec = False
    for _ in range(50):
        # detect the spec path: it activates once there is a lone, prefilled seq
        if engine._should_speculate():
            used_spec = True
        outs = engine.step()
        collected.extend(outs)
        if any(o.finished for o in outs):
            break

    final = next(o for o in collected if o.finished)
    assert used_spec, "speculative path never activated for the lone greedy request"
    assert final.finish_reason == "stop"
    full = "".join(o.delta_text for o in collected)
    assert full == target.detokenize([55, 101, 102])


def test_engine_skips_speculation_when_batched():
    engine = LLMEngine(_spec_config(), runner=FakeRunner(), draft_runner=FakeRunner())
    # Two concurrent requests -> not a lone sequence -> normal path.
    engine.add_request("a", "one", SamplingParams(temperature=0))
    engine.add_request("b", "two", SamplingParams(temperature=0))
    engine.step()  # admits both
    assert engine.scheduler.num_running == 2
    assert engine._should_speculate() is False


def test_engine_skips_speculation_for_sampled_request():
    engine = LLMEngine(_spec_config(), runner=FakeRunner(), draft_runner=FakeRunner())
    engine.add_request("a", "hi", SamplingParams(temperature=0.7))
    engine.step()
    assert engine._should_speculate() is False  # not greedy


# --------------------------------------------------------------------------- #
# Robustness: SWA models must not use prefix caching (seq_cp aborts on iSWA)
# --------------------------------------------------------------------------- #
def test_prefix_caching_disabled_for_swa_model():
    runner = FakeRunner()
    runner.supports_prefix_copy = False  # pretend this is a sliding-window model
    cfg = _spec_config(enable_prefix_caching=True, speculative_model=None)
    engine = LLMEngine(cfg, runner=runner)
    assert cfg.enable_prefix_caching is False
    assert engine.scheduler.prefix_cache is None


def test_prefix_caching_kept_for_full_attention_model():
    runner = FakeRunner()
    runner.supports_prefix_copy = True
    cfg = _spec_config(enable_prefix_caching=True, speculative_model=None)
    engine = LLMEngine(cfg, runner=runner)
    assert cfg.enable_prefix_caching is True
    assert engine.scheduler.prefix_cache is not None


# --------------------------------------------------------------------------- #
# Chat stop handling: never leak a turn-end marker as literal text
# --------------------------------------------------------------------------- #
def test_chat_stops_by_template():
    # Model-agnostic now: the model's own eos_token string is the only extra
    # signal, not a family guessed from chat_template contents.
    assert chat_stops() == ["<|endoftext|>"]
    assert chat_stops("<|im_end|>") == ["<|endoftext|>", "<|im_end|>"]
    assert chat_stops("<|eot_id|>") == ["<|endoftext|>", "<|eot_id|>"]


def test_safe_emit_len_holds_back_partial_stop():
    assert _safe_emit_len("hello", ["END"]) == 5            # no overlap -> all safe
    assert _safe_emit_len("hello<|im", ["<|im_end|>"]) == 5  # holds back "<|im"
    assert _safe_emit_len("abc<", ["<|im_end|>"]) == 3       # holds back "<"
    assert _safe_emit_len("done.", ["x"]) == 5               # nothing to hold


def _emit_config() -> EngineConfig:
    return EngineConfig(
        model="fake.gguf", n_ctx=256, block_size=16, max_num_seqs=1,
        max_num_batched_tokens=64, enable_prefix_caching=False,
    )


def _drive_emit(engine, seq, tokens):
    deltas = []
    for t in tokens:
        out = engine._process_sampled(seq, t)
        deltas.append(out.delta_text)
        if out.finished:
            break
    return "".join(deltas), out


def test_stop_marker_never_leaks_into_output():
    # FakeRunner.detokenize maps token -> chr(97 + token % 26); 52->'a' 28->'c' 29->'d'.
    engine = LLMEngine(_emit_config(), runner=FakeRunner(eog_token=0))
    seq = Sequence("r", [1], SamplingParams(temperature=0, max_tokens=99, stop=["cd"]))
    text, out = _drive_emit(engine, seq, [52, 28, 29])  # 'a','c','d' -> "acd", stop "cd"
    assert "cd" not in text
    assert text == "a"
    assert out.finished and out.finish_reason == "stop"


def test_held_back_tail_flushes_on_eog():
    engine = LLMEngine(_emit_config(), runner=FakeRunner(eog_token=0))
    seq = Sequence("r", [1], SamplingParams(temperature=0, max_tokens=99, stop=["zz"]))
    # 'a','z' then EOG: the trailing 'z' (a partial "zz") is held, then flushed.
    text, out = _drive_emit(engine, seq, [52, 25, 0])
    assert text == "az"
    assert out.finished and out.finish_reason == "stop"


# --------------------------------------------------------------------------- #
# Feature 7: LoRA — global config + per-catalog-entry overrides
# --------------------------------------------------------------------------- #
def test_parse_lora_models_basic():
    parsed = _parse_lora_models("gemma2-2b-support=gemma2-2b:models/loras/support.gguf")
    assert parsed == {
        "gemma2-2b-support": LoraModelEntry(
            base="gemma2-2b", lora="models/loras/support.gguf", scale=1.0
        )
    }


def test_parse_lora_models_with_scale_and_multiple_entries():
    parsed = _parse_lora_models("a=base1:one.gguf:0.5;b=base2:two.gguf")
    assert parsed["a"] == LoraModelEntry(base="base1", lora="one.gguf", scale=0.5)
    assert parsed["b"] == LoraModelEntry(base="base2", lora="two.gguf", scale=1.0)


def test_parse_lora_models_empty():
    assert _parse_lora_models(None) == {}
    assert _parse_lora_models("") == {}


def test_parse_lora_models_rejects_malformed_entry():
    with pytest.raises(ValueError):
        _parse_lora_models("missing-equals-sign")


def test_registry_lora_model_reuses_base_path_with_own_adapter(tmp_path):
    (tmp_path / "gemma2-2b.gguf").write_bytes(b"")
    lora_path = str(tmp_path / "support.gguf")
    cfg = EngineConfig(
        model="unused.gguf",
        models_dir=str(tmp_path),
        lora_models=_parse_lora_models(f"gemma2-2b-support=gemma2-2b:{lora_path}:0.8"),
    )
    registry = ModelRegistry(cfg)

    assert set(registry.names()) == {"gemma2-2b", "gemma2-2b-support"}
    base_cfg = registry._config_for("gemma2-2b")
    support_cfg = registry._config_for("gemma2-2b-support")
    # Same underlying .gguf path for both -- the point being no second copy of
    # the base weights is loaded, only a distinct adapter is applied.
    assert base_cfg.model == support_cfg.model == str(tmp_path / "gemma2-2b.gguf")
    assert base_cfg.lora is None
    assert support_cfg.lora == lora_path
    assert support_cfg.lora_scale == 0.8


def test_registry_unload_frees_the_engine_and_keeps_it_servable(tmp_path):
    (tmp_path / "gemma2-2b.gguf").write_bytes(b"")
    cfg = EngineConfig(model="unused.gguf", models_dir=str(tmp_path))
    registry = ModelRegistry(cfg)

    class _FakeEngine:
        def __init__(self):
            self.shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1

    engine = _FakeEngine()
    registry._engines["gemma2-2b"] = engine
    assert registry.is_loaded("gemma2-2b")

    assert asyncio.run(registry.unload("gemma2:2b")) is True  # name variants fold
    assert engine.shutdown_calls == 1
    assert registry.loaded_names() == []
    # Still in the catalog -- the next request boots it again.
    assert registry.names() == ["gemma2-2b"]


def test_registry_unload_of_an_unloaded_model_is_a_noop(tmp_path):
    (tmp_path / "gemma2-2b.gguf").write_bytes(b"")
    registry = ModelRegistry(EngineConfig(model="unused.gguf", models_dir=str(tmp_path)))

    assert asyncio.run(registry.unload("gemma2-2b")) is False


def test_registry_lora_model_unknown_base_raises(tmp_path):
    (tmp_path / "gemma2-2b.gguf").write_bytes(b"")
    cfg = EngineConfig(
        model="unused.gguf",
        models_dir=str(tmp_path),
        lora_models=_parse_lora_models("x=nonexistent:some.gguf"),
    )
    with pytest.raises(UnknownModelError):
        ModelRegistry(cfg)


# --------------------------------------------------------------------------- #
# Feature 7: Prometheus metrics rendering
# --------------------------------------------------------------------------- #
def test_render_prometheus_shapes_output():
    metrics = {
        "requests_total": 5,
        "requests_finished_total": 4,
        "requests_aborted_total": 1,
        "requests_errors_total": 0,
        "prompt_tokens_total": 120,
        "output_tokens_total": 300,
        "cached_tokens_total": 64,
        "scheduler": {
            "waiting": 2,
            "running": 1,
            "free_lanes": 13,
            "kv": {"used_blocks": 3, "total_blocks": 32, "usage": 0.09},
            "prefix_cache": {"total_hits": 7, "tokens_saved": 512, "entries": 2},
        },
    }
    text = _render_prometheus(metrics, model="qwen")

    assert '# TYPE llomo_requests_total counter' in text
    assert 'llomo_requests_total{model="qwen"} 5' in text
    assert 'llomo_output_tokens_total{model="qwen"} 300' in text
    assert 'llomo_kv_usage_ratio{model="qwen"} 0.09' in text
    assert 'llomo_prefix_cache_hits_total{model="qwen"} 7' in text
    assert text.endswith("\n")


# --------------------------------------------------------------------------- #
# Reranking mode: config flag, CLI parsing, mutual exclusivity with embedding
# --------------------------------------------------------------------------- #
def test_reranking_flag_off_by_default():
    assert EngineConfig(model="x.gguf").reranking is False


def test_embedding_and_reranking_are_mutually_exclusive():
    with pytest.raises(ValueError):
        EngineConfig(model="x.gguf", embedding=True, reranking=True)


def test_cli_parses_reranking_flag():
    cfg = build_config(["--model", "reranker.gguf", "--reranking"])
    assert cfg.reranking is True
    assert cfg.embedding is False


def test_models_exclude_default_covers_rerank_naming():
    import re

    pattern = EngineConfig(model="x.gguf").models_exclude
    assert re.search(pattern, "bge-reranker-v2-m3.gguf", re.IGNORECASE)
    assert re.search(pattern, "jina-reranker-v2.gguf", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Resident-model cap: one model at a time unless configured otherwise
# --------------------------------------------------------------------------- #


class _StubEngine:
    """Engine stand-in for registry tests: idle unless told otherwise."""

    def __init__(self, running: int = 0, waiting: int = 0):
        self._stats = {"running": running, "waiting": waiting}
        self.shutdown_calls = 0

    def stats(self):
        return dict(self._stats)

    def shutdown(self):
        self.shutdown_calls += 1


def _registry_with(tmp_path, *names, max_loaded=1):
    for name in names:
        (tmp_path / f"{name}.gguf").write_bytes(b"")
    cfg = EngineConfig(
        model="unused.gguf", models_dir=str(tmp_path), max_loaded_models=max_loaded
    )
    return ModelRegistry(cfg)


def test_registry_evicts_the_least_recently_used_model_to_stay_within_the_cap(tmp_path):
    registry = _registry_with(tmp_path, "gemma4", "gemma2", max_loaded=1)
    resident = _StubEngine()
    registry._engines["gemma4"] = resident
    registry._touched["gemma4"] = 1.0

    # Loading anything else must first make room: one model at a time.
    asyncio.run(registry._evict_for("gemma2"))

    assert resident.shutdown_calls == 1
    assert registry.loaded_names() == []
    # Still servable — the catalog entry stays, it just isn't resident.
    assert set(registry.names()) == {"gemma2", "gemma4"}


def test_registry_never_evicts_a_model_that_is_still_answering(tmp_path):
    registry = _registry_with(tmp_path, "gemma4", "gemma2", max_loaded=1)
    busy = _StubEngine(running=1)
    registry._engines["gemma4"] = busy
    registry._touched["gemma4"] = 1.0

    asyncio.run(registry._evict_for("gemma2"))

    # Memory we can't reclaim right now is better than a dropped request; the
    # cap is exceeded until that engine goes quiet.
    assert busy.shutdown_calls == 0
    assert registry.loaded_names() == ["gemma4"]


def test_registry_evicts_the_oldest_first(tmp_path):
    registry = _registry_with(tmp_path, "a", "b", "c", max_loaded=2)
    old, recent = _StubEngine(), _StubEngine()
    registry._engines["a"] = old
    registry._engines["b"] = recent
    registry._touched.update({"a": 1.0, "b": 2.0})

    asyncio.run(registry._evict_for("c"))

    assert old.shutdown_calls == 1
    assert recent.shutdown_calls == 0
    assert registry.loaded_names() == ["b"]


def test_registry_cap_of_zero_keeps_everything_resident(tmp_path):
    registry = _registry_with(tmp_path, "a", "b", max_loaded=0)
    engine = _StubEngine()
    registry._engines["a"] = engine
    registry._touched["a"] = 1.0

    asyncio.run(registry._evict_for("b"))

    assert engine.shutdown_calls == 0
    assert registry.loaded_names() == ["a"]


# --------------------------------------------------------------------------- #
# Embedding / reranking instances load their model on demand
# --------------------------------------------------------------------------- #


def test_lazy_runner_builds_nothing_until_first_use():
    builds = []

    holder = LazyRunner(lambda: builds.append(1) or "runner")

    assert holder.loaded is False
    assert builds == []
    # Metadata must be answerable without allocating anything.
    assert holder.current is None

    assert asyncio.run(holder.get()) == "runner"
    assert holder.loaded is True
    assert builds == [1]


def test_lazy_runner_builds_once_for_concurrent_first_requests():
    builds = []

    def factory():
        builds.append(1)
        return "runner"

    holder = LazyRunner(factory)

    async def hammer():
        return await asyncio.gather(*(holder.get() for _ in range(5)))

    assert asyncio.run(hammer()) == ["runner"] * 5
    assert builds == [1]


def test_lazy_runner_shutdown_releases_and_allows_a_reload():
    class _Runner:
        def __init__(self):
            self.shutdowns = 0

        def shutdown(self):
            self.shutdowns += 1

    built = []

    def factory():
        r = _Runner()
        built.append(r)
        return r

    holder = LazyRunner(factory)
    first = asyncio.run(holder.get())
    holder.shutdown()

    assert first.shutdowns == 1
    assert holder.loaded is False
    asyncio.run(holder.get())
    assert len(built) == 2
