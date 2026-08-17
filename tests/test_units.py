"""Unit tests for the llama.cpp-independent building blocks."""
from __future__ import annotations

from llomo.chat import chat_stops, format_chatml, format_messages
from llomo.engine.block_manager import BlockManager
from llomo.engine.llm_engine import _find_stop
from llomo.engine.sequence import Sequence, SequenceStatus
from llomo.sampling_params import SamplingParams


# --------------------------------------------------------------------------- #
# SamplingParams
# --------------------------------------------------------------------------- #
def test_sampling_params_from_request_defaults():
    sp = SamplingParams.from_request({}, default_max_tokens=64)
    assert sp.max_tokens == 64
    assert sp.seed == 0xFFFFFFFF
    assert sp.stop == []


def test_sampling_params_normalizes_stop_and_greedy():
    sp = SamplingParams.from_request({"stop": "END", "temperature": 0, "max_tokens": 5})
    assert sp.stop == ["END"]
    assert sp.greedy is True
    assert sp.max_tokens == 5


def test_sampling_params_drops_empty_stops():
    sp = SamplingParams(stop=["", "x", ""])
    assert sp.stop == ["x"]


# --------------------------------------------------------------------------- #
# BlockManager (paged KV bookkeeping)
# --------------------------------------------------------------------------- #
def test_block_manager_allocate_and_free():
    bm = BlockManager(num_blocks=4, block_size=16)
    seq = Sequence("r", [0] * 20, SamplingParams())
    assert bm.blocks_for_tokens(20) == 2
    assert bm.can_allocate(20)
    assert bm.allocate(seq, 20)
    assert bm.num_used_blocks == 2
    assert bm.num_free_blocks == 2
    bm.free(seq)
    assert bm.num_free_blocks == 4
    assert seq.block_ids == []


def test_block_manager_rejects_overcommit_without_mutating():
    bm = BlockManager(num_blocks=2, block_size=16)
    seq = Sequence("r", [0] * 100, SamplingParams())  # needs 7 blocks
    assert not bm.can_allocate(100)
    assert not bm.allocate(seq, 100)
    assert seq.block_ids == []  # untouched on failure
    assert bm.num_free_blocks == 2


def test_block_manager_pin_keeps_blocks_out_of_free_pool():
    bm = BlockManager(num_blocks=4, block_size=16)
    seq = Sequence("r", [0] * 16, SamplingParams())
    bm.allocate(seq, 16)
    pinned = list(seq.block_ids)
    bm.pin(pinned)
    bm.free(seq)  # pinned block must NOT return to the pool
    assert bm.num_free_blocks == 3
    bm.unpin(pinned)
    assert bm.num_free_blocks == 4


def test_block_manager_growth_is_incremental():
    bm = BlockManager(num_blocks=8, block_size=16)
    seq = Sequence("r", [0] * 10, SamplingParams())
    bm.allocate(seq, 10)
    assert len(seq.block_ids) == 1
    bm.allocate(seq, 17)  # crossed a block boundary -> one more block
    assert len(seq.block_ids) == 2


# --------------------------------------------------------------------------- #
# Sequence token accounting
# --------------------------------------------------------------------------- #
def test_sequence_kv_accounting():
    seq = Sequence("r", [1, 2, 3], SamplingParams())
    assert seq.num_uncomputed_tokens() == 3  # whole prompt to prefill
    seq.advance_computed(3)
    assert seq.is_prefill_done
    assert seq.num_uncomputed_tokens() == 0

    seq.append_output_token(9)  # sampled, KV not yet computed
    assert seq.num_uncomputed_tokens() == 1
    assert seq.total_len == 4
    seq.advance_computed(1)
    assert seq.num_uncomputed_tokens() == 0
    assert seq.get_token_id(3) == 9


def test_sequence_status_finished():
    seq = Sequence("r", [1], SamplingParams())
    assert not seq.status.is_finished
    seq.finish(SequenceStatus.FINISHED_LENGTH, "length")
    assert seq.status.is_finished
    assert seq.finish_reason == "length"


# --------------------------------------------------------------------------- #
# Stop-string detection
# --------------------------------------------------------------------------- #
def test_find_stop_returns_earliest():
    assert _find_stop("hello END world STOP", ["STOP", "END"]) == 6
    assert _find_stop("no markers here", ["STOP"]) is None


# --------------------------------------------------------------------------- #
# Chat formatting
# --------------------------------------------------------------------------- #
def test_chatml_format():
    out = format_chatml([{"role": "user", "content": "hi"}])
    assert out == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_format_messages_renders_models_own_jinja_template():
    # A minimal stand-in for Llama 3's real chat_template: proves llomo defers
    # to whatever markers the model itself declares, not a hard-coded family.
    template = (
        "{{ bos_token }}"
        "{% for m in messages %}"
        "<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
    )
    out = format_messages(
        [{"role": "user", "content": "hi"}],
        chat_template=template,
        bos_token="<|begin_of_text|>",
    )
    assert out == (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def test_format_messages_renders_gemma4_style_template():
    # Stand-in for Gemma 4's real template (`<|turn>role\ncontent<turn|>\n`,
    # assistant renamed to "model") — a shape no prior family used.
    template = (
        "{{ bos_token }}"
        "{% for m in messages %}"
        "<|turn>{{ 'model' if m.role == 'assistant' else m.role }}\n{{ m.content }}<turn|>\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|turn>model\n{% endif %}"
    )
    out = format_messages(
        [{"role": "user", "content": "hi"}],
        chat_template=template,
        bos_token="<bos>",
    )
    assert out == "<bos><|turn>user\nhi<turn|>\n<|turn>model\n"


def test_format_messages_falls_back_to_chatml_without_a_template():
    out = format_messages([{"role": "user", "content": "hi"}], chat_template=None)
    assert out == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_format_messages_falls_back_to_chatml_on_malformed_template():
    out = format_messages([{"role": "user", "content": "hi"}], chat_template="{% broken")
    assert out == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_format_messages_uses_architecture_fallback_for_templateless_gemma():
    # Safety net for a Gemma GGUF conversion that ships no tokenizer.chat_template
    # at all (gemma2-2b.gguf / gemma3-1b-it.gguf in this repo do embed the real
    # one, so this path is a fallback for a case that doesn't occur here today).
    out = format_messages(
        [{"role": "user", "content": "hi"}],
        chat_template=None,
        bos_token="<bos>",
        architecture="gemma2",
    )
    assert out == "<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n"


def test_format_messages_ignores_architecture_fallback_when_template_present():
    out = format_messages(
        [{"role": "user", "content": "hi"}],
        chat_template=None,
        architecture="qwen2",
    )
    assert out == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"


def test_chat_stops_adds_architecture_fallback_marker():
    assert chat_stops("<eos>", chat_template=None, architecture="gemma3") == [
        "<|endoftext|>",
        "<eos>",
        "<end_of_turn>",
    ]
    # A model with its own real template needs no architecture guesswork.
    assert chat_stops("<eos>", chat_template="...<|turn>...", architecture="gemma4") == [
        "<|endoftext|>",
        "<eos>",
    ]


def test_chat_stops_uses_the_models_own_eos_string():
    assert chat_stops("<end_of_turn>") == ["<|endoftext|>", "<end_of_turn>"]
    assert chat_stops("") == ["<|endoftext|>"]
    assert chat_stops("<|endoftext|>") == ["<|endoftext|>"]


# Gemma 2's real, official tokenizer.chat_template (verbatim, extracted from
# google/gemma-2-2b-it's GGUF metadata) — it validates its own input and calls
# raise_exception() for shapes it doesn't support. Testing against the actual
# template, not a hand-written stand-in, is what caught the bug this guards:
# every real request carries a system message, and this template rejects one
# outright unless llomo recovers by folding it into the first user turn.
_GEMMA2_REAL_TEMPLATE = (
    "{{ bos_token }}{% if messages[0]['role'] == 'system' %}"
    "{{ raise_exception('System role not supported') }}{% endif %}"
    "{% for message in messages %}"
    "{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}"
    "{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}"
    "{% endif %}"
    "{% if (message['role'] == 'assistant') %}{% set role = 'model' %}"
    "{% else %}{% set role = message['role'] %}{% endif %}"
    "{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"
)


def test_format_messages_renders_gemma2_real_template_without_system():
    out = format_messages(
        [{"role": "user", "content": "hi"}],
        chat_template=_GEMMA2_REAL_TEMPLATE,
        bos_token="<bos>",
    )
    assert out == "<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n"


def test_format_messages_folds_system_role_gemma2_rejects():
    out = format_messages(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "hi"},
        ],
        chat_template=_GEMMA2_REAL_TEMPLATE,
        bos_token="<bos>",
    )
    assert out == (
        "<bos><start_of_turn>user\nYou are terse.\n\nhi<end_of_turn>\n<start_of_turn>model\n"
    )


def test_format_messages_folds_system_only_message_gemma2_rejects():
    out = format_messages(
        [{"role": "system", "content": "You are terse."}],
        chat_template=_GEMMA2_REAL_TEMPLATE,
        bos_token="<bos>",
    )
    assert out == "<bos><start_of_turn>user\nYou are terse.<end_of_turn>\n<start_of_turn>model\n"
