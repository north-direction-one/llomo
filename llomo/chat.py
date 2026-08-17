"""Chat-message formatting — model-agnostic via the model's own chat template.

Every modern GGUF export embeds its exact prompt format as a Jinja2 template in
``tokenizer.chat_template`` metadata — the same template HF's
``apply_chat_template`` renders. Rendering it directly means llomo needs no
per-family knowledge of turn markers (ChatML, Llama 3's header blocks, Gemma's
``<start_of_turn>``/``<|turn>``, or whatever the next release invents) — one
renderer covers all of them for free.

A template can also *reject* the message shape it's given — Gemma 2/3's real
template calls ``raise_exception('System role not supported')`` for a leading
system message, a genuine, documented restriction of that model family, not a
bug. ``format_messages`` retries once with the system content folded into the
first user turn before giving up, which is the standard accommodation for
that class of template validation.

Some GGUF conversions (typically older/hand-quantized ones) ship no template
at all, though — ``general.architecture`` is still always present, so a small,
bounded table of known-architecture defaults (``_ARCHITECTURE_FALLBACKS``)
covers those before finally giving up and using ChatML, which is only
*actually* correct for ChatML-native families (Qwen and friends) but is a
reasonable last-resort guess for anything unrecognized.
"""
from __future__ import annotations

import datetime
import json
from typing import Dict, List, Optional

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

Message = Dict[str, str]


def format_chatml(messages: List[Message], add_generation_prompt: bool = True) -> str:
    parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "") or ""
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


# Real chat template (as a Jinja2 string, so it goes through the exact same
# renderer as an embedded one) for well-known architectures whose GGUF
# metadata omits ``tokenizer.chat_template`` outright. Keyed by
# ``general.architecture`` prefix. Each entry also carries the literal
# end-of-turn text for the `chat_stops` text-leak guard, since it may differ
# from the model's true `eos_token` (Gemma's turn end is `<end_of_turn>`, its
# sequence end is `<eos>` — same split as Llama 3's `<|eot_id|>`/`<|end_of_text|>`).
_GEMMA_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}{% set role = 'model' %}"
    "{% else %}{% set role = message['role'] %}{% endif %}"
    "<start_of_turn>{{ role }}\n{{ message['content'] | trim }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

_ARCHITECTURE_FALLBACKS: Dict[str, tuple[str, str]] = {
    "gemma2": (_GEMMA_TEMPLATE, "<end_of_turn>"),
    "gemma3": (_GEMMA_TEMPLATE, "<end_of_turn>"),
    "gemma3n": (_GEMMA_TEMPLATE, "<end_of_turn>"),
}


def _raise_exception(message: str) -> None:
    raise ValueError(message)


def _strftime_now(fmt: str) -> str:
    return datetime.datetime.now().strftime(fmt)


def _build_environment() -> jinja2.Environment:
    # Sandboxed + the same whitespace/extension settings HF Transformers uses
    # to render chat templates, so templates written against that convention
    # (i.e. nearly all of them) behave identically here.
    env = ImmutableSandboxedEnvironment(
        loader=jinja2.BaseLoader(),
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=[loopcontrols],
    )
    env.filters["tojson"] = lambda value, indent=None: json.dumps(value, indent=indent)
    return env


_ENVIRONMENT = _build_environment()
_COMPILED_CACHE: Dict[str, jinja2.Template] = {}


def _compiled(template: str) -> jinja2.Template:
    compiled = _COMPILED_CACHE.get(template)
    if compiled is None:
        compiled = _ENVIRONMENT.from_string(template)
        _COMPILED_CACHE[template] = compiled
    return compiled


def render_chat_template(
    messages: List[Message],
    template: str,
    *,
    bos_token: str = "",
    eos_token: str = "",
    add_generation_prompt: bool = True,
) -> str:
    """Render a model's own Jinja2 chat template — the model-agnostic path."""
    return _compiled(template).render(
        messages=messages,
        bos_token=bos_token,
        eos_token=eos_token,
        add_generation_prompt=add_generation_prompt,
        tools=None,
        raise_exception=_raise_exception,
        strftime_now=_strftime_now,
    )


def _fallback_template(architecture: Optional[str]) -> Optional[tuple[str, str]]:
    if not architecture:
        return None
    for prefix, entry in _ARCHITECTURE_FALLBACKS.items():
        if architecture.startswith(prefix):
            return entry
    return None


def _fold_system_into_user(messages: List[Message]) -> Optional[List[Message]]:
    """Recovery shape for templates that reject a leading system message.

    Some official templates *validate* their input and call ``raise_exception``
    for shapes they don't support — Gemma 2/3's real template does exactly
    this for a system role (``raise_exception('System role not supported')``):
    a genuine, documented model restriction, not something to special-case by
    architecture. The universal accommodation is to fold the system content
    into the first user turn instead. Returns ``None`` if there's no leading
    system message to fold (nothing to retry with).
    """
    if not messages or messages[0].get("role") != "system":
        return None
    system_content = messages[0].get("content", "") or ""
    rest = messages[1:]
    if rest and rest[0].get("role") == "user":
        merged = dict(rest[0])
        merged["content"] = f"{system_content}\n\n{merged.get('content', '') or ''}"
        return [merged] + rest[1:]
    return [{"role": "user", "content": system_content}] + rest


def format_messages(
    messages: List[Message],
    chat_template: Optional[str] = None,
    add_generation_prompt: bool = True,
    bos_token: str = "",
    eos_token: str = "",
    architecture: Optional[str] = None,
) -> str:
    """Format chat messages into a prompt string.

    Renders the model's own ``chat_template`` (read from GGUF metadata) when
    it has one — correct for any model family without llomo needing to know
    its turn-marker syntax. If the template *rejects* the message shape (via
    its own ``raise_exception`` validation, e.g. Gemma 2/3 refusing a system
    role), retries once with the system message folded into the first user
    turn before giving up. When a model ships no template at all,
    ``architecture`` (also read from GGUF metadata, always present) is checked
    against a small table of known-family defaults before finally falling back
    to ChatML.
    """
    template = chat_template
    if not template:
        fallback = _fallback_template(architecture)
        if fallback:
            template = fallback[0]
    if template:
        try:
            return render_chat_template(
                messages,
                template,
                bos_token=bos_token,
                eos_token=eos_token,
                add_generation_prompt=add_generation_prompt,
            )
        except (jinja2.TemplateError, ValueError):
            folded = _fold_system_into_user(messages)
            if folded is not None:
                try:
                    return render_chat_template(
                        folded,
                        template,
                        bos_token=bos_token,
                        eos_token=eos_token,
                        add_generation_prompt=add_generation_prompt,
                    )
                except (jinja2.TemplateError, ValueError):
                    pass
    return format_chatml(messages, add_generation_prompt)


def chat_stops(
    eos_token: str = "",
    chat_template: Optional[str] = None,
    architecture: Optional[str] = None,
) -> List[str]:
    """End-of-turn markers to stop on.

    The real control token is caught by the engine's EOG check (which already
    covers every stop token an architecture defines, e.g. Llama 3's
    ``<|eot_id|>`` alongside its ``<|end_of_text|>``) — this list only guards
    the failure mode where a (usually small) model emits its turn-end marker
    as *literal text* instead of the control token and keeps generating.
    Uses the model's own ``eos_token`` string by default (model-agnostic); the
    architecture fallback table additionally supplies its own turn-end marker
    when that differs from the true sequence-end token (Gemma's turn end is
    ``<end_of_turn>``, distinct from its ``<eos>``).
    """
    stops = ["<|endoftext|>"]
    if eos_token and eos_token not in stops:
        stops.append(eos_token)
    if not chat_template:
        fallback = _fallback_template(architecture)
        if fallback and fallback[1] not in stops:
            stops.append(fallback[1])
    return stops
