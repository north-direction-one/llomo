"""Sampling parameters for a single generation request."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union


@dataclass
class SamplingParams:
    """Mirrors the knobs llama.cpp's sampler chain understands.

    Kept deliberately small — these are the parameters that actually change the
    output distribution. Everything else (logit bias, grammars, …) can be layered
    on later without touching the scheduler.
    """

    max_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    repeat_last_n: int = 64
    seed: int = 0xFFFFFFFF  # LLAMA_DEFAULT_SEED -> non-deterministic
    stop: List[str] = field(default_factory=list)
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.stop, str):
            self.stop = [self.stop]
        self.stop = [s for s in (self.stop or []) if s]
        self.max_tokens = max(1, int(self.max_tokens))
        self.temperature = max(0.0, float(self.temperature))

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0

    @classmethod
    def from_request(cls, data: dict, default_max_tokens: int = 128) -> "SamplingParams":
        """Build from a parsed request body, tolerating missing fields."""
        stop: Union[str, List[str], None] = data.get("stop")
        max_tokens = data.get("max_tokens")
        if max_tokens is None:
            max_tokens = default_max_tokens
        return cls(
            max_tokens=int(max_tokens),
            temperature=float(data.get("temperature", 0.8)),
            top_p=float(data.get("top_p", 0.95)),
            top_k=int(data.get("top_k", 40)),
            min_p=float(data.get("min_p", 0.05)),
            repeat_penalty=float(data.get("repeat_penalty", 1.1)),
            seed=int(data["seed"]) if data.get("seed") is not None else 0xFFFFFFFF,
            stop=stop or [],
            ignore_eos=bool(data.get("ignore_eos", False)),
        )
