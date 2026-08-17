"""A llama.cpp-free stand-in for :class:`ModelRunner`.

It implements exactly the surface the scheduler and engine use, so we can unit
test continuous batching, admission, prefix caching and the step loop without a
real model. Sampling is scripted: each sequence emits ``script`` tokens and then
the end-of-generation token.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class FakeRunner:
    def __init__(self, script: Optional[List[int]] = None, eog_token: int = 0) -> None:
        self.eog_token = eog_token
        self.script = script if script is not None else [101, 102, 103]
        self.cursor: Dict[int, int] = {}
        self.chat_template: Optional[str] = None

        self.kv_removed: List[Tuple[int, int, int]] = []
        self.kv_copied: List[Tuple[int, int, int, int]] = []
        self.decoded_batches: List[List[Tuple[int, int, int, bool]]] = []
        self.samplers: Dict[int, object] = {}

        # Speculative-decoding surface: ``verify_argmax`` returns the next
        # ``argmax_script`` token at batch index 0 (one per step), and a fixed
        # non-matching ``reject_token`` elsewhere. Empty script -> EOG.
        self.argmax_script: List[int] = []
        self.reject_token: int = 777
        self._vcursor = 0

    # --- tokenization ---
    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = True) -> List[int]:
        toks = [(abs(hash(w)) % 900) + 100 for w in text.split()]
        return toks or [100]

    def detokenize(self, tokens, special: bool = False) -> str:
        return "".join(chr(97 + (t % 26)) for t in tokens)

    def is_eog(self, token: int) -> bool:
        return token == self.eog_token

    # --- KV ops ---
    def kv_remove(self, seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.kv_removed.append((seq_id, p0, p1))

    def kv_copy(self, src: int, dst: int, p0: int = 0, p1: int = -1) -> None:
        self.kv_copied.append((src, dst, p0, p1))

    # --- decode / sample ---
    def decode(self, items: List[Tuple[int, int, int, bool]]) -> Dict[int, int]:
        self.decoded_batches.append(list(items))
        idx: Dict[int, int] = {}
        for i, (seq_id, _tok, _pos, want) in enumerate(items):
            if want:
                idx[seq_id] = i
        return idx

    def create_sampler(self, seq_uid: int, params) -> None:
        self.samplers[seq_uid] = params

    def free_sampler(self, seq_uid: int) -> None:
        self.samplers.pop(seq_uid, None)

    def sample(self, seq_uid: int, batch_index: int) -> int:
        c = self.cursor.get(seq_uid, 0)
        self.cursor[seq_uid] = c + 1
        if c >= len(self.script):
            return self.eog_token
        return self.script[c]

    def verify_argmax(self, batch_index: int) -> int:
        if batch_index != 0:
            return self.reject_token
        c = self._vcursor
        self._vcursor += 1
        if c >= len(self.argmax_script):
            return self.eog_token
        return self.argmax_script[c]
