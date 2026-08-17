"""Embedding-mode runner: the llama.cpp path for embedding GGUF models.

A llomo instance started with ``--embedding`` serves ``POST /embed`` instead of
text generation. Embedding models (bge, nomic-embed, e5, …) run one forward
pass per input and read back a pooled sequence embedding — no sampling, no KV
reuse across requests, no scheduler. That makes this runner deliberately much
simpler than :class:`~llomo.engine.model_runner.ModelRunner`: one context, one
sequence lane, one text at a time under a lock.

Follows the same conventions as ``model_runner.py``: bindings are resolved
lazily by trying historical llama-cpp-python symbol names, and this module is
the only place embedding-mode code touches the binding.
"""
from __future__ import annotations

import ctypes
import math
import threading
from typing import Dict, List, Tuple

# Resolved binding entry points, populated on first use (kept separate from
# model_runner's table so either mode can load without the other).
B: Dict[str, object] = {}


def _ensure_bindings() -> None:
    if B:
        return
    try:
        from llama_cpp import llama_cpp as _C
    except Exception as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "llomo requires llama-cpp-python. Install it with start.sh or:\n"
            "    pip install llama-cpp-python\n"
            f"Original import error: {exc}"
        )

    def resolve(*names: str):
        for n in names:
            fn = getattr(_C, n, None)
            if fn is not None:
                return fn
        return None

    B.update(
        backend_init=resolve("llama_backend_init"),
        model_load=resolve("llama_model_load_from_file", "llama_load_model_from_file"),
        model_free=resolve("llama_model_free", "llama_free_model"),
        ctx_new=resolve("llama_init_from_model", "llama_new_context_with_model"),
        ctx_free=resolve("llama_free"),
        model_default_params=resolve("llama_model_default_params"),
        ctx_default_params=resolve("llama_context_default_params"),
        get_vocab=resolve("llama_model_get_vocab"),
        tokenize=resolve("llama_tokenize"),
        n_embd=resolve("llama_model_n_embd", "llama_n_embd"),
        n_ctx_train=resolve("llama_model_n_ctx_train", "llama_n_ctx_train"),
        batch_init=resolve("llama_batch_init"),
        batch_free=resolve("llama_batch_free"),
        decode=resolve("llama_decode"),
        encode=resolve("llama_encode"),
        model_has_encoder=resolve("llama_model_has_encoder"),
        get_embeddings_seq=resolve("llama_get_embeddings_seq"),
        get_embeddings_ith=resolve("llama_get_embeddings_ith"),
        get_memory=resolve("llama_get_memory"),
        mem_clear=resolve("llama_memory_clear"),
        kv_clear=resolve("llama_kv_self_clear", "llama_kv_cache_clear"),
        llama_token=_C.llama_token,
    )


class EmbeddingRunner:
    """Owns one embedding model + context and turns texts into vectors."""

    def __init__(self, config) -> None:
        _ensure_bindings()
        self.config = config
        self._lock = threading.Lock()
        if B["backend_init"] is not None:
            B["backend_init"]()

        mparams = B["model_default_params"]()
        mparams.n_gpu_layers = max(0, config.n_gpu_layers)
        mparams.use_mmap = True
        self.model = B["model_load"](config.model.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"failed to load model: {config.model}")

        # An embedding model has a hard ceiling of its own — the length it was
        # trained on — and feeding it more produces a worse vector, not a
        # longer one. `config.n_ctx` is a *generation* default (16384) that
        # these instances inherit, so honour whichever is smaller. This sizes
        # everything below, and the compute buffer is what it costs: 1232 MiB
        # at 16384 vs 98 MiB at nomic-embed's real 2048, the larger one also
        # measuring slower.
        n_ctx_train = int(B["n_ctx_train"](self.model)) if B["n_ctx_train"] else 0
        self.max_input_tokens = min(config.n_ctx, n_ctx_train or config.n_ctx)

        # Several texts share one forward pass, each on its own lane. The token
        # budget stays one text's worth, so this costs no extra compute buffer
        # over embedding them one at a time — it just stops wasting the pass on
        # short texts.
        self.max_batch_seqs = max(1, config.embed_batch_seqs)

        cparams = B["ctx_default_params"]()
        # No KV is reused between groups (see _clear_memory), so the context
        # only ever needs to hold the one group in flight.
        cparams.n_ctx = self.max_input_tokens
        # Pooled embeddings need every token of a text in a single micro-batch.
        cparams.n_batch = self.max_input_tokens
        if hasattr(cparams, "n_ubatch"):
            cparams.n_ubatch = self.max_input_tokens
        if hasattr(cparams, "n_seq_max"):
            cparams.n_seq_max = self.max_batch_seqs
        if hasattr(cparams, "kv_unified"):
            # The lanes share the context's cells rather than slicing it into
            # max_batch_seqs pieces too small to hold a text. Moot for a BERT
            # encoder (no KV cache at all), but embedding models with a decoder
            # stack do allocate one.
            cparams.kv_unified = True
        cparams.n_threads = config.n_threads
        cparams.n_threads_batch = config.n_threads_batch
        # Embeddings mode: llama.cpp computes (pooled) embeddings instead of
        # logits. Pooling type is left unspecified so the model's own GGUF
        # metadata decides (mean for bge/e5-style encoders).
        cparams.embeddings = True
        self.ctx = B["ctx_new"](self.model, cparams)
        if not self.ctx:
            raise RuntimeError("failed to create llama context")

        self.vocab = B["get_vocab"](self.model) if B["get_vocab"] else self.model
        self.n_embd = int(B["n_embd"](self.model))
        self._batch = B["batch_init"](self.max_input_tokens, 0, self.max_batch_seqs)
        # BERT-family encoders (bge, e5, nomic-embed, …) have no decoder stack;
        # llama_decode() on such a model silently redirects to llama_encode()
        # internally but asserts on the output-row bookkeeping for a batch
        # built the decode way (every token's logits flag set). Call
        # llama_encode() ourselves whenever the model reports an encoder.
        self._use_encode = bool(
            B["model_has_encoder"] and B["encode"] and B["model_has_encoder"](self.model)
        )

    # ------------------------------------------------------------------ #
    def tokenize(self, text: str) -> List[int]:
        data = text.encode("utf-8")
        n_max = len(data) + 16
        buf = (B["llama_token"] * n_max)()
        n = B["tokenize"](self.vocab, data, len(data), buf, n_max, True, True)
        if n < 0:
            n_max = -n
            buf = (B["llama_token"] * n_max)()
            n = B["tokenize"](self.vocab, data, len(data), buf, n_max, True, True)
        return list(buf[:n])

    def embed(self, texts: List[str]) -> Tuple[List[List[float]], int]:
        """Embed each text; returns (L2-normalized vectors, total prompt tokens).

        Serialized under a lock: embedding forward passes are short, and one
        shared context keeps the memory footprint at a single model's worth.
        """
        with self._lock:
            # Tokenize first so grouping can see the real lengths. An empty
            # text never reaches the model — it has no tokens to pool.
            tokenized = [self.tokenize(t)[: self.max_input_tokens] for t in texts]
            total_tokens = sum(len(t) for t in tokenized)

            # A comprehension, not `[[0.0] * n] * len(texts)` — that repeats one
            # list object, so every zero-vector slot would be the same list.
            vectors: List[List[float]] = [[0.0] * self.n_embd for _ in texts]
            pending = [(i, toks) for i, toks in enumerate(tokenized) if toks]
            for group in self._groups(pending):
                for (index, _), vec in zip(group, self._embed_group([t for _, t in group])):
                    vectors[index] = vec
            return vectors, total_tokens

    def _groups(self, pending):
        """Pack texts into forward passes, under both the lane and token caps."""
        group: List = []
        used = 0
        for item in pending:
            n = len(item[1])
            if group and (len(group) >= self.max_batch_seqs or used + n > self.max_input_tokens):
                yield group
                group, used = [], 0
            group.append(item)
            used += n
        if group:
            yield group

    def _embed_group(self, token_lists: List[List[int]]) -> List[List[float]]:
        """One forward pass over several texts, one sequence lane each."""
        self._clear_memory()

        batch = self._batch
        cursor = 0
        for lane, tokens in enumerate(token_lists):
            for pos, token_id in enumerate(tokens):
                batch.token[cursor] = token_id
                # Positions restart per lane: each text is its own sequence.
                batch.pos[cursor] = pos
                batch.n_seq_id[cursor] = 1
                batch.seq_id[cursor][0] = lane
                # Pooled embeddings require outputs for every token.
                batch.logits[cursor] = 1
                cursor += 1
        batch.n_tokens = cursor

        if self._use_encode:
            rc = B["encode"](self.ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_encode failed (rc={rc})")
        else:
            rc = B["decode"](self.ctx, batch)
            if rc != 0:
                raise RuntimeError(f"llama_decode failed (rc={rc})")

        vectors: List[List[float]] = []
        end = 0
        for lane, tokens in enumerate(token_lists):
            end += len(tokens)
            ptr = None
            if B["get_embeddings_seq"] is not None:
                ptr = B["get_embeddings_seq"](self.ctx, lane)
            if not ptr and B["get_embeddings_ith"] is not None:
                # Pooling "none": fall back to this lane's last token.
                ptr = B["get_embeddings_ith"](self.ctx, end - 1)
            if not ptr:
                raise RuntimeError(
                    "no embeddings returned — is this an embedding-capable GGUF model?"
                )
            raw = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
            vec = [float(raw[i]) for i in range(self.n_embd)]
            norm = math.sqrt(sum(v * v for v in vec))
            vectors.append([v / norm for v in vec] if norm > 0 else vec)
        return vectors

    def _clear_memory(self) -> None:
        """Drop any per-sequence state between texts (no reuse across inputs)."""
        if B["mem_clear"] is not None and B["get_memory"] is not None:
            B["mem_clear"](B["get_memory"](self.ctx), True)
        elif B["kv_clear"] is not None:
            B["kv_clear"](self.ctx)

    # ------------------------------------------------------------------ #
    def shutdown(self) -> None:
        for obj, fn in ((self._batch, "batch_free"), (self.ctx, "ctx_free"), (self.model, "model_free")):
            try:
                if obj and B.get(fn) is not None:
                    B[fn](obj)
            except Exception:
                pass
