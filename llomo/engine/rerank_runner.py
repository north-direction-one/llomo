"""Reranking-mode runner: the llama.cpp rank-pooling path for cross-encoder GGUF models.

A llomo instance started with ``--reranking`` serves ``POST /rerank`` instead of
text generation or embeddings. Cross-encoder rerankers (bge-reranker,
jina-reranker-bert, …) score a *(query, document)* pair with one forward pass
over the concatenated sequence — unlike embedding models, which encode query
and document independently and compare vectors afterwards, a cross-encoder
sees both texts together and reads a single relevance score off the model's
classifier head. That's ``LLAMA_POOLING_TYPE_RANK``: ``llama_get_embeddings_seq``
then returns ``float[n_cls_out]`` (the pair's score) instead of ``float[n_embd]``
(a pooled vector) — confirmed against the installed llama-cpp-python's own
docstring for that pooling type.

Structurally a sibling of ``embedding_runner.py`` (one context, one sequence
lane, one pair at a time under a lock) and follows the same binding-resolution
convention: symbols are looked up lazily by trying historical
llama-cpp-python names, and this module is the only place reranking-mode code
touches the binding.
"""
from __future__ import annotations

import ctypes
import math
import threading
from typing import Dict, List, Tuple

# Mirrors llama_cpp.llama_cpp.LLAMA_POOLING_TYPE_RANK (a stable C enum value,
# not expected to change across llama.cpp releases) — hardcoded rather than
# imported so this module's binding surface stays limited to what
# ``resolve()`` below looks up, same as embedding_runner.py.
LLAMA_POOLING_TYPE_RANK = 4

# Resolved binding entry points, populated on first use (kept separate from
# model_runner's and embedding_runner's tables so any mode can load without
# the others).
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
        n_cls_out=resolve("llama_model_n_cls_out"),
        n_ctx_train=resolve("llama_model_n_ctx_train", "llama_n_ctx_train"),
        vocab_bos=resolve("llama_vocab_bos"),
        vocab_sep=resolve("llama_vocab_sep"),
        batch_init=resolve("llama_batch_init"),
        batch_free=resolve("llama_batch_free"),
        decode=resolve("llama_decode"),
        encode=resolve("llama_encode"),
        model_has_encoder=resolve("llama_model_has_encoder"),
        get_embeddings_seq=resolve("llama_get_embeddings_seq"),
        get_memory=resolve("llama_get_memory"),
        mem_clear=resolve("llama_memory_clear"),
        kv_clear=resolve("llama_kv_self_clear", "llama_kv_cache_clear"),
        llama_token=_C.llama_token,
    )


class RerankRunner:
    """Owns one cross-encoder model + context and scores (query, document) pairs."""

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

        # A cross-encoder has a trained ceiling of its own, and a (query,
        # document) pair longer than it scores worse, not deeper.
        # `config.n_ctx` is a *generation* default (16384) that reranking
        # instances inherit, so honour whichever is smaller — the compute
        # buffer is what it costs (960 MiB at 16384 vs 14.5 MiB at 512, the
        # larger one also measuring slower per document).
        n_ctx_train = int(B["n_ctx_train"](self.model)) if B["n_ctx_train"] else 0
        self.max_input_tokens = min(config.n_ctx, n_ctx_train or config.n_ctx)

        # Several pairs share one forward pass, each on its own lane — a rerank
        # request is inherently a batch (one query against N documents), and
        # scoring them one llama_decode at a time left the CPU running a queue
        # of small matmuls instead of one large one.
        self.max_batch_seqs = max(1, config.embed_batch_seqs)

        cparams = B["ctx_default_params"]()
        # No KV is reused between groups (see _clear_memory), so the context
        # only ever needs to hold the one group in flight.
        cparams.n_ctx = self.max_input_tokens
        # Pooled rank output needs every token of a pair in a single micro-batch.
        cparams.n_batch = self.max_input_tokens
        if hasattr(cparams, "n_ubatch"):
            cparams.n_ubatch = self.max_input_tokens
        if hasattr(cparams, "n_seq_max"):
            cparams.n_seq_max = self.max_batch_seqs
        if hasattr(cparams, "kv_unified"):
            # Lanes share the context's cells instead of slicing it into pieces
            # too small to hold a pair (see embedding_runner for the same note).
            cparams.kv_unified = True
        cparams.n_threads = config.n_threads
        cparams.n_threads_batch = config.n_threads_batch
        # Reranking mode: attach the model's classification head to the graph
        # instead of pooling to a plain embedding vector. Unlike embedding_runner
        # (pooling type left to GGUF metadata), this is forced explicitly —
        # rank pooling is never the "natural" default for a converted GGUF.
        cparams.embeddings = True
        cparams.pooling_type = LLAMA_POOLING_TYPE_RANK
        self.ctx = B["ctx_new"](self.model, cparams)
        if not self.ctx:
            raise RuntimeError("failed to create llama context")

        self.vocab = B["get_vocab"](self.model) if B["get_vocab"] else self.model
        n_cls_out = int(B["n_cls_out"](self.model)) if B["n_cls_out"] else 1
        self.n_cls_out = n_cls_out or 1
        if self.n_cls_out != 1:
            raise RuntimeError(
                f"reranker model reports {self.n_cls_out} classifier outputs — "
                "llomo's /rerank only supports single-score cross-encoders"
            )
        # CLS is equivalent to BOS for these models (llama.cpp's own
        # llama_vocab_cls docstring); use BOS directly since llama_vocab_cls is
        # deprecated in current llama-cpp-python.
        self.bos = int(B["vocab_bos"](self.vocab)) if B["vocab_bos"] else -1
        self.sep = int(B["vocab_sep"](self.vocab)) if B["vocab_sep"] else -1
        if self.sep < 0:
            raise RuntimeError(
                "model has no SEP token — is this a cross-encoder reranker GGUF "
                "(bge-reranker, jina-reranker-bert, …), not a causal LM?"
            )
        self._batch = B["batch_init"](self.max_input_tokens, 0, self.max_batch_seqs)
        # BERT-family cross-encoders have no decoder stack; same llama_decode
        # vs llama_encode split as embedding_runner (see its comment) applies
        # here too.
        self._use_encode = bool(
            B["model_has_encoder"] and B["encode"] and B["model_has_encoder"](self.model)
        )

    # ------------------------------------------------------------------ #
    def tokenize(self, text: str) -> List[int]:
        data = text.encode("utf-8")
        n_max = len(data) + 16
        buf = (B["llama_token"] * n_max)()
        # No special-token handling here: BOS/SEP are placed explicitly by
        # _build_pair, and parse_special=False stops a crawled chunk's literal
        # "[SEP]"/"<s>" text from being read as a real control token (this
        # content is untrusted third-party site text — same defense-in-depth
        # stance retrieval.service.ts takes before it reaches the chat model).
        n = B["tokenize"](self.vocab, data, len(data), buf, n_max, False, False)
        if n < 0:
            n_max = -n
            buf = (B["llama_token"] * n_max)()
            n = B["tokenize"](self.vocab, data, len(data), buf, n_max, False, False)
        return list(buf[:n])

    def score(self, query: str, documents: List[str]) -> Tuple[List[float], int]:
        """Score each document against the query.

        Returns (scores, total prompt tokens). Scores are the model's raw
        classifier-head logit squashed through a sigmoid so callers get a
        bounded, comparable [0, 1] relevance number instead of an unbounded
        logit that isn't comparable across pairs of different lengths — the
        convention bge-reranker's own reference scoring (and Cohere/Jina's
        rerank APIs) use.

        Serialized under a lock: one shared context, same reasoning as
        EmbeddingRunner.embed.
        """
        with self._lock:
            query_tokens = self.tokenize(query)[: max(0, self.max_input_tokens - 3)]
            pairs = [
                self._build_pair(query_tokens, self.tokenize(document))
                for document in documents
            ]
            total_tokens = sum(len(p) for p in pairs)
            scores: List[float] = []
            for group in self._groups(pairs):
                scores.extend(self._score_group(group))
            return scores, total_tokens

    def _groups(self, pairs: List[List[int]]):
        """Pack pairs into forward passes, under both the lane and token caps."""
        group: List[List[int]] = []
        used = 0
        for pair in pairs:
            if group and (
                len(group) >= self.max_batch_seqs
                or used + len(pair) > self.max_input_tokens
            ):
                yield group
                group, used = [], 0
            group.append(pair)
            used += len(pair)
        if group:
            yield group

    def _build_pair(self, query_tokens: List[int], doc_tokens: List[int]) -> List[int]:
        # [BOS] query [SEP] document [SEP] — the standard BERT cross-encoder
        # pair layout. Truncate the document, not the query: the query is
        # usually short and carries the whole intent, so losing the tail of a
        # long chunk is the smaller loss.
        budget = self.max_input_tokens - len(query_tokens) - 3  # BOS + 2×SEP
        doc_tokens = doc_tokens[: max(0, budget)]
        pair = list(query_tokens) + [self.sep] + doc_tokens + [self.sep]
        if self.bos >= 0:
            pair = [self.bos] + pair
        return pair[: self.max_input_tokens]

    def _score_group(self, pairs: List[List[int]]) -> List[float]:
        """One forward pass over several pairs, one sequence lane each."""
        self._clear_memory()

        batch = self._batch
        cursor = 0
        for lane, tokens in enumerate(pairs):
            for pos, token_id in enumerate(tokens):
                batch.token[cursor] = token_id
                # Positions restart per lane: each pair is its own sequence.
                batch.pos[cursor] = pos
                batch.n_seq_id[cursor] = 1
                batch.seq_id[cursor][0] = lane
                # Pooled rank output requires outputs for every token.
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

        scores: List[float] = []
        for lane in range(len(pairs)):
            ptr = B["get_embeddings_seq"](self.ctx, lane)
            if not ptr:
                raise RuntimeError(
                    "no rank output returned — is this a reranking-capable GGUF model?"
                )
            raw = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_float))
            scores.append(1.0 / (1.0 + math.exp(-float(raw[0]))))
        return scores

    def _clear_memory(self) -> None:
        """Drop any per-sequence state between pairs (no reuse across inputs)."""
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
