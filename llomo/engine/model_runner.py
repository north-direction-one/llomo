"""The only module that talks to llama.cpp directly.

Everything binding-specific lives here so the rest of the engine deals in plain
Python. The runner owns:

  * the model and a single *multi-sequence* context (``n_seq_max`` lanes), which
    is what makes continuous batching possible — many sequences share one
    context and one ``llama_decode`` call;
  * tokenization / detokenization;
  * per-sequence sampler chains (so repetition penalty etc. track each
    sequence's own history);
  * KV-cache sequence operations used by prefix caching (``seq_cp``) and eviction
    (``seq_rm``).

``llama-cpp-python`` has renamed a number of these symbols over time, so we
resolve every entry point by trying a list of historical names. The binding is
imported lazily (only when a real ModelRunner is constructed) so the rest of the
engine — and its tests — import fine without llama.cpp installed.
"""
from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Sequence as Seq, Tuple

# Resolved binding entry points, populated on first use by ``_ensure_bindings``.
B: Dict[str, object] = {}
C = None  # the raw ctypes module (llama_cpp.llama_cpp)

# ggml tensor type enum values (stable across llama.cpp versions). Used to set
# the KV-cache dtype for quantization. See ggml.h ``enum ggml_type``.
GGML_TYPES: Dict[str, int] = {
    "f32": 0,
    "f16": 1,
    "q4_0": 2,
    "q4_1": 3,
    "q5_0": 6,
    "q5_1": 7,
    "q8_0": 8,
}


def ggml_type(name: str) -> int:
    try:
        return GGML_TYPES[name.lower()]
    except KeyError:
        raise RuntimeError(
            f"unknown kv cache type {name!r}; valid: {', '.join(GGML_TYPES)}"
        )


def _ensure_bindings() -> None:
    global C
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
    C = _C

    def resolve(*names: str):
        for n in names:
            fn = getattr(_C, n, None)
            if fn is not None:
                return fn
        return None

    B.update(
        backend_init=resolve("llama_backend_init"),
        supports_gpu_offload=resolve("llama_supports_gpu_offload"),
        model_load=resolve("llama_model_load_from_file", "llama_load_model_from_file"),
        model_free=resolve("llama_model_free", "llama_free_model"),
        ctx_new=resolve("llama_init_from_model", "llama_new_context_with_model"),
        ctx_free=resolve("llama_free"),
        model_default_params=resolve("llama_model_default_params"),
        ctx_default_params=resolve("llama_context_default_params"),
        get_vocab=resolve("llama_model_get_vocab"),
        n_vocab=resolve("llama_vocab_n_tokens", "llama_n_vocab"),
        tokenize=resolve("llama_tokenize"),
        token_to_piece=resolve("llama_token_to_piece"),
        token_eos=resolve("llama_vocab_eos", "llama_token_eos"),
        token_bos=resolve("llama_vocab_bos", "llama_token_bos"),
        is_eog=resolve("llama_vocab_is_eog", "llama_token_is_eog"),
        batch_init=resolve("llama_batch_init"),
        batch_free=resolve("llama_batch_free"),
        decode=resolve("llama_decode"),
        get_logits_ith=resolve("llama_get_logits_ith"),
        get_memory=resolve("llama_get_memory"),
        mem_seq_rm=resolve("llama_memory_seq_rm"),
        mem_seq_cp=resolve("llama_memory_seq_cp"),
        kv_seq_rm=resolve("llama_kv_self_seq_rm", "llama_kv_cache_seq_rm"),
        kv_seq_cp=resolve("llama_kv_self_seq_cp", "llama_kv_cache_seq_cp"),
        adapter_lora_init=resolve("llama_adapter_lora_init", "llama_lora_adapter_init"),
        set_adapter_lora=resolve("llama_set_adapter_lora", "llama_lora_adapter_set"),
        sampler_chain_default=resolve("llama_sampler_chain_default_params"),
        sampler_chain_init=resolve("llama_sampler_chain_init"),
        sampler_chain_add=resolve("llama_sampler_chain_add"),
        sampler_free=resolve("llama_sampler_free"),
        sampler_sample=resolve("llama_sampler_sample"),
        s_greedy=resolve("llama_sampler_init_greedy"),
        s_dist=resolve("llama_sampler_init_dist"),
        s_top_k=resolve("llama_sampler_init_top_k"),
        s_top_p=resolve("llama_sampler_init_top_p"),
        s_min_p=resolve("llama_sampler_init_min_p"),
        s_temp=resolve("llama_sampler_init_temp"),
        s_penalties=resolve("llama_sampler_init_penalties"),
        meta_val_str=resolve("llama_model_meta_val_str"),
        llama_token=_C.llama_token,
    )


class ModelRunner:
    def __init__(self, config) -> None:
        _ensure_bindings()
        self.config = config
        if B["backend_init"] is not None:
            B["backend_init"]()

        # --- load model (CPU / partial-GPU / full-GPU / multi-GPU) ---
        mparams = B["model_default_params"]()
        self.n_gpu_layers = self._resolve_gpu_layers(config.n_gpu_layers)
        mparams.n_gpu_layers = self.n_gpu_layers
        self._configure_gpu(mparams)
        mparams.use_mmap = True
        self.model = B["model_load"](config.model.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"failed to load model: {config.model}")

        # Read from the model, not the context, so it is available to size the
        # context below (`swa_full`).
        self.architecture = self._meta("general.architecture", bufsize=256)
        self.is_swa = self._detect_swa()

        # --- create the shared multi-sequence context ---
        cparams = B["ctx_default_params"]()
        cparams.n_ctx = config.n_ctx
        cparams.n_batch = config.max_num_batched_tokens
        if hasattr(cparams, "n_ubatch"):
            # Deliberately *not* the batch budget: the compute buffer is sized
            # by the micro-batch alone, and the useful value differs per device
            # (see EngineConfig.n_ubatch). Note this is generation-only —
            # embedding/reranking need a whole text in one micro-batch and set
            # their own.
            cparams.n_ubatch = config.n_ubatch
        if hasattr(cparams, "n_seq_max"):
            cparams.n_seq_max = config.max_num_seqs
        # One shared KV pool rather than n_seq_max fixed slices (EngineConfig).
        # Recorded as an attribute because the rest of the engine has to know
        # which layout it actually got: an older binding without the flag still
        # slices, and then a request may not exceed n_ctx // max_num_seqs.
        self.kv_unified = bool(config.kv_unified and hasattr(cparams, "kv_unified"))
        if hasattr(cparams, "kv_unified"):
            cparams.kv_unified = config.kv_unified
        # llama.cpp's `n_threads` is the decode count, `n_threads_batch` the
        # prompt-processing one. They have different optima (EngineConfig).
        cparams.n_threads = config.n_threads_decode or config.n_threads
        cparams.n_threads_batch = config.n_threads_batch
        # KV-cache quantization: shrink the per-token KV footprint so more
        # sequences fit in RAM and bandwidth-bound decode gets faster (Feature 4).
        if hasattr(cparams, "type_k"):
            cparams.type_k = ggml_type(config.kv_cache_type_k)
        if hasattr(cparams, "type_v"):
            cparams.type_v = ggml_type(config.kv_cache_type_v)
        self._apply_flash_attn(cparams, config.flash_attn)
        # A sliding-window model keeps only a window of KV for its SWA layers,
        # so a prefix reused from further back than that window has had its KV
        # discarded and the reuse is not equivalent to recomputing (measured: a
        # 3-turn conversation on gemma3-1b diverged by a token). `swa_full`
        # keeps those layers' KV whole, which is what makes prefix reuse exact
        # — at the cost of a larger KV cache, so it is only turned on when
        # something actually reuses KV.
        self.swa_full = (
            config.swa_full
            if config.swa_full is not None
            else (config.enable_prefix_caching and self.is_swa)
        )
        if hasattr(cparams, "swa_full"):
            cparams.swa_full = self.swa_full
        if self.swa_full and config.swa_full is None:
            print(
                "[llomo] prefix caching on a sliding-window model: enabling "
                "swa_full so reused prefixes longer than the window still "
                "decode. This grows the KV cache and shifts logits slightly, "
                "so outputs can differ from a run without it "
                "(LLOMO_SWA_FULL=0 to refuse, at the cost of decode failures "
                "on long shared prefixes)."
            )
        self.ctx = B["ctx_new"](self.model, cparams)
        if not self.ctx:
            raise RuntimeError("failed to create llama context")

        self._apply_lora()

        self.vocab = B["get_vocab"](self.model) if B["get_vocab"] else self.model
        self.n_vocab = B["n_vocab"](self.vocab)
        self.eos_token = B["token_eos"](self.vocab)
        self.bos_token = B["token_bos"](self.vocab) if B["token_bos"] else -1
        # Literal spellings of the model's own special tokens, for chat-template
        # rendering (`{{ bos_token }}` / `{{ eos_token }}`) and the text-leak
        # stop guard in `chat.chat_stops` — read once here so nothing downstream
        # has to know any model family's marker syntax.
        self.eos_token_str = self._token_str(self.eos_token)
        self.bos_token_str = self._token_str(self.bos_token)

        # Preallocate one batch sized to the token budget; reused every step.
        self._batch = B["batch_init"](config.max_num_batched_tokens, 0, 1)

        self._samplers: Dict[int, object] = {}
        # A single greedy sampler reused for speculative verification: it returns
        # the argmax token at any batch index without scanning the vocab.
        self._greedy: Optional[object] = None
        if B["s_greedy"] is not None:
            chain = B["sampler_chain_init"](B["sampler_chain_default"]())
            B["sampler_chain_add"](chain, B["s_greedy"]())
            self._greedy = chain
        self.chat_template = self._read_chat_template()

        # Whether prefix caching's partial `kv_copy()` is safe here.
        #
        # The real predicate is the KV layout, not the model. On llama.cpp's
        # sliced cache each seq_id owns its own stream, so copying between two
        # of them means moving whole buffers and a partial range asserts
        # ("GGML_ASSERT(is_full && \"seq_cp() is only supported for full KV
        # buffers\")", llama-kv-cache.cpp) -- aborting the process, not raising.
        # Every range `PrefixCache.match()` produces is partial, so that is
        # fatal for the feature. Under a unified cache all sequences share one
        # stream and the copy is bookkeeping over cells, which is both safe and
        # nearly free; verified against a real build, including on a
        # sliding-window (iSWA) model, where the sliced layout aborts.
        self.supports_prefix_copy = self.kv_unified

    # ------------------------------------------------------------------ #
    # GPU offload (CPU -> weak GPU -> high-end / multi-GPU)
    # ------------------------------------------------------------------ #
    def _gpu_supported(self) -> bool:
        fn = B.get("supports_gpu_offload")
        try:
            return bool(fn()) if fn is not None else False
        except Exception:  # pragma: no cover - defensive
            return False

    def _resolve_gpu_layers(self, requested: int) -> int:
        """Turn the configured offload request into a concrete layer count.

        ``-1`` (auto/all) offloads everything when a GPU backend is present, else
        falls back to CPU. A positive request is honored but warned about if the
        installed llama.cpp has no GPU backend (the layers silently stay on CPU).
        """
        supported = self._gpu_supported()
        if requested == -1:  # auto / all
            if supported:
                return 1_000_000  # >= any model's layer count -> offload all
            print("[llomo] no GPU backend in llama-cpp-python; running on CPU")
            return 0
        if requested > 0 and not supported:
            print(
                "[llomo] warning: n_gpu_layers requested but llama-cpp-python has "
                "no GPU backend; layers will stay on CPU. Reinstall with a "
                "CUDA/Metal build (see start.sh / README)."
            )
        return requested

    def _configure_gpu(self, mparams) -> None:
        if self.n_gpu_layers == 0:
            return  # pure CPU: leave multi-GPU knobs at defaults
        if hasattr(mparams, "main_gpu"):
            mparams.main_gpu = self.config.main_gpu
        split_modes = {"none": 0, "layer": 1, "row": 2}
        if self.config.split_mode and hasattr(mparams, "split_mode"):
            mparams.split_mode = split_modes.get(self.config.split_mode.lower(), 1)
        if self.config.tensor_split and hasattr(mparams, "tensor_split"):
            n = len(self.config.tensor_split)
            # Keep a reference so the buffer outlives the model_load call.
            self._tensor_split_buf = (ctypes.c_float * n)(*self.config.tensor_split)
            mparams.tensor_split = ctypes.cast(
                self._tensor_split_buf, ctypes.POINTER(ctypes.c_float)
            )

    # ------------------------------------------------------------------ #
    # Context tuning helpers
    # ------------------------------------------------------------------ #
    def _apply_flash_attn(self, cparams, enabled: bool) -> None:
        """Enable flash attention, tolerating the bool/enum binding split.

        Older llama.cpp exposes ``cparams.flash_attn`` (bool); newer builds use
        ``flash_attn_type`` (0=auto, 1=disabled, 2=enabled).
        """
        if hasattr(cparams, "flash_attn"):
            cparams.flash_attn = enabled
        elif hasattr(cparams, "flash_attn_type") and enabled:
            cparams.flash_attn_type = 2

    def _apply_lora(self) -> None:
        if not self.config.lora:
            return
        init = B["adapter_lora_init"]
        setf = B["set_adapter_lora"]
        if init is None or setf is None:
            raise RuntimeError("this llama-cpp-python build has no LoRA adapter API")
        adapter = init(self.model, self.config.lora.encode("utf-8"))
        if not adapter:
            raise RuntimeError(f"failed to load LoRA adapter: {self.config.lora}")
        self._lora_adapter = adapter
        setf(self.ctx, adapter, self.config.lora_scale)

    # ------------------------------------------------------------------ #
    # Tokenization
    # ------------------------------------------------------------------ #
    def tokenize(self, text: str, add_special: bool = True, parse_special: bool = True) -> List[int]:
        data = text.encode("utf-8")
        n_max = len(data) + 16
        TokArr = B["llama_token"] * n_max
        buf = TokArr()
        n = B["tokenize"](self.vocab, data, len(data), buf, n_max, add_special, parse_special)
        if n < 0:
            n_max = -n
            buf = (B["llama_token"] * n_max)()
            n = B["tokenize"](self.vocab, data, len(data), buf, n_max, add_special, parse_special)
        return list(buf[:n])

    def piece(self, token: int, special: bool = False) -> bytes:
        buf = (ctypes.c_char * 64)()
        n = B["token_to_piece"](self.vocab, token, buf, len(buf), 0, special)
        if n < 0:
            buf = (ctypes.c_char * (-n))()
            n = B["token_to_piece"](self.vocab, token, buf, len(buf), 0, special)
        return bytes(buf[:n])

    def detokenize(self, tokens: Seq[int], special: bool = False) -> str:
        raw = b"".join(self.piece(t, special) for t in tokens)
        return raw.decode("utf-8", errors="replace")

    def _token_str(self, token: int) -> str:
        """Literal text of a special token (e.g. eos/bos), or "" if unavailable."""
        if token is None or token < 0:
            return ""
        return self.piece(token, special=True).decode("utf-8", errors="replace")

    def is_eog(self, token: int) -> bool:
        if B["is_eog"] is not None:
            return bool(B["is_eog"](self.vocab, token))
        return token == self.eos_token

    # ------------------------------------------------------------------ #
    # KV-cache sequence operations
    # ------------------------------------------------------------------ #
    def kv_remove(self, seq_id: int, p0: int = -1, p1: int = -1) -> None:
        if B["mem_seq_rm"] is not None and B["get_memory"] is not None:
            B["mem_seq_rm"](B["get_memory"](self.ctx), seq_id, p0, p1)
        elif B["kv_seq_rm"] is not None:
            B["kv_seq_rm"](self.ctx, seq_id, p0, p1)

    def kv_copy(self, src: int, dst: int, p0: int = 0, p1: int = -1) -> None:
        """Copy KV positions [p0, p1) from ``src`` lane into ``dst`` lane.

        The primitive that makes prefix caching cheap: a shared prompt prefix is
        computed once and copied into each new sequence's lane.
        """
        if B["mem_seq_cp"] is not None and B["get_memory"] is not None:
            B["mem_seq_cp"](B["get_memory"](self.ctx), src, dst, p0, p1)
        elif B["kv_seq_cp"] is not None:
            B["kv_seq_cp"](self.ctx, src, dst, p0, p1)

    # ------------------------------------------------------------------ #
    # Batched decode (the heart of continuous batching)
    # ------------------------------------------------------------------ #
    def decode(self, items: List[Tuple[int, int, int, bool]]) -> Dict[int, int]:
        """Run one fused ``llama_decode`` over tokens from many sequences.

        ``items`` is a flat list of ``(seq_id, token_id, position, want_logits)``.
        Tokens from different sequences are packed into a single batch — that is
        what lets one CPU pass serve every in-flight request at once. Returns a
        map ``seq_id -> batch_index`` for the entries that requested logits.
        """
        batch = self._batch
        logit_index: Dict[int, int] = {}
        for i, (seq_id, token_id, pos, want_logits) in enumerate(items):
            batch.token[i] = token_id
            batch.pos[i] = pos
            batch.n_seq_id[i] = 1
            batch.seq_id[i][0] = seq_id
            batch.logits[i] = 1 if want_logits else 0
            if want_logits:
                logit_index[seq_id] = i
        batch.n_tokens = len(items)

        rc = B["decode"](self.ctx, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode failed (rc={rc})")
        return logit_index

    # ------------------------------------------------------------------ #
    # Sampling
    # ------------------------------------------------------------------ #
    def create_sampler(self, seq_uid: int, params) -> None:
        chain = B["sampler_chain_init"](B["sampler_chain_default"]())

        if B["s_penalties"] is not None:
            try:
                pen = B["s_penalties"](params.repeat_last_n, params.repeat_penalty, 0.0, 0.0)
                B["sampler_chain_add"](chain, pen)
            except (ctypes.ArgumentError, TypeError):
                pass

        if params.greedy:
            B["sampler_chain_add"](chain, B["s_greedy"]())
        else:
            if B["s_top_k"] is not None and params.top_k > 0:
                B["sampler_chain_add"](chain, B["s_top_k"](params.top_k))
            if B["s_top_p"] is not None:
                B["sampler_chain_add"](chain, B["s_top_p"](params.top_p, 1))
            if B["s_min_p"] is not None and params.min_p > 0:
                B["sampler_chain_add"](chain, B["s_min_p"](params.min_p, 1))
            if B["s_temp"] is not None:
                B["sampler_chain_add"](chain, B["s_temp"](params.temperature))
            B["sampler_chain_add"](chain, B["s_dist"](params.seed))

        self._samplers[seq_uid] = chain

    def sample(self, seq_uid: int, batch_index: int) -> int:
        return int(B["sampler_sample"](self._samplers[seq_uid], self.ctx, batch_index))

    def verify_argmax(self, batch_index: int) -> int:
        """Greedy (argmax) token at ``batch_index`` — used to verify drafts.

        Speculative decoding accepts a drafted token only when it equals what the
        target model would have produced greedily at that position.
        """
        if self._greedy is None:
            raise RuntimeError("greedy sampler unavailable for speculative verify")
        return int(B["sampler_sample"](self._greedy, self.ctx, batch_index))

    def free_sampler(self, seq_uid: int) -> None:
        chain = self._samplers.pop(seq_uid, None)
        if chain is not None and B["sampler_free"] is not None:
            B["sampler_free"](chain)

    # ------------------------------------------------------------------ #
    # Model metadata
    # ------------------------------------------------------------------ #
    def _meta(self, key: str, bufsize: int = 16384) -> Optional[str]:
        """Reads a GGUF metadata string value.

        llama.cpp's ``meta_val_str`` follows ``snprintf`` semantics: the
        return value is the value's *actual* length, even when it exceeds the
        buffer (the buffer then just holds a silent truncation). A model's
        `tokenizer.chat_template` in particular can comfortably exceed the
        default 16KiB once it encodes native tool-calling syntax — a
        truncated template is invalid Jinja2, which upstream `format_messages`
        quietly falls back on to a generic (and for most model families,
        wrong) ChatML rendering when it fails to parse. So: retry once with a
        buffer sized to the real length rather than silently truncating.
        """
        if B["meta_val_str"] is None:
            return None
        buf = (ctypes.c_char * bufsize)()
        n = B["meta_val_str"](self.model, key.encode("utf-8"), buf, len(buf))
        if n is None or n < 0:
            return None
        if n >= bufsize:
            buf = (ctypes.c_char * (n + 1))()
            n = B["meta_val_str"](self.model, key.encode("utf-8"), buf, len(buf))
            if n is None or n < 0:
                return None
        return bytes(buf[:n]).decode("utf-8", errors="replace") or None

    def _read_chat_template(self) -> Optional[str]:
        return self._meta("tokenizer.chat_template")

    def _detect_swa(self) -> bool:
        """True if the model uses sliding-window attention (an iSWA KV cache).

        Read from the ``<arch>.attention.sliding_window`` GGUF metadata key. SWA
        models cannot use llama.cpp's seq_cp(), which prefix caching relies on.
        """
        arch = self.architecture
        if not arch:
            return False
        val = self._meta(f"{arch}.attention.sliding_window", bufsize=64)
        try:
            return val is not None and int(val) > 0
        except ValueError:
            return False

    # ------------------------------------------------------------------ #
    def shutdown(self) -> None:
        for uid in list(self._samplers):
            self.free_sampler(uid)
        if self._greedy is not None and B.get("sampler_free") is not None:
            B["sampler_free"](self._greedy)
            self._greedy = None
        for obj, fn in ((self._batch, "batch_free"), (self.ctx, "ctx_free"), (self.model, "model_free")):
            try:
                if obj and B.get(fn) is not None:
                    B[fn](obj)
            except Exception:
                pass
