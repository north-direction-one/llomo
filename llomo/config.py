"""Engine configuration for llomo.

A single dataclass that the whole engine reads from. Values can come from CLI
flags (see ``llomo.entrypoints.openai.api_server``) or environment variables so
that ``start.sh`` can configure the server without editing code.
"""
from __future__ import annotations

import functools
import multiprocessing
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Dict, Optional


def _performance_cores() -> Optional[int]:
    """Performance cores on a heterogeneous CPU, excluding the efficiency ones.

    Only Apple Silicon exposes this cleanly (``hw.perflevel0.physicalcpu``, the
    same key llama.cpp's own ``cpu_get_num_math()`` reads); everywhere else this
    returns None and the caller counts physical cores instead. It matters
    wherever cores differ in speed, because llama.cpp synchronizes every thread
    at each step, so a batch runs at the speed of its slowest thread. Measured
    on an 8P+2E box: decode 72.8 tok/s on 6 threads vs 17.5 on all 10.
    """
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
            capture_output=True, text=True, timeout=2, check=True,
        )
        return int(out.stdout.strip()) or None
    except Exception:  # not Apple Silicon, or sysctl unavailable
        return None


def _cgroup_cpu_limit() -> Optional[float]:
    """CPU cores this process may use, from its cgroup quota (Linux containers).

    ``psutil`` reports the *host*'s cores from inside a container, so a service
    pinned to ``--cpus=2`` would otherwise start a thread per host core and
    spend its time in contention. Both cgroup versions are checked because
    which one is mounted depends on the host, not on us.
    """
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as fh:
            quota, period = fh.read().split()
        if quota != "max" and int(period) > 0:
            return int(quota) / int(period)
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fh:
            quota = int(fh.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fh:
            period = int(fh.read())
        if quota > 0 and period > 0:
            return quota / period
    except (OSError, ValueError):
        pass
    return None


def _affinity_cores() -> Optional[int]:
    """Cores this process is actually scheduled on (``taskset`` / cpuset)."""
    try:
        return len(os.sched_getaffinity(0))  # Linux only
    except (AttributeError, OSError):
        return None


@functools.lru_cache(maxsize=1)
def _threads_decision() -> tuple:
    """(threads, reason) — the cores that can actually do math for us.

    The common deployment is a small, cheap box: a 1-4 vCPU VPS, usually inside
    a container. Core-counting APIs are wrong there in a way that matters —
    `psutil` and `multiprocessing` report the *host*'s cores, so a service
    limited to `--cpus=2` would start ten threads and spend its time being
    descheduled. Every limit below is a real ceiling, and the old code took the
    largest of them; we take the smallest.
    """
    reasons = []
    cores: Optional[float] = _performance_cores()
    if cores is not None:
        reasons.append(f"{int(cores)} performance cores")
    else:
        try:
            import psutil  # type: ignore

            # Physical cores: hyper-threads share execution units, so they add
            # contention to a matmul rather than throughput. (On a VPS whose
            # vCPUs are already hyper-threads this reports them as physical,
            # which is the right answer there — raise --n-threads if your host
            # says otherwise.)
            cores = psutil.cpu_count(logical=False)
            if cores:
                reasons.append(f"{int(cores)} physical cores")
        except Exception:
            cores = None
    if not cores:
        logical = multiprocessing.cpu_count()
        cores = logical - 1 if logical > 2 else logical
        reasons.append(f"{int(cores)} logical cores")

    quota = _cgroup_cpu_limit()
    if quota and quota < cores:
        cores = quota
        reasons.append(f"capped by cgroup quota {quota:g}")
    affinity = _affinity_cores()
    if affinity and affinity < cores:
        cores = affinity
        reasons.append(f"capped by affinity mask {affinity}")
    return max(1, int(cores)), ", ".join(reasons)


def _default_threads() -> int:
    return _threads_decision()[0]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str) -> Optional[int]:
    """An optional integer env var, treating unset and empty alike.

    Compose passes an unset `${VAR:-}` through as the empty string rather than
    omitting it, so `int(os.environ[name])` on a knob nobody set would take the
    server down at startup.
    """
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


# Largest micro-batch worth computing at once on a CPU. Past this, llama.cpp's
# compute buffer keeps growing linearly while prefill throughput flatlines
# (measured: 516 MiB / 677 tok/s at 512, 2066 MiB / 684 tok/s at 2048).
CPU_UBATCH_CAP = 512
# …and on a small box, even 512 is a bad trade. A bigger micro-batch pays off
# by giving cores more to chew on at once, so with few cores there is little to
# exploit while the buffer costs the same everywhere — and a 2-core VPS is
# usually a 2GB VPS. Measured at 2 threads: 250.6 / 280.0 / 293.7 tok/s of
# prefill at ubatch 128 / 256 / 512, for 129 / 258 / 516 MiB. Dropping to 256
# gives up 4% of prefill for half the memory. (At 4 threads the curve is
# steeper — 364 / 460 / 494 — so 512 keeps earning its place.)
SMALL_BOX_THREADS = 2
SMALL_BOX_UBATCH_CAP = 256


def _parse_gpu_layers(val: str) -> int:
    """``auto``/``all``/``max`` (or ``-1``) mean "offload everything that fits".

    Resolved to a concrete count in the ModelRunner, which also checks whether
    the installed llama.cpp actually has a GPU backend compiled in.
    """
    v = val.strip().lower()
    if v in ("auto", "all", "max", "-1"):
        return -1
    return int(v)


def _parse_tensor_split(val: Optional[str]) -> Optional[list]:
    """Parse ``"0.6,0.4"`` (or space-separated) into per-GPU VRAM fractions."""
    if not val:
        return None
    parts = [p for p in val.replace(",", " ").split() if p]
    return [float(p) for p in parts] or None


@dataclass(frozen=True)
class LoraModelEntry:
    """One extra multi-model catalog entry: `base`'s weights + its own LoRA."""

    base: str
    lora: str
    scale: float = 1.0


def _parse_lora_models(val: Optional[str]) -> Dict[str, LoraModelEntry]:
    """Parse ``LLOMO_LORA_MODELS``: ``;``-separated ``name=base:lora_path[:scale]``.

    Each entry adds `name` to the multi-model catalog as an alias of `base`
    (same underlying `.gguf`, sharing its weight pages via mmap — see
    ``ModelRegistry``) with its own LoRA adapter applied, instead of the
    single global ``--lora``. Lets one llomo instance keep only the plain
    base model resident by default and lazily boot the adapted variant only
    when a request actually names it. Example::

        LLOMO_LORA_MODELS="gemma2-2b-customer-support=gemma2-2b:models/loras/customer-support-adapter.gguf"
    """
    result: Dict[str, LoraModelEntry] = {}
    if not val:
        return result
    for chunk in val.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        name, sep, rest = chunk.partition("=")
        if not sep:
            raise ValueError(f"invalid LLOMO_LORA_MODELS entry (missing '='): {chunk!r}")
        parts = rest.split(":", 2)
        if len(parts) == 2:
            base, lora_path = parts
            scale = 1.0
        elif len(parts) == 3:
            base, lora_path, scale_str = parts
            scale = float(scale_str)
        else:
            raise ValueError(
                f"invalid LLOMO_LORA_MODELS entry (expected 'name=base:lora_path[:scale]'): {chunk!r}"
            )
        result[name.strip()] = LoraModelEntry(base=base.strip(), lora=lora_path.strip(), scale=scale)
    return result


@dataclass
class EngineConfig:
    """Everything the engine needs to boot and schedule.

    The defaults are tuned for "weak computer, CPU only": a small context, a
    modest number of parallel sequences, and a block size that keeps the paged
    KV-cache bookkeeping cheap.
    """

    # --- model ---
    model: str = field(default_factory=lambda: _env("LLOMO_MODEL", "models/model.gguf"))
    served_model_name: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLOMO_SERVED_MODEL_NAME")
    )

    # --- context / memory ---
    # The KV budget, in tokens. With `kv_unified` on (the default) this really
    # is one shared pool any sequence may draw from, vLLM-style: a single
    # conversation can use all 16384 tokens when the other lanes are idle, and
    # the BlockManager's admission control is what keeps concurrent sequences
    # from overcommitting it.
    #
    # This was NOT true before `kv_unified` was set: llama.cpp's default splits
    # the cache into `n_seq_max` fixed streams, so the real ceiling was
    # `n_ctx // max_num_seqs` (4096 here) and a longer prompt failed decode()
    # with "failed to find a memory slot" even with every other lane idle. That
    # is still the behaviour if `kv_unified` is turned off or the installed
    # llama-cpp-python is too old to have the flag, so LLMEngine.add_request
    # asks the runner which layout it actually got rather than assuming.
    n_ctx: int = field(default_factory=lambda: int(_env("LLOMO_N_CTX", "16384")))
    block_size: int = field(default_factory=lambda: int(_env("LLOMO_BLOCK_SIZE", "16")))
    # One shared KV pool across sequences, instead of n_seq_max fixed slices.
    # Costs nothing — the buffer is the same size either way (measured: 44 MiB
    # for 2048 cells shared vs 44 MiB for 4×512 sliced) — and buys two things:
    # a single request may use the whole context, and partial `seq_cp()` (what
    # prefix caching is built on) stops aborting the process, because within
    # one stream a copy is metadata, not a buffer move.
    #
    # Turn off (LLOMO_KV_UNIFIED=0) only if you are serving many concurrent
    # sequences that share no prefix — llama.cpp notes the sliced layout can
    # compute attention faster in that case.
    kv_unified: bool = field(
        default_factory=lambda: _env("LLOMO_KV_UNIFIED", "1") != "0"
    )

    # --- batching / scheduling ---
    max_num_seqs: int = field(default_factory=lambda: int(_env("LLOMO_MAX_NUM_SEQS", "4")))
    # Token budget per llama_decode call (prefill + decode tokens combined).
    # This is the main latency/throughput knob for continuous batching -- NOT
    # the per-request context ceiling (see the n_ctx note above). Raised from
    # llama.cpp's typical 512 default so a RAG-sized prompt (~1-2k tokens)
    # prefills in one or two decode() calls instead of many small chunks.
    max_num_batched_tokens: int = field(
        default_factory=lambda: int(_env("LLOMO_MAX_BATCHED_TOKENS", "2048"))
    )
    # Physical micro-batch: how many of those tokens llama.cpp computes in one
    # graph pass (it loops over the batch in `n_ubatch`-sized steps). Distinct
    # from `max_num_batched_tokens`, which is only how many may be *submitted*
    # per decode() — and the distinction is worth real memory, because the
    # compute buffer is sized by this number alone.
    #
    # The right value is opposite on the two devices, so it is resolved in
    # __post_init__ rather than fixed here:
    #   * CPU  — matmuls are already tiled and bandwidth-bound, so a bigger
    #     micro-batch buys nothing and costs linearly. Measured: 2048 -> 2066
    #     MiB of compute buffer vs 512 -> 516 MiB, for 684 vs 677 tok/s of
    #     prefill. Capped at CPU_UBATCH_CAP.
    #   * GPU  — thousands of cores go idle on a small micro-batch, so a bigger
    #     one is a large win. Measured on Metal: 2353 tok/s at 512 vs 11224
    #     tok/s at 2048 of prefill. Left equal to the batch budget.
    # Override with LLOMO_N_UBATCH.
    n_ubatch: Optional[int] = field(default_factory=lambda: _env_int("LLOMO_N_UBATCH"))
    # Longest prompt we admit. Defaults to the full context.
    max_model_len: Optional[int] = None

    # --- hardware ---
    # The thread budget: cores that can actually do math for us (see
    # `_default_threads`). `n_threads_batch` (prompt processing) inherits it;
    # decode gets its own, smaller number — see `n_threads_decode`.
    n_threads: int = field(default_factory=lambda: _env_int("LLOMO_N_THREADS") or _default_threads())
    n_threads_batch: Optional[int] = None
    # Threads for *decode* (one token per sequence), as opposed to prefill.
    # Defaults to the full budget, same as prefill.
    #
    # There is a real effect here — decode is memory-bandwidth bound, so past
    # the point where threads saturate bandwidth more of them only add per-step
    # barrier cost, while prefill is compute-bound and keeps scaling. On an
    # 8-P-core box decode ran at 72.8 tok/s on 6 threads vs 59.5 on 8
    # (gemma3-1b; gemma2-2b agreed, 32.6 vs 25.5). But the optimum is an
    # absolute number set by the memory subsystem, *not* a fraction of however
    # many cores you have: under a 6-core quota the same model went 7.66 /
    # 9.07 / 9.94 tok/s on 4 / 5 / 6 decode threads — best at the full budget.
    # A "shave 25%" rule fits the first machine and costs 30% on the second, so
    # there is no defensible default but "use what you were given".
    #
    # If you are sizing a fixed deployment it is worth measuring: set
    # LLOMO_N_THREADS_DECODE a couple of notches below LLOMO_N_THREADS and
    # compare tokens/s on a long generation.
    n_threads_decode: Optional[int] = field(
        default_factory=lambda: _env_int("LLOMO_N_THREADS_DECODE")
    )
    # GPU offload, working across the whole range of hardware:
    #   0      -> pure CPU (default)
    #   N      -> offload N transformer layers (weak GPU: fit what VRAM allows)
    #   auto/-1 -> offload everything (high-end GPU; Apple Metal / CUDA / etc.)
    n_gpu_layers: int = field(
        default_factory=lambda: _parse_gpu_layers(_env("LLOMO_N_GPU_LAYERS", "0"))
    )
    # Multi-GPU controls (ignored on CPU / single GPU).
    main_gpu: int = field(default_factory=lambda: int(_env("LLOMO_MAIN_GPU", "0")))
    tensor_split: Optional[list] = field(
        default_factory=lambda: _parse_tensor_split(os.environ.get("LLOMO_TENSOR_SPLIT"))
    )
    split_mode: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLOMO_SPLIT_MODE")  # none|layer|row
    )

    # --- KV-cache quantization (Feature 4) ---
    # On CPU the bottleneck is memory bandwidth, so shrinking the KV cache both
    # fits more concurrent sequences in the same RAM and speeds up decode. Valid
    # values are llama.cpp ggml type names: f16 (default), q8_0, q5_1, q5_0,
    # q4_1, q4_0. A quantized *value* cache requires flash attention, which we
    # enable automatically. LLOMO_KV_CACHE_TYPE sets both K and V at once.
    kv_cache_type_k: str = field(
        default_factory=lambda: _env("LLOMO_KV_CACHE_TYPE_K", _env("LLOMO_KV_CACHE_TYPE", "f16"))
    )
    kv_cache_type_v: str = field(
        default_factory=lambda: _env("LLOMO_KV_CACHE_TYPE_V", _env("LLOMO_KV_CACHE_TYPE", "f16"))
    )
    flash_attn: bool = field(default_factory=lambda: _env("LLOMO_FLASH_ATTN", "0") != "0")

    # Keep the *whole* KV for sliding-window-attention layers instead of only
    # their window. Only means anything for SWA models (Gemma 2/3/4, Mistral,
    # …), and only when something reuses KV across requests: a prefix older
    # than the window has had its SWA-layer KV dropped, so reusing it is not
    # the same computation as recomputing it. It is not free — at n_ctx=16384
    # on gemma3-1b the SWA cache grows from 55 MiB to 352 MiB.
    #
    # Tri-state: None (default) lets ModelRunner decide — on when prefix
    # caching meets an SWA model, off otherwise. LLOMO_SWA_FULL=1 forces it on,
    # =0 forces it off (useful for measuring what it is actually buying).
    swa_full: Optional[bool] = field(
        default_factory=lambda: (
            None
            if os.environ.get("LLOMO_SWA_FULL") is None
            else os.environ["LLOMO_SWA_FULL"] != "0"
        )
    )

    # --- speculative decoding (Feature 6) ---
    # A small draft model proposes several tokens per step; the main model
    # verifies them in one pass. On a weak CPU, where decode is slow and serial,
    # this is the biggest single-user latency win. Lossless under greedy decoding.
    speculative_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLOMO_DRAFT_MODEL")
    )
    num_speculative_tokens: int = field(
        default_factory=lambda: int(_env("LLOMO_SPEC_TOKENS", "4"))
    )

    # --- LoRA adapter (Feature 7) ---
    # Apply a fine-tuned GGUF LoRA adapter on top of the base model at load time.
    lora: Optional[str] = field(default_factory=lambda: os.environ.get("LLOMO_LORA"))
    lora_scale: float = field(default_factory=lambda: float(_env("LLOMO_LORA_SCALE", "1.0")))

    # --- features ---
    # Reuse the KV of a shared prompt prefix instead of recomputing it. The
    # mechanism now works — `kv_unified` made the partial `seq_cp()` it relies
    # on safe, which is what used to abort the process — but it stays OFF by
    # default because of what it costs on a *sliding-window* model, which every
    # Gemma is (and Gemma is what this project serves):
    #
    #   * a prefix longer than the SWA window has had those layers' KV dropped,
    #     so reuse needs `swa_full` — without it, decode outright fails
    #     ("llama_decode failed (rc=1)") once a reused prefix outgrows the
    #     window. ModelRunner turns `swa_full` on automatically for this case;
    #   * `swa_full` is not free: +297 MiB of KV at n_ctx=16384 on gemma3-1b;
    #   * and it is not numerically neutral. Measured over 8 questions against
    #     one 4776-token shared prefix: `swa_full` alone changed 1 of 8 answers
    #     (a price read as 18000 instead of 21000), and prefix reuse changed a
    #     second cosmetically. Prefix reuse on its own is exact — the answers
    #     matched the baseline token for token until the SWA window ran out.
    #
    # So: on a non-SWA model this is close to free and worth turning on. On a
    # Gemma it buys a large latency win (a repeated RAG/system prefix stops
    # being re-prefilled every turn) in exchange for slightly different
    # outputs. That is a deployment decision, not a default.
    enable_prefix_caching: bool = field(
        default_factory=lambda: _env("LLOMO_PREFIX_CACHING", "0") != "0"
    )
    enable_chunked_prefill: bool = field(
        default_factory=lambda: _env("LLOMO_CHUNKED_PREFILL", "1") != "0"
    )
    # Embedding mode: serve an embedding GGUF (bge, nomic-embed, …) via
    # ``POST /embed`` instead of text generation. Embeddings stay single-model
    # (pooling/output shape differ from generation) — run a second llomo for
    # those. Generation mode, however, is multi-model: see models_dir below.
    embedding: bool = field(default_factory=lambda: _env("LLOMO_EMBEDDING", "0") != "0")

    # Reranking mode: serve a cross-encoder GGUF (bge-reranker, jina-reranker,
    # …) via ``POST /rerank`` — scores a (query, document) pair with the
    # model's classifier head (llama.cpp's LLAMA_POOLING_TYPE_RANK) instead of
    # pooling a single text into a vector. A third, mutually-exclusive mode
    # alongside generation and embedding — same reasoning as embedding above:
    # different pooling/output shape, so it gets its own single-model llomo
    # instance rather than sharing the generation catalog.
    reranking: bool = field(default_factory=lambda: _env("LLOMO_RERANKING", "0") != "0")

    # How many texts (or (query, document) pairs) may share one forward pass in
    # embedding/reranking mode. Each gets its own sequence lane in a single
    # `llama_encode`, which keeps the CPU doing one large matmul instead of a
    # queue of small ones — measured 3x on 16 chunks. Sequences are also packed
    # under a token budget (the model's own context length), so this is a cap
    # on lanes, not a promise to always fill them. 1 disables batching.
    embed_batch_seqs: int = field(
        default_factory=lambda: max(1, _env_int("LLOMO_EMBED_BATCH") or 16)
    )

    # --- multi-model serving (generation mode only) ---
    # Directory scanned for `.gguf` files; each becomes a servable model, named
    # after its filename stem (e.g. `models/gemma2-2b.gguf` -> "gemma2-2b").
    # Models are loaded lazily on first request and then kept resident.
    models_dir: str = field(default_factory=lambda: _env("LLOMO_MODELS_DIR", "models"))
    # Case-insensitive regex; `.gguf` filenames matching it are left out of the
    # generation catalog. Needed because loading a non-causal (embedding) GGUF
    # through the generation path can hit a llama.cpp GGML_ASSERT -- a hard
    # C-level abort() that kills the whole process, not a catchable Python
    # exception, taking every other loaded model down with it. Default covers
    # common embedding-model naming families; override for your own layout.
    models_exclude: str = field(
        default_factory=lambda: _env("LLOMO_MODELS_EXCLUDE", r"embed|bge|gte-|e5-|instructor|rerank")
    )
    # Optional: eagerly load this model at startup instead of waiting for the
    # first request to it. Also becomes the implicit default for requests that
    # omit `model`. If unset and models_dir has exactly one .gguf, that one is
    # the implicit default (still lazily loaded).
    default_model: Optional[str] = field(
        default_factory=lambda: os.environ.get("LLOMO_LOAD_DEFAULT_MODEL")
    )
    # Extra catalog entries that reuse a base model's weights with their own
    # LoRA adapter (see `_parse_lora_models`) instead of the single global
    # `--lora`. Lazily booted like any other catalog entry — the base model
    # stays the only thing resident until a request actually names one.
    lora_models: Dict[str, LoraModelEntry] = field(
        default_factory=lambda: _parse_lora_models(os.environ.get("LLOMO_LORA_MODELS"))
    )
    # How many generation models may stay resident at once. 1 (the default) is
    # "one model at a time": requesting another evicts the least recently used
    # idle one, so a box sized for one model stays sized for one model no
    # matter how many `.gguf` files sit in models_dir. 0 disables the cap and
    # keeps every model that was ever requested — the old behaviour, which
    # meant memory only ever grew.
    #
    # Note this is *models*, not concurrency: one engine already serves
    # `max_num_seqs` requests at once over the same weights, so serving more
    # clients means raising that, never loading a second copy.
    max_loaded_models: int = field(
        default_factory=lambda: int(_env("LLOMO_MAX_LOADED_MODELS", "1"))
    )
    # Load the pinned model at startup in embedding/reranking mode. Off by
    # default: the model is mapped on the first `/embed` or `/rerank` request
    # instead, so an instance nothing is asking to embed costs a Python
    # process. (Generation mode has its own eager path — `default_model`.)
    preload: bool = field(default_factory=lambda: _env("LLOMO_PRELOAD", "0") != "0")

    # --- server ---
    host: str = field(default_factory=lambda: _env("LLOMO_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(_env("LLOMO_PORT", "8000")))

    def __post_init__(self) -> None:
        if self.embedding and self.reranking:
            raise ValueError(
                "--embedding and --reranking are mutually exclusive — an instance "
                "serves exactly one of generation, embedding, or reranking"
            )
        if self.n_threads_batch is None:
            self.n_threads_batch = self.n_threads
        if self.n_threads_decode is None:
            self.n_threads_decode = self.n_threads
        self.n_threads_decode = max(1, min(self.n_threads_decode, self.n_threads))
        if self.max_model_len is None:
            self.max_model_len = self.n_ctx
        # The batch token budget cannot exceed the physical context window.
        self.max_num_batched_tokens = min(self.max_num_batched_tokens, self.n_ctx)
        if self.n_ubatch is None:
            if self.gpu_offload:
                cap = self.max_num_batched_tokens
            elif self.n_threads <= SMALL_BOX_THREADS:
                cap = SMALL_BOX_UBATCH_CAP
            else:
                cap = CPU_UBATCH_CAP
            self.n_ubatch = min(self.max_num_batched_tokens, cap)
        # A micro-batch larger than the batch itself is just wasted buffer.
        self.n_ubatch = max(1, min(self.n_ubatch, self.max_num_batched_tokens))
        self.kv_cache_type_k = self.kv_cache_type_k.lower()
        self.kv_cache_type_v = self.kv_cache_type_v.lower()
        # A quantized value cache only works with flash attention in llama.cpp.
        if self.kv_cache_type_v != "f16":
            self.flash_attn = True
        self.num_speculative_tokens = max(1, int(self.num_speculative_tokens))

    @property
    def enable_speculative(self) -> bool:
        return bool(self.speculative_model)

    @property
    def kv_quantized(self) -> bool:
        return self.kv_cache_type_k != "f16" or self.kv_cache_type_v != "f16"

    @property
    def gpu_offload(self) -> bool:
        """Whether the user asked for any GPU offload (count != 0)."""
        return self.n_gpu_layers != 0

    @property
    def num_gpu_blocks(self) -> int:
        """Total KV blocks available, paged-cache style."""
        return self.n_ctx // self.block_size

    @property
    def threads_summary(self) -> str:
        """How the thread budget was arrived at, for the startup banner.

        Worth printing rather than leaving implicit: on a small VPS this is the
        setting that decides whether the box is fast or unusable, and there is
        rarely a profiler handy to find that out the hard way.
        """
        _, reason = _threads_decision()
        if self.n_threads != _default_threads():
            reason = "set explicitly"
        return (
            f"{self.n_threads} threads prefill / {self.n_threads_decode} decode "
            f"({reason})"
        )

    @property
    def name(self) -> str:
        if self.served_model_name:
            return self.served_model_name
        base = os.path.basename(self.model)
        for suffix in (".gguf", ".GGUF"):
            if base.endswith(suffix):
                base = base[: -len(suffix)]
        return base or "llomo-model"
