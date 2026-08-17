"""``python -m llomo`` — parse args, build the engine config, serve.

Every flag also has an environment-variable default (see :mod:`llomo.config`),
so ``start.sh`` can configure the server without passing arguments.
"""
from __future__ import annotations

import argparse
import os
import sys

from .config import EngineConfig, _parse_gpu_layers, _parse_lora_models, _parse_tensor_split


def build_config(argv=None) -> EngineConfig:
    defaults = EngineConfig()
    p = argparse.ArgumentParser(prog="llomo", description="A CPU-first vLLM-style server over llama.cpp")
    p.add_argument("--model", default=defaults.model, help="path to a .gguf model")
    p.add_argument("--served-model-name", default=defaults.served_model_name)
    p.add_argument("--host", default=defaults.host)
    p.add_argument("--port", type=int, default=defaults.port)
    p.add_argument("--n-ctx", type=int, default=defaults.n_ctx, help="total KV budget (tokens)")
    p.add_argument("--block-size", type=int, default=defaults.block_size)
    p.add_argument("--max-num-seqs", type=int, default=defaults.max_num_seqs)
    p.add_argument("--max-num-batched-tokens", type=int, default=defaults.max_num_batched_tokens)
    p.add_argument("--n-threads", type=int, default=defaults.n_threads,
                   help="thread budget (prompt processing); defaults to the cores this "
                        "process can actually use — physical cores, clamped by the "
                        "container's cgroup CPU quota and any affinity mask, and "
                        "excluding efficiency cores on a heterogeneous CPU")
    p.add_argument("--n-threads-decode", dest="n_threads_decode", type=int,
                   default=defaults.n_threads_decode,
                   help="threads for decode (default: same as --n-threads). Decode "
                        "saturates memory bandwidth before it runs out of cores, so on "
                        "some CPUs fewer is faster — worth measuring, not guessing")
    p.add_argument("--n-ubatch", dest="n_ubatch", type=int, default=defaults.n_ubatch,
                   help="physical micro-batch; sizes the compute buffer. Default 512 on "
                        "CPU (larger buys nothing), --max-num-batched-tokens on GPU")
    p.add_argument("--n-gpu-layers", default=str(defaults.n_gpu_layers),
                   help="GPU layers to offload: 0=CPU, N=partial (weak GPU), auto/-1=all (high-end GPU)")
    p.add_argument("--main-gpu", type=int, default=defaults.main_gpu,
                   help="primary GPU index for multi-GPU")
    p.add_argument("--tensor-split", default=None,
                   help="multi-GPU VRAM split, e.g. 0.6,0.4")
    p.add_argument("--split-mode", default=defaults.split_mode,
                   help="multi-GPU split mode: none|layer|row")
    # `default=` mirrors the env-var-derived default so LLOMO_PREFIX_CACHING /
    # LLOMO_CHUNKED_PREFILL still take effect when running via `python -m
    # llomo` without the flag (a bare `store_true` would silently force these
    # back on regardless of the env var, since its implicit default is False).
    p.add_argument("--no-prefix-caching", action="store_true",
                   default=not defaults.enable_prefix_caching)
    p.add_argument("--no-chunked-prefill", action="store_true",
                   default=not defaults.enable_chunked_prefill)
    # KV-cache quantization (Feature 4)
    p.add_argument("--kv-cache-type-k", default=defaults.kv_cache_type_k,
                   help="KV key dtype: f16 (default), q8_0, q5_1, q5_0, q4_1, q4_0")
    p.add_argument("--kv-cache-type-v", default=defaults.kv_cache_type_v,
                   help="KV value dtype (forces flash attention when quantized)")
    p.add_argument("--flash-attn", action="store_true", default=defaults.flash_attn)
    # Speculative decoding (Feature 6)
    p.add_argument("--speculative-model", default=defaults.speculative_model,
                   help="path to a small draft .gguf for speculative decoding")
    p.add_argument("--num-speculative-tokens", type=int, default=defaults.num_speculative_tokens)
    # LoRA adapter (Feature 7)
    p.add_argument("--lora", default=defaults.lora, help="path to a GGUF LoRA adapter")
    p.add_argument("--lora-scale", type=float, default=defaults.lora_scale)
    # Embedding mode
    p.add_argument("--embedding", action="store_true", default=defaults.embedding,
                   help="serve an embedding GGUF via POST /embed (no generation)")
    # Reranking mode
    p.add_argument("--reranking", action="store_true", default=defaults.reranking,
                   help="serve a cross-encoder reranker GGUF via POST /rerank (no generation)")
    # Multi-model serving (generation mode only)
    p.add_argument("--models-dir", default=defaults.models_dir,
                   help="directory of .gguf files servable by name (generation mode)")
    p.add_argument("--load-default-model", dest="load_default_model", default=defaults.default_model,
                   help="model name (file stem in --models-dir) to load eagerly at startup; "
                        "also the implicit default for requests that omit `model`. "
                        "Other models in --models-dir load lazily on first request.")
    p.add_argument("--max-loaded-models", dest="max_loaded_models", type=int,
                   default=defaults.max_loaded_models,
                   help="how many generation models may stay resident at once (default 1): "
                        "loading another evicts the least recently used idle one, so memory "
                        "doesn't grow with the number of .gguf files. 0 = no cap. This is a "
                        "cap on models, not concurrency — one model already serves "
                        "--max-num-seqs requests at once.")
    p.add_argument("--lora-models", default=None,
                   help="extra catalog entries reusing a base model's weights with their own "
                        "LoRA: ';'-separated 'name=base:lora_path[:scale]', e.g. "
                        "'gemma2-2b-support=gemma2-2b:models/loras/support.gguf'. Lazily "
                        "loaded like any other catalog entry.")
    args = p.parse_args(argv)

    return EngineConfig(
        model=args.model,
        served_model_name=args.served_model_name,
        host=args.host,
        port=args.port,
        n_ctx=args.n_ctx,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        n_ubatch=args.n_ubatch,
        n_threads=args.n_threads,
        n_threads_decode=args.n_threads_decode,
        n_gpu_layers=_parse_gpu_layers(args.n_gpu_layers),
        main_gpu=args.main_gpu,
        tensor_split=_parse_tensor_split(args.tensor_split) if args.tensor_split else defaults.tensor_split,
        split_mode=args.split_mode,
        enable_prefix_caching=not args.no_prefix_caching,
        enable_chunked_prefill=not args.no_chunked_prefill,
        kv_cache_type_k=args.kv_cache_type_k,
        kv_cache_type_v=args.kv_cache_type_v,
        flash_attn=args.flash_attn,
        speculative_model=args.speculative_model,
        num_speculative_tokens=args.num_speculative_tokens,
        lora=args.lora,
        lora_scale=args.lora_scale,
        embedding=args.embedding,
        reranking=args.reranking,
        models_dir=args.models_dir,
        default_model=args.load_default_model,
        max_loaded_models=args.max_loaded_models,
        lora_models=_parse_lora_models(args.lora_models) if args.lora_models else defaults.lora_models,
    )


def main(argv=None) -> int:
    config = build_config(argv)

    if config.embedding or config.reranking:
        if not os.path.exists(config.model):
            print(f"[llomo] model not found: {config.model}", file=sys.stderr)
            print("[llomo] set LLOMO_MODEL or pass --model <path-to.gguf>", file=sys.stderr)
            return 1
    else:
        from .engine.model_registry import ModelRegistry, UnknownModelError

        try:
            registry = ModelRegistry(config)
        except UnknownModelError as exc:
            print(f"[llomo] {exc}", file=sys.stderr)
            return 1
        if not registry.names():
            print(f"[llomo] no .gguf files found in {config.models_dir}", file=sys.stderr)
            print("[llomo] set LLOMO_MODELS_DIR or pass --models-dir <dir>", file=sys.stderr)
            return 1

    import uvicorn

    from .entrypoints.api.server import create_app

    if config.n_gpu_layers == 0:
        accel = "CPU"
    elif config.n_gpu_layers == -1:
        accel = "GPU (all layers)"
    else:
        accel = f"GPU ({config.n_gpu_layers} layers)"

    if config.embedding:
        print(f"[llomo] serving '{config.name}'  ({config.threads_summary}, {accel}, "
              f"n_ctx={config.n_ctx}, embeddings)")
        endpoints = "POST /embed"
    elif config.reranking:
        print(f"[llomo] serving '{config.name}'  ({config.threads_summary}, {accel}, "
              f"n_ctx={config.n_ctx}, reranking)")
        endpoints = "POST /rerank"
    else:
        catalog = ", ".join(registry.names())
        default = registry.default_name
        preload = f", preloading '{default}'" if default and config.default_model else ""
        print(f"[llomo] multi-model serving  ({config.threads_summary}, {accel}, "
              f"n_ctx={config.n_ctx}, max_num_seqs={config.max_num_seqs}, "
              f"n_ubatch={config.n_ubatch})")
        print(f"[llomo] catalog: {catalog}{preload}")
        endpoints = "POST /chat  POST /generate  GET /models"
    print(f"[llomo] http://{config.host}:{config.port}  —  {endpoints}")

    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
