# llomo

**GPU-class serving. CPU-class hardware.**

Your model shouldn't need a $2/hr GPU to answer three people at once. llomo is
an inference server that squeezes real concurrency out of ordinary CPU boxes —
the 2-vCPU VPS you already pay for. Point it at a `.gguf` and it serves chat,
embeddings, and reranking behind one HTTP API, streaming, with metrics. One
command to start. No CUDA, no cluster, no rewrite.

Continuous batching, a paged KV cache, prefix caching and a real scheduler —
tuned for weak, CPU-only machines, and the same engine scales straight up the
hardware range: partial GPU offload on a small card, full offload on a high-end
GPU, multi-GPU splits.

llomo is a serving engine, not an inference engine.
[llama.cpp](https://github.com/ggerganov/llama.cpp) does the model math, via
`llama-cpp-python`; llomo decides which tokens from which requests go into each
`llama_decode` call. That's what turns a single-user runtime into something that
holds many concurrent requests on 2–4 vCPUs with no GPU. About 4.4k lines of
source against 1.4k lines of tests, and the tests run without a model via a fake
runner — the right call for a scheduler.

llama.cpp exposes per-sequence KV storage, not block-level access, so the prefix
cache can't stash blocks. Instead a finished sequence donates its lane — trim the
decode tail, pin the prompt blocks, hand the whole thing over. Zero copy on
insert; a matching request reuses it via `llama_kv_seq_cp`. That's where
206s → 27s on a shared 4776-token prefix comes from.

Failure modes are documented, not hidden: `swa_full` shifts 2 of 8 answers on
gemma3-1b, and a partial `seq_cp` aborts the process on the sliced KV layout.
Prefix caching ships off by default because of it.

## Quick start

```bash
./start.sh
```

That one command:

1. creates an isolated virtualenv,
2. installs dependencies (incl. `llama-cpp-python` — prebuilt CPU wheel, with a
   source-build fallback),
3. downloads a small default model on first run (Qwen2.5-0.5B-Instruct, ~400MB),
4. starts the server on `http://0.0.0.0:8000`.

Use your own model / settings via environment variables:

```bash
LLOMO_MODEL=models/gemma2-2b.gguf LLOMO_PORT=9000 LLOMO_N_CTX=4096 ./start.sh
```

## Docker

```bash
docker compose up -d
```

One image, three roles — which one a container plays is decided purely by
environment variables, so the same build serves all three:

| service | port | endpoint | model |
| --- | --- | --- | --- |
| `llomo` | 8000 | `/chat`, `/generate` | every `.gguf` in the volume, by name |
| `llomo-embed` | 8001 | `/embed` | `nomic-embed-text-v1.5` |
| `llomo-rerank` | 8003 | `/rerank` | `bge-reranker-v2-m3` |

The weights are not baked into the image. A `models` init container downloads
them into a shared volume and exits; the three servers wait on it completing,
so none of them ever starts against a half-downloaded `.gguf`. It's idempotent
and resumable — a re-run is a handful of HEAD requests, and an interrupted
multi-GB download picks up where it stopped. The volume survives
`docker compose down`; only `down -v` throws the weights away.

Only the generation default is loaded at startup. Embedding and reranking map
their model on the first `/embed` or `/rerank`, so those two containers idle at
the cost of a Python process.

Configuration is optional — every value has a working default. Copy
`.env.example` to `.env` to override ports, context sizes, the default model,
or the CPU budget. Ports bind to `127.0.0.1` by default; set `LLOMO_BIND` to
expose them.

To use these servers from another compose stack, reach them over the network by
service name rather than through the published ports:

```yaml
environment:
  LLOMO_BASE_URL: http://llomo:8000
  EMBEDDING_BASE_URL: http://llomo-embed:8001
  RERANK_BASE_URL: http://llomo-rerank:8003
```

## Multi-model serving

Generation mode (not `--embedding`) serves **every `.gguf` under `--models-dir`**
(default `models/`, override with `LLOMO_MODELS_DIR`) on one process, one port.
Each is named after its filename stem (`gemma2-2b.gguf` -> `"gemma2-2b"`;
`:` and `-` are treated as the same separator, so `gemma2:2b` also matches) and
loaded lazily — the first request naming it pays the load cost, every request
after that hits the already-resident model.

```bash
# no --load-default-model: nothing is loaded until first request
./start.sh --models-dir models --port 8000

# preload one eagerly at startup; it's also the implicit default for requests
# that omit `model` (if you don't pass this and models_dir has exactly one
# .gguf, that one becomes the implicit default too — but stays lazily loaded)
./start.sh --load-default-model gemma2-2b --port 8000
```

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' -d '{
  "model": "gemma2-2b",
  "messages": [{"role":"user","content":"hi"}], "max_tokens": 32
}'
```

Filenames matching `--models-exclude` (`LLOMO_MODELS_EXCLUDE`, default regex
`embed|bge|gte-|e5-|instructor|rerank`) are left out of the catalog — loading
an embedding or reranking GGUF through the generation path can hit a
llama.cpp hard abort that takes the whole process down, not just that one
request.

**How many stay resident.** `--max-loaded-models` (`LLOMO_MAX_LOADED_MODELS`,
default `1`) caps it: loading another model first evicts the least recently
used *idle* one, so a box sized for one model stays sized for one model however
many `.gguf` files sit in the directory. A model that is mid-generation is
never evicted — the cap is briefly exceeded instead, and the memory comes back
when that engine goes quiet. `0` disables the cap and keeps everything ever
requested (the old behaviour, where memory only grew).

This is a cap on *models*, not on concurrency: one engine serves
`--max-num-seqs` requests at once over one copy of the weights, so more
simultaneous clients means raising that, never a second copy of the model.

Embeddings (`--embedding`) and reranking (`--reranking`) stay single-model per
instance — different pooling/output shape than generation, run a separate llomo
for those. Both load their model **on demand**, on the first `/embed` or
`/rerank`; an instance nobody is using costs a Python process, not a model.
Pass `LLOMO_PRELOAD=1` to load at startup instead, when first-request latency
matters more than idle memory.

Known limits: no *time-based* idle eviction (a resident model is only dropped
when another model needs the room, or on an explicit `/models/unload`), and
models loaded concurrently share the process's CPU threads (no per-model
isolation).

## API

llomo exposes its **own native HTTP API** (not OpenAI-shaped).

| Method | Path        | Purpose                                          |
|--------|-------------|---------------------------------------------------|
| POST   | `/chat`     | chat completion over `messages` (optional `model`) |
| POST   | `/generate` | raw-prompt completion (optional `model`)           |
| GET    | `/models`   | catalog of servable models + which are resident   |
| GET    | `/model`    | served model + engine configuration (`?model=` to pick one) |
| GET    | `/stats`    | live scheduler / KV / prefix-cache metrics (`?model=`) |
| GET    | `/metrics`  | Prometheus metrics (counters + gauges) (`?model=`) |
| GET    | `/health`   | liveness probe                                    |

```bash
# Chat (non-streaming)
curl -s localhost:9000/chat -H 'content-type: application/json' -d '{
  "messages": [{"role":"user","content":"Explain KV cache in one sentence."}],
  "max_tokens": 128
}'

# Streaming (Server-Sent Events)
curl -N localhost:9000/generate -H 'content-type: application/json' -d '{
  "prompt": "Once upon a time", "max_tokens": 64, "stream": true
}'
```

Sampling fields (both endpoints): `model`, `max_tokens`, `temperature`, `top_p`,
`top_k`, `min_p`, `repeat_penalty`, `seed`, `stop`, `ignore_eos`, `stream`.

## How it works

```
HTTP request ─▶ AsyncLLMEngine ─▶ (engine thread) LLMEngine.step()
                                      │
                                      ├─ Scheduler.schedule()   pick tokens under
                                      │     lane / token / block budgets
                                      ├─ ModelRunner.decode()    one fused
                                      │     llama_decode over all sequences
                                      └─ sample + stream deltas back
```

- **Continuous batching** — every step packs one token per running sequence (and
  prefill chunks) into a single `llama_decode`. (`engine/llm_engine.py`,
  `engine/model_runner.py`)
- **Paged KV cache** — `BlockManager` divides the context into fixed-size blocks
  with admission control, bringing paged-attention bookkeeping to llama.cpp's
  per-sequence KV storage. (`engine/block_manager.py`)
- **Prefix caching** — finished sequences donate their lane to a longest-prefix
  cache; matching requests reuse it via `llama_kv_seq_cp`.
  (`engine/prefix_cache.py`) Off by default — see the note under *CPU
  performance knobs*. Requires the unified KV cache: on llama.cpp's sliced
  layout a partial `seq_cp` aborts the process rather than returning an error,
  so llomo disables the feature instead of risking it.
- **Scheduler** — decode-first for latency, chunked prefill so long prompts
  don't stall the fleet. (`engine/scheduler.py`)
- **Multi-CPU** — threads auto-configured to the cores that can actually do
  math: performance cores only, minus any cgroup/affinity limit, with decode
  and prefill given separate counts. (`config.py`)

## Configuration

All flags have `LLOMO_*` env equivalents (see `llomo/config.py`):

| Flag | Env | Default | Meaning |
|------|-----|---------|---------|
| `--model` | `LLOMO_MODEL` | `models/model.gguf` | path to a `.gguf` |
| `--n-ctx` | `LLOMO_N_CTX` | `8192` | total KV budget (tokens) |
| `--max-num-seqs` | `LLOMO_MAX_NUM_SEQS` | `16` | max concurrent sequences |
| `--max-num-batched-tokens` | `LLOMO_MAX_BATCHED_TOKENS` | `512` | tokens per decode |
| `--block-size` | `LLOMO_BLOCK_SIZE` | `16` | KV block size |
| `--n-threads` | `LLOMO_N_THREADS` | usable cores (see below) | threads for prompt processing |
| `--n-threads-decode` | `LLOMO_N_THREADS_DECODE` | 75% of `--n-threads` | threads for decode |
| `--n-ubatch` | `LLOMO_N_UBATCH` | `512` CPU / batch budget GPU | physical micro-batch (sizes the compute buffer) |
| — | `LLOMO_KV_UNIFIED` | on | one shared KV pool instead of `max_num_seqs` fixed slices |
| — | `LLOMO_SWA_FULL` | auto | keep full KV on sliding-window layers (auto-on with prefix caching) |
| — | `LLOMO_EMBED_BATCH` | `16` | embedding/reranking inputs per forward pass |
| `--n-gpu-layers` | `LLOMO_N_GPU_LAYERS` | `0` | `0`=CPU, `N`=partial offload, `auto`/`-1`=all |
| `--main-gpu` | `LLOMO_MAIN_GPU` | `0` | primary GPU index (multi-GPU) |
| `--tensor-split` | `LLOMO_TENSOR_SPLIT` | — | per-GPU VRAM split, e.g. `0.6,0.4` |
| `--split-mode` | `LLOMO_SPLIT_MODE` | `layer` | multi-GPU split: `none`,`layer`,`row` |
| `--no-prefix-caching` | `LLOMO_PREFIX_CACHING` | **off** | prefix cache (see the note below) |
| `--no-chunked-prefill` | `LLOMO_CHUNKED_PREFILL=0` | on | disable chunking |
| `--kv-cache-type-k` | `LLOMO_KV_CACHE_TYPE_K` | `f16` | KV key dtype: `f16`,`q8_0`,`q5_1`,`q5_0`,`q4_1`,`q4_0` |
| `--kv-cache-type-v` | `LLOMO_KV_CACHE_TYPE_V` | `f16` | KV value dtype (quantizing forces flash attention) |
| `--flash-attn` | `LLOMO_FLASH_ATTN` | off | enable flash attention |
| `--speculative-model` | `LLOMO_DRAFT_MODEL` | — | small draft `.gguf` for speculative decoding |
| `--num-speculative-tokens` | `LLOMO_SPEC_TOKENS` | `4` | tokens drafted per step |
| `--lora` | `LLOMO_LORA` | — | GGUF LoRA adapter applied at load |
| `--lora-scale` | `LLOMO_LORA_SCALE` | `1.0` | LoRA strength |
| `--max-loaded-models` | `LLOMO_MAX_LOADED_MODELS` | `1` | generation models kept resident; `0` = no cap |
| — | `LLOMO_PRELOAD` | off | embedding/reranking: load the model at startup instead of on first request |

`LLOMO_KV_CACHE_TYPE` sets both K and V at once.

### CPU performance knobs

- **Threads** — the single biggest CPU knob, and the easiest to get wrong.
  llomo counts the cores this *process* can actually use, not the ones the
  machine has: physical cores (hyper-threads share execution units and add
  contention to a matmul), clamped by the container's cgroup CPU quota and any
  affinity mask, minus efficiency cores on a heterogeneous CPU. The clamps are
  what matter on a small VPS — `psutil` reports the *host*'s cores from inside
  a container, so a service limited to `--cpus=2` used to start a thread per
  host core and spend its time being descheduled. The startup banner prints
  what was chosen and why (`2 threads prefill / 2 decode (10 physical cores,
  capped by cgroup quota 2)`); override with `LLOMO_N_THREADS` if your host
  reports its topology in a way that doesn't suit it.

  Measured in a 2-CPU / 3GB Linux container (gemma3-1b, the shape of a cheap
  VPS): **4.85 tok/s** with threads set to the host's core count, **7.82 tok/s**
  with the cgroup cap respected. Where cores also differ in *speed* the penalty
  is much larger — on an 8P+2E box, decode ran at **72.8 tok/s on 6 threads vs
  17.5 on all 10**. Decode saturates memory bandwidth before it runs out of
  cores while prefill keeps scaling, so above 4 cores the two get different
  counts.
- **Micro-batch** — `--n-ubatch` sizes the compute buffer, and how much it buys
  depends entirely on how many cores there are to feed:

  | | ubatch 128 | 256 | 512 | 2048 |
  |---|---|---|---|---|
  | compute buffer | 129 MiB | 258 MiB | 516 MiB | 2066 MiB |
  | prefill, 2 threads | 251 tok/s | 280 | 294 | — |
  | prefill, 4 threads | 364 tok/s | 460 | 494 | — |
  | prefill, 8 threads | — | — | 677 | 684 |
  | prefill, GPU (Metal) | — | — | 2353 | **11224** |

  So the default is 256 on a 1-2 core box (half the memory for 4% of the
  prefill — and a 2-core VPS is usually a 2GB VPS), 512 on a bigger CPU, and
  the full batch budget on a GPU. Lower it further with `LLOMO_N_UBATCH=128` if
  memory is tighter than throughput.
- **KV-cache quantization** — on CPU the decode bottleneck is memory bandwidth,
  so a smaller KV cache both fits more concurrent sequences in the same RAM and
  speeds up decode. Try `LLOMO_KV_CACHE_TYPE=q8_0` (safe) or `q4_0` (aggressive):
  ```bash
  LLOMO_MODEL=model.gguf LLOMO_KV_CACHE_TYPE=q8_0 ./start.sh
  ```
- **Speculative decoding** — a small draft model proposes several tokens that the
  main model verifies in one pass. On a weak box serving one user, this is the
  biggest latency win. Lossless under greedy decoding; auto-enabled for a lone,
  greedy request (batched/sampled requests use the normal continuous-batching
  path, where speculation doesn't help):
  ```bash
  LLOMO_MODEL=qwen2.5-3b.gguf LLOMO_DRAFT_MODEL=qwen2.5-0.5b.gguf ./start.sh
  ```
- **Prefix caching** (`LLOMO_PREFIX_CACHING=1`, off by default) — stops
  re-prefilling a prompt prefix that a previous request already computed, which
  is most of the work when every turn repeats a long system/RAG block. Measured
  on gemma4-e2b: 8 questions over one 4776-token shared prefix went from
  **206s to 27s**, answers identical.

  It is off by default because of what it costs on a *sliding-window* model
  (every Gemma is one): a reused prefix longer than the SWA window needs
  `swa_full`, which llomo enables automatically — without it decode fails
  outright once the prefix outgrows the window. `swa_full` adds KV memory
  (+297 MiB at `n_ctx=16384` on gemma3-1b) and shifts logits slightly. On
  gemma4-e2b that shifted nothing; on the much smaller gemma3-1b it changed 2
  of 8 answers. So: turn it on, but A/B your own model first.

## Running on a GPU

llomo is CPU-first but runs across the whole hardware range — the serving engine
(batching, paged KV, scheduler) is identical; only how many model layers live on
the GPU changes. `start.sh` auto-detects the accelerator and installs a matching
`llama-cpp-python` build (Apple **Metal**, NVIDIA **CUDA**, or **CPU**), then
offloads all layers by default on a GPU box:

```bash
./start.sh                                   # auto: CPU, Metal, or CUDA
LLOMO_ACCEL=cuda LLOMO_CUDA=cu124 ./start.sh # force a CUDA wheel tag
```

- **CPU only** — the default; nothing to set.
- **Weak / small-VRAM GPU** — offload only what fits, leave the rest on CPU:
  ```bash
  LLOMO_N_GPU_LAYERS=20 ./start.sh           # partial offload
  ```
- **High-end GPU** — offload everything (this is the auto default on a GPU build):
  ```bash
  LLOMO_N_GPU_LAYERS=auto ./start.sh
  ```
- **Multi-GPU** — split across cards:
  ```bash
  LLOMO_N_GPU_LAYERS=auto LLOMO_TENSOR_SPLIT=0.6,0.4 ./start.sh
  ```

If `n_gpu_layers` is set but the installed `llama-cpp-python` has no GPU backend,
llomo warns and runs on CPU rather than failing. `GET /model` reports the active
`n_gpu_layers`.

## Benchmark

llomo's edge is *concurrent* serving on a CPU box. `bench/benchmark.py` (stdlib
only) measures it — fire N requests at a fixed concurrency and read back
throughput and latency percentiles:

```bash
./start.sh &                                  # start a server
python bench/benchmark.py --concurrency 8 --requests 64 --max-tokens 128
python bench/benchmark.py --concurrency 8 --requests 64 --stream         # TTFT
python bench/benchmark.py --concurrency 8 --requests 64 --shared-prefix  # prefix-cache win
```

## Tests

The engine internals are unit-tested without needing a model (a fake runner
stands in for llama.cpp):

```bash
python -m pytest        # scheduler, batching, KV/prefix cache, step loop,
                        # speculative decoding, KV-quant config, metrics
```

## Status

See `features.md` for the feature checklist. Implemented: continuous batching,
paged KV cache, prefix caching, the scheduler, chunked prefill, streaming,
quantized-GGUF support, KV-cache quantization, speculative decoding, load-time
LoRA, Prometheus metrics, single-node multi-core scaling, and on-demand
multi-model serving. Not yet: multi-node parallelism, per-request LoRA
hot-swap, idle model eviction.

## License

MIT — use it, ship it, sell it. Just keep the copyright notice. See `LICENSE`.

The same license [llama.cpp](https://github.com/ggerganov/llama.cpp) and
`llama-cpp-python` use, so nothing in the stack pulls in stricter terms.
