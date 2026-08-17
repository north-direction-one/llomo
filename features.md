Legend: ✅ implemented · 🟡 partial · ⬜ not yet

Main features:

✅ Continuous Batching
  Dynamically groups active requests together during generation to maximize CPU utilization and throughput.
✅ Efficient KV Cache Management (PagedAttention or equivalent)
  Stores and reuses attention cache efficiently, minimizing memory fragmentation and allowing many concurrent requests.
✅ Prefix Caching
  Detects shared prompt prefixes and reuses their KV cache instead of recomputing them for every request.
✅ Intelligent Request Scheduler
  Prioritizes, batches, and schedules requests to reduce latency while keeping the CPU fully utilized.
🟡 Multi-CPU Scaling
  Supports tensor and/or pipeline parallelism so large models can run across multiple CPUs.
  (Done: auto-scales across all physical cores of one machine. Not yet: multi-node tensor/pipeline parallelism.)

Additional:

✅ High-throughput scheduler — Smart system that decides which requests run together to maximize speed and CPU utilization.
⬜ Pipeline parallelism — Splits model layers across CPUs to fit larger models.
✅ Speculative decoding — A small draft model proposes several tokens; the main model verifies them in one pass. Lossless under greedy decoding; auto-enabled for lone, greedy requests (the CPU single-user latency case). `--speculative-model draft.gguf`.
✅ Chunked prefill — Breaks long prompts into smaller pieces to reduce latency spikes.
🟡 LoRA adapters — Apply a GGUF LoRA at load time (`--lora adapter.gguf`). Not yet: per-request hot-swap.
✅ Streaming output — Sends tokens as they are generated instead of waiting for full response.
✅ Quantization support — Runs models in lower precision (e.g., 4-bit/8-bit) to save memory and speed up inference.
✅ KV-cache quantization — Stores K/V in a lower precision (`--kv-cache-type-k/-v q8_0|q4_0…`). On CPU, where decode is memory-bandwidth bound, this fits more concurrent sequences in RAM and speeds decode. A quantized value cache auto-enables flash attention.
✅ Prometheus metrics — `GET /metrics` exposes request/token counters and live scheduler/KV/prefix-cache gauges in Prometheus text format.
🟡 Multi-model serving — Every `.gguf` under `--models-dir` is servable by name (`model` field on `/chat`/`/generate`), one process, one port. Loaded lazily on first request and kept resident; `--load-default-model` preloads one eagerly at startup. Not yet: idle eviction/unload, per-model thread isolation (concurrently loaded models share the process's CPU threads). Embeddings stay single-model per instance (different pooling/output shape).

---
Served over llomo's native HTTP API (POST /chat, POST /generate, GET /models, /model, /stats, /metrics, /health).
