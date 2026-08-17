"""llomo's native HTTP server.

Endpoints
---------
  GET  /health        liveness probe
  GET  /models         catalog of servable models + which are resident
  POST /models/unload  free a resident model's memory (it reloads on next use)
  GET  /model          served model + engine configuration (default, or ?model=)
  GET  /stats          live scheduler / KV-cache / prefix-cache metrics
  POST /generate       raw-prompt completion (optionally streamed)
  POST /chat           chat-message completion (optionally streamed)
  POST /embed          text embeddings (``--embedding`` instances only)
  POST /rerank         cross-encoder (query, document) scoring (``--reranking`` instances only)

Streaming uses Server-Sent Events: each chunk is a JSON :class:`StreamDelta`,
the stream terminates with ``data: [DONE]``.

An instance runs in exactly one mode: generation (default; /chat + /generate),
embedding (``--embedding``; /embed), or reranking (``--reranking``; /rerank).
The other modes' endpoints answer 400.

Generation mode is multi-model: any ``.gguf`` under ``models_dir`` can be
requested by name via the ``model`` field on ``/chat`` and ``/generate``.
Models are booted lazily on first use (see :mod:`llomo.engine.model_registry`)
and stay resident until something asks for their memory back via
``POST /models/unload`` — there is still no automatic idle eviction. ``--load-default-model`` (or
``LLOMO_LOAD_DEFAULT_MODEL``) preloads one at startup and becomes the implicit
default for requests that omit ``model``.
"""
from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from ...chat import chat_stops, format_messages
from ...config import EngineConfig
from ...engine.async_engine import AsyncLLMEngine
from ...engine.llm_engine import RequestOutput
from ...engine.lazy_runner import LazyRunner
from ...engine.model_registry import ModelRegistry, UnknownModelError, normalize_name
from ...sampling_params import SamplingParams
from .protocol import (
    ChatRequest,
    ChatResponse,
    ChatResponseMessage,
    EmbedRequest,
    EmbedResponse,
    GenerateRequest,
    GenerateResponse,
    ModelInfo,
    ModelsList,
    RerankRequest,
    RerankResponse,
    RerankResult,
    SamplingFields,
    StreamDelta,
    UnloadRequest,
    UnloadResponse,
    Usage,
)


def _render_prometheus(m: dict, model: str) -> str:
    """Render the metrics dict as Prometheus text exposition format.

    Counters keep their ``_total`` suffix; live scheduler numbers are gauges.
    A single ``model`` label lets one Prometheus scrape several llomo servers.
    """
    label = f'{{model="{model}"}}'
    lines: list[str] = []

    def emit(name: str, value, kind: str, help_: str) -> None:
        lines.append(f"# HELP llomo_{name} {help_}")
        lines.append(f"# TYPE llomo_{name} {kind}")
        lines.append(f"llomo_{name}{label} {value}")

    emit("requests_total", m["requests_total"], "counter", "Requests accepted.")
    emit("requests_finished_total", m["requests_finished_total"], "counter", "Requests completed.")
    emit("requests_aborted_total", m["requests_aborted_total"], "counter", "Requests aborted (client disconnect).")
    emit("requests_errors_total", m["requests_errors_total"], "counter", "Requests that errored.")
    emit("prompt_tokens_total", m["prompt_tokens_total"], "counter", "Prompt tokens processed.")
    emit("output_tokens_total", m["output_tokens_total"], "counter", "Output tokens generated.")
    emit("cached_tokens_total", m["cached_tokens_total"], "counter", "Prompt tokens served from the prefix cache.")

    sched = m.get("scheduler", {})
    emit("requests_running", sched.get("running", 0), "gauge", "Sequences currently decoding.")
    emit("requests_waiting", sched.get("waiting", 0), "gauge", "Sequences queued for admission.")
    emit("free_lanes", sched.get("free_lanes", 0), "gauge", "Idle KV lanes (sequence slots).")

    kv = sched.get("kv", {})
    if kv:
        emit("kv_blocks_used", kv.get("used_blocks", 0), "gauge", "KV blocks in use.")
        emit("kv_blocks_total", kv.get("total_blocks", 0), "gauge", "KV blocks total.")
        emit("kv_usage_ratio", kv.get("usage", 0.0), "gauge", "Fraction of the KV cache in use.")

    pc = sched.get("prefix_cache")
    if pc:
        emit("prefix_cache_hits_total", pc.get("total_hits", 0), "counter", "Prefix-cache hits.")
        emit("prefix_cache_tokens_saved_total", pc.get("tokens_saved", 0), "counter", "Tokens skipped via prefix reuse.")
        emit("prefix_cache_entries", pc.get("entries", 0), "gauge", "Cached prefixes resident.")

    return "\n".join(lines) + "\n"


def _sampling_from(req: SamplingFields) -> SamplingParams:
    return SamplingParams(
        max_tokens=req.max_tokens,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        min_p=req.min_p,
        repeat_penalty=req.repeat_penalty,
        seed=req.seed if req.seed is not None else 0xFFFFFFFF,
        stop=req.stop or [],
        ignore_eos=req.ignore_eos,
    )


def create_app(config: EngineConfig) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if config.embedding:
            from ...engine.embedding_runner import EmbeddingRunner

            # On demand by default: the weights are mapped by the first
            # /embed, not by starting the process. See LazyRunner.
            embedder = LazyRunner(lambda: EmbeddingRunner(config))
            app.state.embedder = embedder
            app.state.embed_requests = 0
            app.state.embed_tokens = 0
            if config.preload:
                embedder.load_sync()
            try:
                yield
            finally:
                embedder.shutdown()
        elif config.reranking:
            from ...engine.rerank_runner import RerankRunner

            reranker = LazyRunner(lambda: RerankRunner(config))
            app.state.reranker = reranker
            app.state.rerank_requests = 0
            app.state.rerank_tokens = 0
            if config.preload:
                reranker.load_sync()
            try:
                yield
            finally:
                reranker.shutdown()
        else:
            registry = ModelRegistry(config)
            app.state.models = registry
            if config.default_model:
                # Blocking, on purpose: uvicorn isn't serving yet, and this is
                # the explicit "have it ready before we accept traffic" case.
                # (An *implicit* single-model default — no flag given, exactly
                # one .gguf in models_dir — stays lazy: it's still on-demand.)
                registry.load_sync(registry.default_name).start()
            try:
                yield
            finally:
                registry.shutdown()

    app = FastAPI(title="llomo", version="0.1.0", lifespan=lifespan)

    def _wrong_mode(expected: str) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": f"this llomo instance serves {expected} only"},
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    def _model_not_found(name: str, registry: ModelRegistry) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"error": f"unknown model '{name}'", "available": registry.names()},
        )

    def _no_default(registry: ModelRegistry) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "error": "no default model configured and none loaded yet; "
                "specify `model`",
                "available": registry.names(),
            },
        )

    async def _resolve_engine(registry: ModelRegistry, requested: Optional[str]):
        """Returns (engine, error_response). Exactly one is non-None."""
        name = requested or registry.default_name
        if name is None:
            return None, _no_default(registry)
        if name not in registry.names():
            return None, _model_not_found(name, registry)
        try:
            engine = await registry.get(name)
        except UnknownModelError:
            return None, _model_not_found(name, registry)
        return engine, None

    @app.get("/models", response_model=ModelsList)
    async def models(request: Request):
        if config.embedding:
            return _wrong_mode("text generation (embedding instances serve one model)")
        if config.reranking:
            return _wrong_mode("text generation (reranking instances serve one model)")
        registry: ModelRegistry = request.app.state.models
        return ModelsList(
            available=registry.names(),
            loaded=registry.loaded_names(),
            default=registry.default_name,
        )

    @app.post("/models/unload", response_model=UnloadResponse)
    async def unload_model(request: Request, body: UnloadRequest):
        """Free a resident model's memory; it reloads on its next request.

        For callers that know a model won't be needed for a while — e.g. a
        front end that has handed the conversation off to another runtime.
        Idempotent: unloading something already gone is a no-op, not an error.
        """
        if config.embedding:
            return _wrong_mode("text generation (embedding instances serve one model)")
        if config.reranking:
            return _wrong_mode("text generation (reranking instances serve one model)")
        registry: ModelRegistry = request.app.state.models
        name = body.model or registry.default_name
        if name is None:
            return _no_default(registry)
        if normalize_name(name) not in registry.names():
            return _model_not_found(name, registry)

        engine = registry.get_loaded(name)
        if engine is None:
            return UnloadResponse(unloaded=False, loaded=registry.loaded_names())
        # Don't pull the model out from under a request that's still
        # generating — the caller is reclaiming idle memory, so losing this
        # race is the correct outcome. It can retry, or pass `force`.
        if not body.force:
            s = engine.stats()
            if s.get("running") or s.get("waiting"):
                return UnloadResponse(unloaded=False, busy=True, loaded=registry.loaded_names())

        unloaded = await registry.unload(name)
        return UnloadResponse(unloaded=unloaded, loaded=registry.loaded_names())

    @app.get("/model", response_model=ModelInfo)
    async def model(request: Request, model: Optional[str] = None):
        if config.embedding:
            return ModelInfo(
                name=config.name,
                n_ctx=config.n_ctx,
                max_num_seqs=config.max_num_seqs,
                max_num_batched_tokens=config.max_num_batched_tokens,
                block_size=config.block_size,
                n_threads=config.n_threads,
                n_threads_decode=config.n_threads,
                n_ubatch=config.n_ctx,
                n_gpu_layers=config.n_gpu_layers,
                prefix_caching=config.enable_prefix_caching,
                chunked_prefill=config.enable_chunked_prefill,
                kv_cache_type_k=config.kv_cache_type_k,
                kv_cache_type_v=config.kv_cache_type_v,
                flash_attn=config.flash_attn,
                speculative=config.enable_speculative,
                num_speculative_tokens=config.num_speculative_tokens if config.enable_speculative else 0,
                lora=config.lora,
                embedding=True,
                # Metadata must never allocate: asking what an instance serves
                # is not asking it to load. 0 means "not mapped yet" — the
                # width comes from the model file, so there is nothing honest
                # to report until something has actually embedded.
                n_embd=(
                    request.app.state.embedder.current.n_embd
                    if request.app.state.embedder.loaded
                    else 0
                ),
            )
        if config.reranking:
            return ModelInfo(
                name=config.name,
                n_ctx=config.n_ctx,
                max_num_seqs=config.max_num_seqs,
                max_num_batched_tokens=config.max_num_batched_tokens,
                block_size=config.block_size,
                n_threads=config.n_threads,
                n_threads_decode=config.n_threads,
                n_ubatch=config.n_ctx,
                n_gpu_layers=config.n_gpu_layers,
                prefix_caching=config.enable_prefix_caching,
                chunked_prefill=config.enable_chunked_prefill,
                kv_cache_type_k=config.kv_cache_type_k,
                kv_cache_type_v=config.kv_cache_type_v,
                flash_attn=config.flash_attn,
                speculative=config.enable_speculative,
                num_speculative_tokens=config.num_speculative_tokens if config.enable_speculative else 0,
                lora=config.lora,
                reranking=True,
            )
        registry: ModelRegistry = request.app.state.models
        engine, err = await _resolve_engine(registry, model)
        if err is not None:
            return err
        cfg = engine.config
        return ModelInfo(
            name=cfg.name,
            n_ctx=cfg.n_ctx,
            max_num_seqs=cfg.max_num_seqs,
            max_num_batched_tokens=cfg.max_num_batched_tokens,
            block_size=cfg.block_size,
            n_threads=cfg.n_threads,
            n_threads_decode=cfg.n_threads_decode or cfg.n_threads,
            n_ubatch=cfg.n_ubatch or cfg.max_num_batched_tokens,
            n_gpu_layers=cfg.n_gpu_layers,
            prefix_caching=cfg.enable_prefix_caching,
            chunked_prefill=cfg.enable_chunked_prefill,
            kv_cache_type_k=cfg.kv_cache_type_k,
            kv_cache_type_v=cfg.kv_cache_type_v,
            flash_attn=cfg.flash_attn,
            speculative=cfg.enable_speculative,
            num_speculative_tokens=cfg.num_speculative_tokens if cfg.enable_speculative else 0,
            lora=cfg.lora,
            embedding=False,
            n_embd=0,
        )

    @app.get("/stats")
    async def stats(request: Request, model: Optional[str] = None):
        if config.embedding:
            return {
                "mode": "embedding",
                "requests_total": request.app.state.embed_requests,
                "prompt_tokens_total": request.app.state.embed_tokens,
            }
        if config.reranking:
            return {
                "mode": "reranking",
                "requests_total": request.app.state.rerank_requests,
                "prompt_tokens_total": request.app.state.rerank_tokens,
            }
        registry: ModelRegistry = request.app.state.models
        engine, err = await _resolve_engine(registry, model)
        if err is not None:
            return err
        return engine.stats()

    @app.get("/metrics")
    async def metrics(request: Request, model: Optional[str] = None):
        if config.embedding:
            label = f'{{model="{config.name}"}}'
            body = (
                f"# TYPE llomo_embed_requests_total counter\n"
                f"llomo_embed_requests_total{label} {request.app.state.embed_requests}\n"
                f"# TYPE llomo_embed_tokens_total counter\n"
                f"llomo_embed_tokens_total{label} {request.app.state.embed_tokens}\n"
            )
            return PlainTextResponse(body, media_type="text/plain; version=0.0.4")
        if config.reranking:
            label = f'{{model="{config.name}"}}'
            body = (
                f"# TYPE llomo_rerank_requests_total counter\n"
                f"llomo_rerank_requests_total{label} {request.app.state.rerank_requests}\n"
                f"# TYPE llomo_rerank_tokens_total counter\n"
                f"llomo_rerank_tokens_total{label} {request.app.state.rerank_tokens}\n"
            )
            return PlainTextResponse(body, media_type="text/plain; version=0.0.4")
        registry: ModelRegistry = request.app.state.models
        engine, err = await _resolve_engine(registry, model)
        if err is not None:
            return err
        m = engine.metrics()
        return PlainTextResponse(
            _render_prometheus(m, model=engine.model_name),
            media_type="text/plain; version=0.0.4",
        )

    @app.post("/embed", response_model=EmbedResponse)
    async def embed(req: EmbedRequest, request: Request):
        if not config.embedding:
            return _wrong_mode("text generation (start with --embedding for /embed)")
        # First call here is what loads the model (see LazyRunner) — this
        # request pays for it, later ones don't.
        embedder = await request.app.state.embedder.get()
        # The forward pass is CPU-bound ctypes work — keep the event loop free.
        vectors, tokens = await run_in_threadpool(embedder.embed, req.input)
        request.app.state.embed_requests += 1
        request.app.state.embed_tokens += tokens
        return EmbedResponse(
            request_id=f"llomo-{uuid.uuid4().hex[:16]}",
            embeddings=vectors,
            dim=embedder.n_embd,
            usage=Usage(prompt_tokens=tokens),
        )

    @app.post("/rerank", response_model=RerankResponse)
    async def rerank(req: RerankRequest, request: Request):
        if not config.reranking:
            return _wrong_mode("text generation (start with --reranking for /rerank)")
        # First call here is what loads the model — same as /embed above.
        reranker = await request.app.state.reranker.get()
        # The forward pass is CPU-bound ctypes work — keep the event loop free.
        scores, tokens = await run_in_threadpool(reranker.score, req.query, req.documents)
        request.app.state.rerank_requests += 1
        request.app.state.rerank_tokens += tokens
        results = sorted(
            (RerankResult(index=i, score=s) for i, s in enumerate(scores)),
            key=lambda r: r.score,
            reverse=True,
        )
        return RerankResponse(
            request_id=f"llomo-{uuid.uuid4().hex[:16]}",
            results=results,
            usage=Usage(prompt_tokens=tokens),
        )

    @app.post("/generate")
    async def generate(req: GenerateRequest, request: Request):
        if config.embedding or config.reranking:
            return _wrong_mode("embeddings/reranking")
        registry: ModelRegistry = request.app.state.models
        engine, err = await _resolve_engine(registry, req.model)
        if err is not None:
            return err
        return await _run(engine, req, req.prompt, request, mode="generate")

    @app.post("/chat")
    async def chat(req: ChatRequest, request: Request):
        if config.embedding or config.reranking:
            return _wrong_mode("embeddings/reranking")
        registry: ModelRegistry = request.app.state.models
        engine, err = await _resolve_engine(registry, req.model)
        if err is not None:
            return err
        runner = engine.engine.runner
        prompt = format_messages(
            [m.model_dump() for m in req.messages],
            chat_template=runner.chat_template,
            bos_token=runner.bos_token_str,
            eos_token=runner.eos_token_str,
            architecture=runner.architecture,
        )
        # Halt if the model writes its EOS as literal text (a small-model
        # quirk) on top of the normal EOG handling.
        return await _run(
            engine,
            req,
            prompt,
            request,
            mode="chat",
            extra_stops=chat_stops(
                runner.eos_token_str,
                chat_template=runner.chat_template,
                architecture=runner.architecture,
            ),
        )

    return app


async def _run(
    engine: AsyncLLMEngine,
    req,
    prompt: str,
    request: Request,
    mode: str,
    extra_stops: list | None = None,
):
    request_id = f"llomo-{uuid.uuid4().hex[:16]}"
    params = _sampling_from(req)
    if extra_stops:
        # Merge with any user-supplied stops, de-duplicated, order preserved.
        params.stop = list(dict.fromkeys(params.stop + extra_stops))

    if req.stream:
        return StreamingResponse(
            _stream(engine, request_id, prompt, params, request),
            media_type="text/event-stream",
        )

    text_parts: list[str] = []
    last: RequestOutput = RequestOutput(request_id=request_id)
    async for out in engine.generate(request_id, prompt, params):
        if out.error:
            return JSONResponse(status_code=400, content={"error": out.error})
        text_parts.append(out.delta_text)
        last = out

    full = "".join(text_parts)
    usage = Usage(
        prompt_tokens=last.prompt_tokens,
        output_tokens=last.output_tokens,
        cached_tokens=last.cached_tokens,
    )
    if mode == "chat":
        return ChatResponse(
            request_id=request_id,
            model=engine.model_name,
            message=ChatResponseMessage(content=full),
            finish_reason=last.finish_reason,
            usage=usage,
        )
    return GenerateResponse(
        request_id=request_id,
        model=engine.model_name,
        text=full,
        finish_reason=last.finish_reason,
        usage=usage,
    )


async def _stream(
    engine: AsyncLLMEngine, request_id: str, prompt: str, params: SamplingParams, request: Request
) -> AsyncIterator[str]:
    try:
        async for out in engine.generate(request_id, prompt, params):
            if await request.is_disconnected():
                engine.abort(request_id)
                break
            delta = StreamDelta(
                request_id=request_id,
                model=engine.model_name,
                delta=out.delta_text,
                finished=out.finished,
                finish_reason=out.finish_reason,
                error=out.error,
            )
            yield f"data: {delta.model_dump_json()}\n\n"
            if out.finished:
                break
    finally:
        yield "data: [DONE]\n\n"
