"""Request/response schemas for llomo's native HTTP API.

Deliberately *not* OpenAI-shaped: llomo exposes its own compact contract. The
sampling fields are shared by both endpoints via :class:`SamplingFields`.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class SamplingFields(BaseModel):
    model: Optional[str] = Field(
        None, description="Model to serve this request. Omit to use the server's default."
    )
    max_tokens: int = 128
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 40
    min_p: float = 0.05
    repeat_penalty: float = 1.1
    seed: Optional[int] = None
    stop: Optional[List[str]] = None
    ignore_eos: bool = False
    stream: bool = False


class GenerateRequest(SamplingFields):
    prompt: str = Field(..., description="Raw prompt text to complete.")


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"] = "user"
    content: str = ""


class ChatRequest(SamplingFields):
    messages: List[ChatMessage] = Field(..., min_length=1)


class Usage(BaseModel):
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


class GenerateResponse(BaseModel):
    request_id: str
    model: str
    text: str
    finish_reason: Optional[str] = None
    usage: Usage


class ChatResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatResponse(BaseModel):
    request_id: str
    model: str
    message: ChatResponseMessage
    finish_reason: Optional[str] = None
    usage: Usage


class EmbedRequest(BaseModel):
    input: List[str] = Field(..., min_length=1, max_length=128,
                             description="Texts to embed (each truncated to n_ctx tokens).")


class EmbedResponse(BaseModel):
    request_id: str
    embeddings: List[List[float]]
    dim: int
    usage: Usage


class RerankRequest(BaseModel):
    query: str = Field(..., description="The search query.")
    documents: List[str] = Field(
        ..., min_length=1, max_length=128,
        description="Candidate documents to score against the query (each truncated to n_ctx tokens).",
    )


class RerankResult(BaseModel):
    index: int = Field(..., description="Position of this document in the request's `documents` list.")
    score: float = Field(..., description="Relevance score in [0, 1], sigmoid of the model's raw logit.")


class RerankResponse(BaseModel):
    request_id: str
    # Sorted by score descending, so callers can take a top-k slice directly.
    results: List[RerankResult]
    usage: Usage


class StreamDelta(BaseModel):
    request_id: str
    model: str = ""
    delta: str = ""
    finished: bool = False
    finish_reason: Optional[str] = None
    error: Optional[str] = None


class ModelsList(BaseModel):
    available: List[str]
    loaded: List[str]
    default: Optional[str] = None


class UnloadRequest(BaseModel):
    """`POST /models/unload` — free a resident model's memory."""

    #: Model to unload; the instance default when omitted.
    model: Optional[str] = None
    #: Unload even with requests in flight (they end mid-stream). Off by
    #: default: a caller reclaiming idle memory should lose the race to a
    #: user who is actively generating, not the other way round.
    force: bool = False


class UnloadResponse(BaseModel):
    #: False when the model was already not resident, or was busy and `force`
    #: was not set — check `busy` to tell those apart.
    unloaded: bool
    #: True when the request was refused because the model had work in flight.
    busy: bool = False
    #: What is still resident afterwards.
    loaded: List[str] = []


class ModelInfo(BaseModel):
    name: str
    n_ctx: int
    max_num_seqs: int
    max_num_batched_tokens: int
    block_size: int
    n_threads: int
    # Decode runs on fewer threads than prefill, and the micro-batch is smaller
    # than the batch budget — both deliberate (see EngineConfig), so report them
    # rather than let `n_threads`/`max_num_batched_tokens` imply otherwise.
    n_threads_decode: int = 0
    n_ubatch: int = 0
    n_gpu_layers: int = 0
    prefix_caching: bool
    chunked_prefill: bool
    kv_cache_type_k: str = "f16"
    kv_cache_type_v: str = "f16"
    flash_attn: bool = False
    speculative: bool = False
    num_speculative_tokens: int = 0
    lora: Optional[str] = None
    # Embedding mode (``--embedding``): serves POST /embed, no generation.
    embedding: bool = False
    n_embd: int = 0
    # Reranking mode (``--reranking``): serves POST /rerank, no generation.
    reranking: bool = False
