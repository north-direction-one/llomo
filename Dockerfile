# ── llomo inference server ────────────────────────────────────────────
# One image, three roles. Which one a container plays is decided purely by
# environment variables (see llomo/config.py), so one compose file can run the
# same image three times:
#
#   generation  LLOMO_MODELS_DIR + LLOMO_LOAD_DEFAULT_MODEL   -> POST /chat
#   embedding   LLOMO_EMBEDDING=1 + LLOMO_MODEL               -> POST /embed
#   reranking   LLOMO_RERANKING=1 + LLOMO_MODEL               -> POST /rerank
#
# The .gguf weights are NOT baked in — mount them at LLOMO_MODELS_DIR (a bind
# mount, or a volume filled by an init container). That keeps the image ~1GB
# instead of ~8GB and means swapping a model doesn't rebuild it.

# ── Build stage ───────────────────────────────────────────────────────
# Carries the toolchain so llama-cpp-python can fall back to a source build on
# platforms the prebuilt wheel index doesn't cover (notably arm64 VPSes).
FROM python:3.12-slim AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git \
    && rm -rf /var/lib/apt/lists/*

# A venv (not --user or the system site-packages) so the runtime stage can pick
# the whole dependency tree up with a single COPY.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt

# llama-cpp-python is installed separately from requirements.txt because it
# needs its own wheel index — same reasoning as start.sh, which does this dance
# for local development.
#
# For an NVIDIA host, build with:
#   --build-arg LLAMA_WHEEL_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cu124
#   --build-arg LLAMA_CMAKE_ARGS=-DGGML_CUDA=on
# and set LLOMO_N_GPU_LAYERS=auto on the containers (the CUDA runtime libraries
# must be present in the runtime stage too — swap the runtime base image).
ARG LLAMA_WHEEL_INDEX=https://abetlen.github.io/llama-cpp-python/whl/cpu
ARG LLAMA_CMAKE_ARGS=""
RUN pip install llama-cpp-python --prefer-binary --extra-index-url "$LLAMA_WHEEL_INDEX" \
    || (echo "[llomo] no prebuilt wheel for this platform — building from source" \
        && CMAKE_ARGS="$LLAMA_CMAKE_ARGS" pip install llama-cpp-python --no-binary llama-cpp-python)

# ── Runtime stage ─────────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# libgomp1: llama.cpp's OpenMP runtime, linked by the wheel but not shipped in
# the slim base. curl: the compose healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY llomo ./llomo

# Non-root. The mounted models directory only ever needs to be readable by this
# user — llomo never writes weights.
RUN useradd --system --uid 10001 --no-create-home llomo
USER llomo

# Defaults shared by all three roles; each service overrides what it needs.
ENV LLOMO_HOST=0.0.0.0 \
    LLOMO_PORT=8000 \
    LLOMO_MODELS_DIR=/models

EXPOSE 8000
CMD ["python", "-m", "llomo"]
