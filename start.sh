#!/usr/bin/env bash
#
# llomo — one command to boot the server.
#
#   ./start.sh
#
# It creates an isolated virtualenv, installs dependencies (including
# llama-cpp-python, preferring a prebuilt CPU wheel and falling back to a source
# build), downloads a small default model on first run, then serves.
#
# Override anything via environment variables, e.g.:
#   LLOMO_MODEL=/path/to/model.gguf LLOMO_PORT=9000 ./start.sh
#   LLOMO_N_CTX=4096 LLOMO_MAX_NUM_SEQS=8 ./start.sh
#
set -euo pipefail

cd "$(dirname "$0")"
ROOT="$(pwd)"
VENV="$ROOT/.venv"
MODELS_DIR="$ROOT/models"

log() { printf '\033[1;36m[start]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[start]\033[0m %s\n' "$*" >&2; }

# --- pick a Python (prefer 3.12: best wheel coverage for llama-cpp-python) ---
pick_python() {
  for cand in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$cand" >/dev/null 2>&1; then echo "$cand"; return 0; fi
  done
  return 1
}
PY="$(pick_python)" || { err "no python3 found"; exit 1; }
log "using $($PY --version 2>&1) at $(command -v "$PY")"

# --- virtualenv ---
if [ ! -d "$VENV" ]; then
  log "creating virtualenv at .venv"
  "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip wheel setuptools >/dev/null

# --- core dependencies ---
log "installing dependencies"
python -m pip install -r requirements.txt >/dev/null

# --- detect accelerator (CPU / Metal / CUDA) ---
# Override with LLOMO_ACCEL=cpu|metal|cuda. CUDA wheel tag via LLOMO_CUDA=cu124.
detect_accel() {
  if [ -n "${LLOMO_ACCEL:-}" ]; then echo "$LLOMO_ACCEL"; return; fi
  local os arch
  os="$(uname -s)"; arch="$(uname -m)"
  if [ "$os" = "Darwin" ] && [ "$arch" = "arm64" ]; then echo "metal"; return; fi
  if command -v nvidia-smi >/dev/null 2>&1; then echo "cuda"; return; fi
  echo "cpu"
}
ACCEL="$(detect_accel)"
CUDA_TAG="${LLOMO_CUDA:-cu124}"
log "detected accelerator: $ACCEL (override with LLOMO_ACCEL=cpu|metal|cuda)"

# --- llama-cpp-python (prebuilt wheel for the accelerator, else source build) ---
if ! python -c "import llama_cpp" 2>/dev/null; then
  case "$ACCEL" in
    metal) WHEEL_INDEX="https://abetlen.github.io/llama-cpp-python/whl/metal"; CMAKE_ARGS="-DGGML_METAL=on" ;;
    cuda)  WHEEL_INDEX="https://abetlen.github.io/llama-cpp-python/whl/$CUDA_TAG"; CMAKE_ARGS="-DGGML_CUDA=on" ;;
    *)     WHEEL_INDEX="https://abetlen.github.io/llama-cpp-python/whl/cpu"; CMAKE_ARGS="" ;;
  esac
  log "installing llama-cpp-python ($ACCEL prebuilt wheel)"
  if ! python -m pip install llama-cpp-python --prefer-binary --extra-index-url "$WHEEL_INDEX"; then
    log "prebuilt wheel unavailable; building from source ($ACCEL)"
    if ! command -v cmake >/dev/null 2>&1; then
      if command -v brew >/dev/null 2>&1; then
        log "installing cmake via Homebrew"
        brew install cmake
      else
        err "cmake is required to build llama-cpp-python from source. Install it and re-run."
        exit 1
      fi
    fi
    CMAKE_ARGS="$CMAKE_ARGS" python -m pip install llama-cpp-python --no-binary llama-cpp-python
  fi
fi

# On a GPU build, default to offloading all layers unless the user chose a count.
if [ "$ACCEL" != "cpu" ] && [ -z "${LLOMO_N_GPU_LAYERS:-}" ]; then
  export LLOMO_N_GPU_LAYERS="auto"
  log "GPU build detected — offloading all layers (set LLOMO_N_GPU_LAYERS=N for partial, e.g. on a weak GPU)"
fi

# --- default model on first run ---
# Only when there is nothing to serve at all. Generation mode is multi-model:
# it serves every .gguf in --models-dir and never looks at LLOMO_MODEL, so a
# populated models/ directory means we're ready even if the historical default
# filename (model.gguf) isn't one of them. Downloading it anyway would pull
# hundreds of MB nobody asked for on every checkout that keeps its own models.
: "${LLOMO_MODEL:=$MODELS_DIR/model.gguf}"
export LLOMO_MODEL
have_any_model=false
if [ -d "$MODELS_DIR" ] && [ -n "$(find "$MODELS_DIR" -maxdepth 1 -name '*.gguf' -print -quit)" ]; then
  have_any_model=true
fi
if [ ! -f "$LLOMO_MODEL" ] && [ "$have_any_model" = false ]; then
  mkdir -p "$MODELS_DIR"
  MODEL_URL="${LLOMO_MODEL_URL:-https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf}"
  log "no model found — downloading a small default (Qwen2.5-0.5B-Instruct, ~400MB)"
  log "  set LLOMO_MODEL to use your own .gguf and skip this"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail -o "$LLOMO_MODEL" "$MODEL_URL"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$LLOMO_MODEL" "$MODEL_URL"
  else
    err "need curl or wget to download the default model"
    exit 1
  fi
fi

# --- serve ---
log "starting llomo server"
exec python -m llomo "$@"
