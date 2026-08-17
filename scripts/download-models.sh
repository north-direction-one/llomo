#!/bin/sh
#
# Downloads every GGUF the stack needs into $MODELS_DIR, then exits.
#
# Runs as the `models` init service in docker-compose.yml: llomo, llomo-embed
# and llomo-rerank all wait on it completing successfully, so the first
# `docker compose up` on a fresh VPS ends with the weights already on disk. Also
# runnable by hand:  MODELS_DIR=models sh scripts/download-models.sh
#
# Idempotent and resumable. For each entry it asks the CDN for the file's size
# and only downloads when the local copy is missing or a different size — so a
# re-run is a handful of HEAD requests, and an interrupted download resumes from
# where it stopped (curl -C -) instead of starting the multi-GB file over.
#
# LoRA adapters are deliberately NOT included: a locally-trained adapter is
# published nowhere, so it can't be fetched here. llomo simply skips a
# `--lora-models` catalog entry whose adapter file is absent.
#
set -eu

MODELS_DIR="${MODELS_DIR:-/models}"

# One entry per line: "<destination filename>|<url>".
#
# The destination stem is what llomo serves the model as (`gemma2-2b.gguf` ->
# "gemma2-2b"), so these names are load-bearing: they are what a client puts in
# the `model` field, and what LLOMO_LOAD_DEFAULT_MODEL names. Rename only in
# lockstep with whatever calls this server.
#
# Only three of these are needed by docker-compose.yml — the default generation
# model, the embedder and the reranker. The other two are small extras kept for
# quick A/B comparisons; drop the lines to skip ~2GB of download.
MANIFEST=$(cat <<'EOF'
gemma4-e2b-it-qat.gguf|https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf/resolve/main/gemma-4-E2B_q4_0-it.gguf
gemma2-2b.gguf|https://huggingface.co/bartowski/gemma-2-2b-it-GGUF/resolve/main/gemma-2-2b-it-Q4_K_M.gguf
gemma3-1b-it.gguf|https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf
nomic-embed-text-v1.5.f16.gguf|https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.f16.gguf
bge-reranker-v2-m3-Q8_0.gguf|https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-Q8_0.gguf
EOF
)

log() { printf '\033[1;35m[models]\033[0m %s\n' "$*"; }
err() { printf '\033[1;31m[models]\033[0m %s\n' "$*" >&2; }

# Size in bytes of a local file, or empty when it doesn't exist. `wc -c` rather
# than `stat`, whose flags differ between BusyBox, GNU and BSD.
local_size() { [ -f "$1" ] && wc -c < "$1" | tr -d ' ' || true; }

# Size the server reports for a URL, or empty if it won't say. Follows redirects
# to the CDN and takes the *last* Content-Length, since each hop sends its own.
remote_size() {
  curl -sIL --max-time 30 "$1" 2>/dev/null \
    | tr -d '\r' \
    | awk 'tolower($1) == "content-length:" { n = $2 } END { if (n) print n }'
}

mkdir -p "$MODELS_DIR"
log "target directory: $MODELS_DIR"

downloaded=0

# Fed by a here-doc, not a pipe: a piped `while` runs in a subshell, where a
# failed download's `exit 1` would kill only that subshell and let this script
# still report success.
while IFS='|' read -r name url; do
  [ -n "$name" ] || continue
  dest="$MODELS_DIR/$name"

  have=$(local_size "$dest")

  # Present means done. Never re-fetch over an existing file, even if upstream
  # now reports a different size: because downloads below land atomically, a
  # file sitting here is necessarily complete, so a size difference means it's
  # a deliberately different build — a quant you chose by hand, or a repo that
  # has since been re-uploaded. Silently replacing 1.6GB of someone's working
  # model with whatever the manifest points at today is not this script's call.
  # To force a refresh, delete the file and re-run.
  if [ -n "$have" ]; then
    log "$name — present ($have bytes), skipping"
    continue
  fi

  want=$(remote_size "$url")
  log "$name — downloading${want:+ ($want bytes)}"

  # Download beside the destination and rename only on success, so a killed
  # container never leaves a truncated .gguf that looks complete to llomo.
  # -C - resumes a previous partial; --fail turns an HTTP error into exit != 0.
  # -# because curl's default progress table is unreadable in `docker logs`,
  # but some sign of life beats 30 silent minutes on a slow connection.
  if ! curl -L --fail --retry 5 --retry-delay 5 --retry-connrefused -# \
        -C - -o "$dest.part" "$url"; then
    err "$name — download failed from $url"
    # The partial file is kept on purpose: --fail means curl wrote no error
    # body, so whatever is in it is good data, and the next run resumes from
    # there instead of starting a multi-GB transfer over.
    err "$name — keeping $(local_size "$dest.part") partial bytes; re-run to resume"
    exit 1
  fi

  got=$(local_size "$dest.part")
  if [ -n "$want" ] && [ "$got" != "$want" ]; then
    # Not resumable — a wrong-length complete transfer means the bytes are
    # suspect, so throw them away rather than resume onto a bad prefix.
    err "$name — size mismatch: got $got bytes, expected $want"
    rm -f "$dest.part"
    exit 1
  fi

  mv "$dest.part" "$dest"
  # The api and llomo containers run as non-root users off this shared volume.
  chmod a+r "$dest"
  log "$name — done ($got bytes)"
  downloaded=$((downloaded + 1))
done <<EOF
$MANIFEST
EOF

log "ready — $(find "$MODELS_DIR" -maxdepth 1 -name '*.gguf' | wc -l | tr -d ' ') model(s) in $MODELS_DIR, $downloaded fetched this run"
