#!/usr/bin/env bash
#
# Double-click launcher (macOS) for the llomo inference server.
#
#   Finder → double-click "start-llomo.command" → Terminal opens and runs it.
#
# Starts llomo with gemma4-e2b-it-qat as the default resident model, plus the
# customer-support LoRA variant (built on gemma2-2b) available on demand (see
# llomo/README.md, "LoRA adapters"). Edit the flags below to change what's loaded.
#
set -euo pipefail
cd "$(dirname "$0")"

./start.sh \
  --load-default-model gemma4-e2b-it-qat \
  --no-prefix-caching \
  --lora-models "gemma2-2b-customer-support=gemma2-2b:models/loras/customer-support-adapter.gguf"

# Keep the window open if start.sh exits (error, or Ctrl+C) so you can read
# what happened before the Terminal window would otherwise auto-close.
echo
read -n 1 -s -r -p "llomo stopped. Press any key to close this window..."
