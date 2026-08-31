#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m nanoforge.cli generate \
  --checkpoint "${1:-checkpoints/ckpt.pt}" \
  --prompt "${2:-ROMEO:}" \
  --max-new-tokens "${3:-200}" \
  --top-k 40
