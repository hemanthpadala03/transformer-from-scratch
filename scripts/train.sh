#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m nanoforge.cli train --config "${1:-configs/tiny_shakespeare.yaml}"
