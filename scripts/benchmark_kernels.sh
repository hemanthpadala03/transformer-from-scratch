#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m nanoforge.cli bench --sizes "${1:-1024,2048,4096,8192}"
