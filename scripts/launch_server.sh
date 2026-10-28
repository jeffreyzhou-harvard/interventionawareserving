#!/usr/bin/env bash
# Launch the vendored engine with a YAML config from configs/server (extra flags are passed through).
#   scripts/launch_server.sh configs/server/dev_sibling_qwen2.5-1.5b.yaml [--port 8002 ...]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:?usage: scripts/launch_server.sh <config.yaml> [extra sglang flags]}
shift
exec python -m sglang.launch_server --config "$CONFIG" "$@"
