#!/usr/bin/env bash
# End-to-end Track A pass against a running server: two worlds, overlap analysis, decision rule.
#   scripts/launch_server.sh configs/server/dev_qwen2.5-1.5b.yaml   # in another terminal
#   scripts/track_a_demo.sh [agents] [steps]
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
SERVER=${SERVER:-http://localhost:8001}
AGENTS=${1:-30}
STEPS=${2:-4}
OUT=${OUT:-runs/track_a_$(date +%Y%m%d_%H%M%S)}
python -m iaserve.sim.run_branches --server "$SERVER" --model "$MODEL" --agents "$AGENTS" --steps "$STEPS" \
  --branches baseline,warning_label --mode sequential --out "$OUT"
python -m iaserve.overlap.analyze --donor "$OUT/branch_0.jsonl" --receiver "$OUT/branch_1.jsonl" \
  --tokenizer "$MODEL" --out "$OUT/overlap" --plot
