#!/usr/bin/env bash
# Cannon CPU job: builds the OASIS client venv and caches the model weights for job.sh.
# Safe to rerun: skips what already exists.
#   - venv $CLIENT_ENV (Python 3.11): OASIS camel-ai/oasis@$OASIS_REV (--no-deps) plus
#     requirements-client.txt (the VM's working ~/.venvs/oasis, frozen 2026-10-31) and CPU torch.
#     SGLang stays in ManyWorldSim's ~/envs/mw-smallville, which also runs the proxy (aiohttp).
#   - model weights in the default HF cache.
# Run from the repo root: FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas cpu bash bench/oasis_steptime/setup_client_env.sh
set -euo pipefail
HERE=bench/oasis_steptime
UV=${UV:-$HOME/envs/mw-smallville-uv/bin/uv}
CLIENT_ENV=${CLIENT_ENV:-$HOME/envs/oasis-client}
OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
OASIS_REV=ca8caa52aeec21e0db30926797e765ad07e75015
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
T0=$(date +%s)
say() { echo "[setup $(( $(date +%s) - T0 ))s] $*"; }

if [ ! -d "$OASIS_DIR/.git" ]; then
  say "cloning OASIS"
  git clone -q https://github.com/camel-ai/oasis.git "$OASIS_DIR"
fi
git -C "$OASIS_DIR" checkout -q "$OASIS_REV"
say "OASIS at $(git -C "$OASIS_DIR" rev-parse --short HEAD)"

if [ ! -x "$CLIENT_ENV/bin/python" ]; then
  say "creating venv"
  "$UV" venv -q -p 3.11 "$CLIENT_ENV"
fi
export VIRTUAL_ENV=$CLIENT_ENV
say "installing torch (CPU) and requirements"
"$UV" pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
"$UV" pip install -q -r "$HERE/requirements-client.txt"
"$UV" pip install -q --no-deps -e "$OASIS_DIR"
"$CLIENT_ENV/bin/python" -c "import oasis, camel, torch; print('client ok', camel.__version__, torch.__version__)"

say "caching $MODEL"
"$HOME/envs/mw-smallville/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL'))"
say "caching BAAI/bge-m3 (gen_profiles.py retrieval)"
"$HOME/envs/mw-smallville/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('BAAI/bge-m3'))"
say "done"
