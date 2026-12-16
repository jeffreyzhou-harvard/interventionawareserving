#!/usr/bin/env bash
# CPU job: builds the OASIS client venv and caches the model weights for job.sh. Safe to rerun.
#   - venv $CLIENT_ENV (Python 3.11): OASIS camel-ai/oasis@$OASIS_REV (--no-deps) plus
#     requirements-client.txt and CPU torch. SGLang (which also runs the proxy) lives in a
#     separate env, $MW_SGL_ENV (requirements-server.txt).
#   - Qwen3-4B-Instruct-2507 and BAAI/bge-m3 in the default HF cache.
# Env: UV (uv binary), CLIENT_ENV, OASIS_DIR, MODEL. Run from the repo root:
#   bash branchserve/setup_client_env.sh
set -euo pipefail
HERE=branchserve
UV=${UV:-uv}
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
"${MW_SGL_ENV:?set MW_SGL_ENV to the SGLang env}/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL'))"
say "caching BAAI/bge-m3 (gen_profiles.py retrieval)"
"${MW_SGL_ENV:?set MW_SGL_ENV to the SGLang env}/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('BAAI/bge-m3'))"
say "done"
