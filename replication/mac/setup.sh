#!/usr/bin/env bash
# Cannon CPU job: prepares the MAC replication. Safe to rerun: skips what exists.
#   - MAC (renqibing/MultiAgent4Collusion) at b6daeff in $MAC_SRC, with mac.patch applied
#     (per-call logprob records; recommender model path from MAC_TWHIN_PATH).
#   - client venv $MAC_ENV (Python 3.11): MAC's poetry.lock pins (requirements-lock.txt) plus
#     torch 2.4.1 (CUDA build: MAC runs twhin-bert on the GPU when one is visible).
#   - server venv $VLLM_ENV: vLLM $VLLM_VERSION (MAC does not pin a vLLM version).
#   - weights in $HF_HOME: Qwen/Qwen2.5-7B-Instruct, Twitter/twhin-bert-base.
# Venvs, weights and the uv cache live on netscratch ($MAC_ROOT): home had 9.9 GB free (2026-11-04).
# Run from the repo root:
#   printf 'test\n02:00:00\n4\n16G\n' | FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas cpu bash replication/mac/setup.sh
set -euo pipefail
HERE=replication/mac
UV=${UV:-$HOME/envs/mw-smallville-uv/bin/uv}
MAC_ROOT=${MAC_ROOT:-/n/netscratch/hoffman_lab/Lab/$USER/mac}
export HF_HOME=${HF_HOME:-$MAC_ROOT/hf} UV_CACHE_DIR=${UV_CACHE_DIR:-$MAC_ROOT/uv-cache}
mkdir -p "$MAC_ROOT" "$HF_HOME" "$UV_CACHE_DIR"
MAC_SRC=${MAC_SRC:-$MAC_ROOT/src/mac-b6daeff}
MAC_REV=b6daeff
MAC_ENV=${MAC_ENV:-$MAC_ROOT/envs/mac-client}
VLLM_ENV=${VLLM_ENV:-$MAC_ROOT/envs/vllm-mac}
VLLM_VERSION=${VLLM_VERSION:-0.8.5.post1}
# vLLM 0.8.5 requires transformers>=4.51.1 with no upper bound; transformers 5.x breaks its
# tokenizer wrapper (pilot 57897504, 2026-11-05). 4.51.3 was current at vLLM 0.8.5's release.
VLLM_TRANSFORMERS=${VLLM_TRANSFORMERS:-4.51.3}
T0=$(date +%s)
say() { echo "[setup $(( $(date +%s) - T0 ))s] $*"; }

if [ ! -d "$MAC_SRC/.git" ]; then
  say "cloning MAC"
  git clone -q https://github.com/renqibing/MultiAgent4Collusion.git "$MAC_SRC"
fi
# Reset tracked files and apply the current mac.patch, so a revised patch replaces the old one.
git -C "$MAC_SRC" checkout -q -f "$MAC_REV"
git -C "$MAC_SRC" clean -q -fd oasis scripts
MAC_PATCH=${MAC_PATCH:-mac.patch}   # mac_s2.patch for setup S2 (job.sh); give that checkout its own MAC_SRC
git -C "$MAC_SRC" apply "$PWD/$HERE/$MAC_PATCH"
git -C "$MAC_SRC" add -N .          # so job.sh's check sees a patch's new files
say "MAC at $(git -C "$MAC_SRC" rev-parse --short HEAD), $MAC_PATCH applied"
git -C "$MAC_SRC" diff --stat

if [ ! -x "$MAC_ENV/bin/python" ]; then
  say "creating client venv"
  "$UV" venv -q -p 3.11 "$MAC_ENV"
fi
say "installing client packages"
VIRTUAL_ENV=$MAC_ENV "$UV" pip install -q torch==2.4.1
VIRTUAL_ENV=$MAC_ENV "$UV" pip install -q -r "$HERE/requirements-lock.txt"
"$MAC_ENV/bin/python" -c "import camel, openai, transformers, torch; print('client ok', camel.__version__, openai.__version__, transformers.__version__, torch.__version__)"

if [ ! -x "$VLLM_ENV/bin/python" ]; then
  say "creating vLLM venv"
  "$UV" venv -q -p 3.11 "$VLLM_ENV"
fi
say "installing vLLM packages"
# setuptools: uv venvs lack it and triton imports it when vLLM's engine starts (smoke job 57901424).
VIRTUAL_ENV=$VLLM_ENV "$UV" pip install -q "vllm==$VLLM_VERSION" "transformers==$VLLM_TRANSFORMERS" setuptools
"$VLLM_ENV/bin/python" -c "import setuptools, triton.runtime.build, vllm, torch, transformers; print('vllm ok', vllm.__version__, torch.__version__, 'transformers', transformers.__version__)"

# camel counts tokens with tiktoken (cl100k / o200k), which downloads its encodings on first use.
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$MAC_ROOT/tiktoken}
mkdir -p "$TIKTOKEN_CACHE_DIR"
"$MAC_ENV/bin/python" -c "import tiktoken; [tiktoken.get_encoding(e) for e in ('cl100k_base','o200k_base')]; print('tiktoken cached')"

for m in Qwen/Qwen2.5-7B-Instruct Twitter/twhin-bert-base; do
  say "caching $m"
  "$MAC_ENV/bin/python" -c "from huggingface_hub import snapshot_download as s; print(s('$m'))"
done
# vLLM's own tokenizer path (what crashed pilot 57897504), offline, as the job runs it.
HF_HUB_OFFLINE=1 "$VLLM_ENV/bin/python" -c "from vllm.transformers_utils.tokenizer import get_tokenizer; t=get_tokenizer('Qwen/Qwen2.5-7B-Instruct'); print('vllm tokenizer ok', type(t).__name__, len(t))"
say "done"
