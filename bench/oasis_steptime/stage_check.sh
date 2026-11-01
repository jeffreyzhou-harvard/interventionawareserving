#!/usr/bin/env bash
# Checks pack_stage.sh on a Cannon node: stages the packs to node-local disk, then times a cold
# import of SGLang and of the OASIS client from the staged envs and from the NFS originals.
# With SERVER=1 (needs a GPU) it also starts the SGLang server from the staged env and model,
# to show the start-up time and whether the JIT kernel caches still hit from the new path, and
# then, on a deliberately small KV pool, runs kv_check.py: it overflows the pool and checks that
# sglang_hooks recorded the admission refusals, evictions and retractions (kv_*.jsonl).
#   FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas cpu bash bench/oasis_steptime/stage_check.sh
#   printf 'gpu_test\n00:40:00\n4\n32G\n' | FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas gpu env SERVER=1 bash bench/oasis_steptime/stage_check.sh
set -euo pipefail
HERE=bench/oasis_steptime
L=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_check_${SLURM_JOB_ID:-local}
trap 'rm -rf "$L"' EXIT
source "$HERE/pack_stage.sh"
t=$(date +%s); stage_all "$L/stage"; echo "[check] staged in $(( $(date +%s) - t )) s"; cat "$L/stage/stage.jsonl"
imp() { local t0 rc=0; t0=$(date +%s.%N); "$1/bin/python" -c "$2" > "$L/imp.log" 2>&1 || rc=$?
        python3 -c "import sys; print(f'[check] {sys.argv[1]}: {float(sys.argv[2]) - float(sys.argv[3]):.1f} s')" "$3" "$(date +%s.%N)" "$t0"
        [ $rc = 0 ] || { echo "[check] FAILED ($rc): $3"; tail -5 "$L/imp.log"; }; }
# local first, so the NFS timing is not helped by a page cache the local run warmed (and vice versa)
imp "$MW_SGL_ENV" "import sglang.srt.entrypoints.http_server" "sglang import, $MW_SGL_ENV"
imp "$HOME/envs/mw-smallville" "import sglang.srt.entrypoints.http_server" "sglang import, NFS"
imp "$MW_CLIENT_ENV" "import oasis, camel, torch" "client import, $MW_CLIENT_ENV"
imp "$HOME/envs/oasis-client" "import oasis, camel, torch" "client import, NFS"
if [ "${SERVER:-0}" = 1 ]; then
  export PATH="$MW_SGL_ENV/bin:$PATH"
  set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
  export CC=$(command -v gcc) CXX=$(command -v g++)
  export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda PATH="$PATH:/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda/bin"
  C=$HOME/.cache/mw-smallville
  export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
  export HF_HUB_OFFLINE=1 HF_HUB_CACHE=$MW_HF_HUB_CACHE SGLANG_LOG_MS=1
  export MW_SGL_HOOK_DIR=$L/hooks PYTHONPATH=$PWD/$HERE/sglang_hooks
  # the deterministic flags of the pilot's main blocks (make_plans.py base), sized for a MIG slice
  t=$(date +%s)
  "$MW_SGL_ENV/bin/python" -m sglang.launch_server --model-path Qwen/Qwen3-4B-Instruct-2507 \
    --host 127.0.0.1 --port 30123 --attention-backend triton --enable-deterministic-inference \
    --mem-fraction-static 0.85 --context-length 16384 --max-total-tokens 20000 \
    --decode-log-interval 1 > "$L/sglang.log" 2>&1 &
  pid=$!
  until curl -sf http://127.0.0.1:30123/health >/dev/null; do
    kill -0 $pid 2>/dev/null || { echo "[check] server died"; tail -30 "$L/sglang.log"; exit 1; }
    sleep 2
  done
  echo "[check] server ready in $(( $(date +%s) - t )) s (staged env and model)"
  grep -E "Load weight end|Capture cuda graph end|compil|JIT|max_total_num_tokens" "$L/sglang.log" | cut -c1-200 | head -20
  rc=0; "$MW_SGL_ENV/bin/python" "$HERE/kv_check.py" --server http://127.0.0.1:30123 --hook-dir "$L/hooks" || rc=$?
  grep -c "Retract requests" "$L/sglang.log" | sed 's/^/[check] sglang.log retract lines: /'
  mkdir -p outputs/stage_check_${SLURM_JOB_ID:-local}; cp -r "$L/hooks" "$L/sglang.log" outputs/stage_check_${SLURM_JOB_ID:-local}/
  kill $pid; wait $pid 2>/dev/null || true
  [ $rc = 0 ] || { echo "[check] kv_check failed"; exit 1; }
fi
echo "[check] done"
