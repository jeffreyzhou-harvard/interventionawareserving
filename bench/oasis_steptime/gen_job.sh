#!/usr/bin/env bash
# Cannon GPU job: generates the persona set every world is cut from (gen_profiles.py), with
# Qwen3-4B-Instruct-2507 on SGLang. Fits one gpu_test MIG 3g.20gb slice (fairshare-exempt).
# Needs setup_client_env.sh first (caches the model and BAAI/bge-m3). From the repo root:
#   printf 'gpu_test\n02:00:00\n4\n32G\n' | FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas gpu \
#       env GIT_REV=$(git rev-parse HEAD) bash bench/oasis_steptime/gen_job.sh
set -euo pipefail
HERE=bench/oasis_steptime
ENV=${ENV:-$HOME/envs/mw-smallville}
export OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
N=${N:-1500}; SIZES=${SIZES:-30,111}; MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
OUT=outputs/profiles/gen_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

# same JIT toolchain as job.sh
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
export PATH="$PATH:$CUDA_HOME/bin"
C=$HOME/.cache/mw-smallville
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1

echo "[gen] retrieval (bge-m3 on the GPU, before the server takes its memory)"
"$ENV/bin/python" "$HERE/gen_profiles.py" prompts --n "$N" --out "$OUT"

echo "[gen] starting SGLang"
"$ENV/bin/python" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port 30000 \
  --attention-backend triton --mem-fraction-static 0.88 --context-length 8192 \
  --random-seed 0 --enable-cache-report > "$OUT/sglang.log" 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
until curl -sf http://127.0.0.1:30000/health >/dev/null; do
  kill -0 $SRV 2>/dev/null || { echo "[gen] server died"; tail -20 "$OUT/sglang.log"; exit 1; }
  sleep 5
done
grep -m3 -E "max_total_num_tokens|max_running_requests" "$OUT/sglang.log" || true

echo "[gen] generating $N personas"
"$ENV/bin/python" "$HERE/gen_profiles.py" generate --n "$N" --model "$MODEL" --out "$OUT"
"$ENV/bin/python" "$HERE/gen_profiles.py" worlds --sizes "$SIZES" --out "$OUT"
echo "{\"git_rev\": \"${GIT_REV:-}\", \"job\": \"${SLURM_JOB_ID:-}\"}" > "$OUT/job_meta.json"
gzip -kf "$OUT/calls.jsonl" && gzip -t "$OUT/calls.jsonl.gz" && rm -f "$OUT/calls.jsonl"
du -sh "$OUT"
echo "[gen] done"
