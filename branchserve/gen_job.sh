#!/usr/bin/env bash
# Slurm GPU job: generates the persona set every world is cut from (gen_profiles.py), with
# Qwen3-4B-Instruct-2507 on SGLang. Fits a 20 GB GPU (e.g. an A100 MIG 3g.20gb slice), 4 cores, 32 GB RAM.
# Needs setup_client_env.sh first (caches the model and BAAI/bge-m3). Run from the repo root:
#   GIT_REV=$(git rev-parse HEAD) bash branchserve/gen_job.sh
# Env: N personas (1500), SIZES world sizes (30,111), MODEL, ENV (SGLang venv), OASIS_DIR.
# Output: outputs/profiles/gen_<job id>/ (profiles_<n>.csv per size, calls.jsonl.gz, sglang.log).
set -euo pipefail
HERE=branchserve
ENV=${MW_SGL_ENV:?set MW_SGL_ENV to the SGLang env (requirements-server.txt)}
export OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
N=${N:-1500}; SIZES=${SIZES:-30,111}; MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
OUT=outputs/profiles/gen_${SLURM_JOB_ID:-local}
mkdir -p "$OUT"

# same JIT toolchain as job.sh
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load "${MW_GCC_MODULE:-gcc/12.2.0-fasrc01}" 2>/dev/null || true; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=${CUDA_HOME:-/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda}
export PATH="$PATH:$CUDA_HOME/bin"
C=${MW_KERNEL_CACHE:-$HOME/.cache/branchserve}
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
