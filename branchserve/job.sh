#!/usr/bin/env bash
# Slurm GPU job: runs one plan (branchserve/plans/*.json) with orchestrate.py on one A100 80 GB,
# 16 cores (3 for SGLang, 1 for the proxy, 12 for up to 8 OASIS clients), 64 GB RAM.
# Needs setup_client_env.sh and pack_stage.sh pack first. Run from the repo root:
#   GIT_REV=$(git rev-parse HEAD) PROFILES_DIR=outputs/profiles/gen_<jobid> bash branchserve/job.sh PLAN.json
# PROFILES_DIR is gen_job.sh's output (profiles_<n>.csv for every world size in the plan).
# Optional env: MW_RUN_DIR (resume a resumable run in its directory), MW_KEEP_PLAIN=1, OASIS_DIR.
# Output: outputs/pilot/<stage>_<plan>_<job id>/.
set -euo pipefail
PLAN=${1:?usage: job.sh PLAN.json}
HERE=branchserve
export OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
PROFILES_DIR=${PROFILES_DIR:?set PROFILES_DIR to a gen_job.sh output directory}
export PROFILES_DIR=$(realpath "$PROFILES_DIR")   # clients run from their block directory
STAGE=$(basename "$(dirname "$PLAN")")
# MW_RUN_DIR: resume a resumable (rounds) run in its first job's directory
RUN=${MW_RUN_DIR:-outputs/pilot/${STAGE}_$(basename "$PLAN" .json)_${SLURM_JOB_ID:-local}}
mkdir -p "$RUN"
# Sim DBs on node-local disk: OASIS commits to sqlite on every platform action, which is slow on
# a network file system. run_sim.py copies each DB to $RUN.
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
# Keep generated tokens out of the server's radix cache (sglang_hooks): in deterministic mode,
# decoded KV reused as a cache prefix changes later outputs.
export MW_SGL_NO_OUTPUT_INSERT=1
# Envs and model weights on node-local disk too (pack_stage.sh; falls back to the shared FS).
# MW_SGL_ENV: sglang 0.5.10.post1, torch 2.9.1+cu128, aiohttp. MW_CLIENT_ENV: OASIS client.
source "$HERE/pack_stage.sh"
T_STAGE=$(date +%s)
stage_all "$MW_LOCAL_DIR/stage"
cp "$MW_LOCAL_DIR/stage/stage.jsonl" "$RUN/stage.jsonl"
echo "[job] staged in $(( $(date +%s) - T_STAGE )) s: $(tr -d '\n' < "$RUN/stage.jsonl")"
ENV=$MW_SGL_ENV

# Toolchain for SGLang's JIT kernels (sm80): ninja from the venv, gcc 12 from Lmod, CUDA 12.9 nvcc,
# persistent kernel caches.
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load "${MW_GCC_MODULE:-gcc/12.2.0-fasrc01}" 2>/dev/null || true; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=${CUDA_HOME:-/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda}
export PATH="$PATH:$CUDA_HOME/bin"
C=${MW_KERNEL_CACHE:-$HOME/.cache/branchserve}
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1

# Time left in the allocation, so orchestrate.py drops items that would not finish.
DEADLINE=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
  left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)   # [D-]HH:MM:SS or MM:SS
  DEADLINE=$(python3 -c "
import sys; s = sys.argv[1].strip()
d, _, s = s.rpartition('-'); p = [int(x) for x in s.split(':')]
while len(p) < 3: p.insert(0, 0)
print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])" "$left" 2>/dev/null || true)
fi
echo "[job] plan $PLAN -> $RUN, deadline ${DEADLINE:-none} s"
"$ENV/bin/python" "$HERE/orchestrate.py" --plan "$PLAN" --out "$RUN" \
  ${DEADLINE:+--deadline-s "$DEADLINE"}

# Each file is compressed beside its original, which is removed only once the .gz tests whole;
# a job killed here leaves the plain file, which analyze.py reads when the .gz is not whole.
# MW_KEEP_PLAIN=1 (resumable runs): a later job appends to the same per-sim .jsonl files
if [ "${MW_KEEP_PLAIN:-0}" = 1 ]; then echo "[job] records kept uncompressed (MW_KEEP_PLAIN)"; else
echo "[job] compressing per-call records"
find "$RUN" \( -path "*/calls/*.jsonl" -o -path "*/contexts/*.jsonl" \
  -o -path "*/platform_actions/*.jsonl" -o -path "*/server_requests/*" \) -type f \
  ! -name "*.gz" -print0 |
  while IFS= read -r -d '' f; do
    gzip -kf "$f" && gzip -t "$f.gz" && rm -f "$f"
  done
fi
du -sh "$RUN"
echo "[job] done"
