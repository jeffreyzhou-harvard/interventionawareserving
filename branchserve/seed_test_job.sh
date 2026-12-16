#!/usr/bin/env bash
# Slurm GPU job (one MIG slice or A100, 7 cores, 60 GB RAM): seed_test.py, seeded sampling on a
# normal (non-deterministic) SGLang server. Run from the repo root:
#   GIT_REV=$(git rev-parse HEAD) bash branchserve/seed_test_job.sh
# Env: CALLS (glob of call records to take prompts from; default job 64557587's shard 0),
# MW_RUN_DIR (output dir), CONFIGS (optional subset). Needs pack_stage.sh pack first.
# Outputs in $MW_RUN_DIR: prompts.json, one folder per config, report.json, setup/.
set -euo pipefail
HERE=branchserve
RUN=${MW_RUN_DIR:-outputs/seed_test_${SLURM_JOB_ID:-local}}
CALLS=${CALLS:?set CALLS to a glob of proxy call records, e.g. <BranchServe run>/s0/sys/calls/allsys.r0.*.jsonl}
mkdir -p "$RUN"
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
source "$HERE/pack_stage.sh"
stage_all "$MW_LOCAL_DIR/stage"
cp "$MW_LOCAL_DIR/stage/stage.jsonl" "$RUN/stage.jsonl"
ENV=$MW_SGL_ENV
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load "${MW_GCC_MODULE:-gcc/12.2.0-fasrc01}" 2>/dev/null || true; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=${CUDA_HOME:-/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda}
export PATH="$PATH:$CUDA_HOME/bin"
C=${MW_KERNEL_CACHE:-$HOME/.cache/branchserve}
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1
# record the set-up beside the results
mkdir -p "$RUN/setup"
cp "$HERE/seed_test.py" "$HERE/seed_test_job.sh" "$RUN/setup/"; cp -r "$HERE/sglang_hooks" "$RUN/setup/"
{ echo "GIT_REV=${GIT_REV:-unknown} CALLS=$CALLS"; nvidia-smi -L; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > "$RUN/setup/setup.txt" 2>&1 || true
[ -s "$RUN/prompts.json" ] || "$ENV/bin/python" "$HERE/seed_test.py" extract --calls "$CALLS" --out "$RUN/prompts.json"
"$ENV/bin/python" "$HERE/seed_test.py" run --prompts "$RUN/prompts.json" --out "$RUN" ${CONFIGS:+--configs "$CONFIGS"}
echo "[seed_test] done: $RUN/report.json"
