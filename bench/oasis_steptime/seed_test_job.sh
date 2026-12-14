#!/usr/bin/env bash
# gpu_test job for seed_test.py (seeded sampling on a normal SGLang server; Michelle 2026-12-14). One MIG slice.
# Run from the repo root, e.g.
#   printf 'gpu_test\n03:00:00\n7\n60G\n' | FAS_EXEMPT_ONLY=1 FAS_NODEPS=1 fas gpu env GIT_REV=<rev> \
#       bash bench/oasis_steptime/seed_test_job.sh
# Outputs: $MW_RUN_DIR (default netscratch ias/seed_test_<job id>): prompts.json, one folder per config, report.json.
set -euo pipefail
HERE=bench/oasis_steptime
RUN=${MW_RUN_DIR:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/seed_test_${SLURM_JOB_ID:-local}}
CALLS=${CALLS:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_fullsys/s0/sys/calls/allsys.r0.*.jsonl}
mkdir -p "$RUN"
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
source "$HERE/pack_stage.sh"
stage_all "$MW_LOCAL_DIR/stage"
cp "$MW_LOCAL_DIR/stage/stage.jsonl" "$RUN/stage.jsonl"
ENV=$MW_SGL_ENV
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
export PATH="$PATH:$CUDA_HOME/bin"
C=$HOME/.cache/mw-smallville
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1
# frozen set-up
mkdir -p "$RUN/setup"
cp "$HERE/seed_test.py" "$HERE/seed_test_job.sh" "$RUN/setup/"; cp -r "$HERE/sglang_hooks" "$RUN/setup/"
{ echo "GIT_REV=${GIT_REV:-unknown} CALLS=$CALLS"; nvidia-smi -L; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } > "$RUN/setup/setup.txt" 2>&1 || true
[ -s "$RUN/prompts.json" ] || "$ENV/bin/python" "$HERE/seed_test.py" extract --calls "$CALLS" --out "$RUN/prompts.json"
"$ENV/bin/python" "$HERE/seed_test.py" run --prompts "$RUN/prompts.json" --out "$RUN" ${CONFIGS:+--configs "$CONFIGS"}
echo "[seed_test] done: $RUN/report.json"
