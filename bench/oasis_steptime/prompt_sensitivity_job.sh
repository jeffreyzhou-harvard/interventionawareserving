#!/usr/bin/env bash
# Cannon GPU job (Michelle submits): do agents act the same when their prompt changes slightly?
# prompt_sensitivity.py on one block's recorded calls: pairs (offline, real cross-branch pairs),
# then run (controlled edits of recorded prompts, sent cold to SGLang started from the plan's base
# server flags with the radix cache off), then report. Outputs in $OUT (default
# BLOCK/prompt_sensitivity_<jobid>): pairs.txt, run.log, results.jsonl.gz, plan.json, report.txt.
#
# Size it first on a login node (no GPU; prints requests and estimated prompt tokens):
#   python bench/oasis_steptime/prompt_sensitivity.py run BLOCK --server x --out /tmp/ps --n 60 --dry-run
# Then, from the repo root (partition, time, cores, mem), e.g. on the w250 systems test's evpf block:
#   printf 'gpu_test\n04:00:00\n8\n64G\n' | FAS_NODEPS=1 fas gpu env N=60 \
#       bash bench/oasis_steptime/prompt_sensitivity_job.sh /n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_sys_a/evpf
# Env: N base prompts (60), CONC requests in flight (8), ARM (iso_int), PLAN (plans/w250/systems.json:
# model and base server flags), EDITS (comma list, default all), OUT.
set -euo pipefail
BLOCK=$(realpath "${1:?usage: prompt_sensitivity_job.sh BLOCK_DIR}")
HERE=bench/oasis_steptime
ARM=${ARM:-iso_int}
PLAN=${PLAN:-$HERE/plans/w250/systems.json}
OUT=${OUT:-$BLOCK/prompt_sensitivity_${SLURM_JOB_ID:-local}}
mkdir -p "$OUT"
echo "[ps] block $BLOCK arm $ARM plan $PLAN -> $OUT, git $(git rev-parse --short HEAD 2>/dev/null || echo ?)"

# Same staging and SGLang toolchain as job.sh.
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_ps_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
source "$HERE/pack_stage.sh"
stage_all "$MW_LOCAL_DIR/stage"
ENV=$MW_SGL_ENV
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
export PATH="$PATH:$CUDA_HOME/bin"
C=$HOME/.cache/mw-smallville
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1

PS="$ENV/bin/python $HERE/prompt_sensitivity.py"
$PS pairs "$BLOCK" --arm "$ARM" --json "$OUT/pairs.json" | tee "$OUT/pairs.txt"
$PS run "$BLOCK" --arm "$ARM" --plan "$PLAN" --out "$OUT" --n "${N:-60}" --concurrency "${CONC:-8}" \
  ${EDITS:+--edits "$EDITS"} 2>&1 | tee "$OUT/run.log"
$PS report "$OUT" --json "$OUT/report.json" | tee "$OUT/report.txt"
du -sh "$OUT"
echo "[ps] done"
