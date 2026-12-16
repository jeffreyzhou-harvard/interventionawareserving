#!/usr/bin/env bash
# Slurm GPU job (one A100 or MIG slice, 8 cores, 64 GB RAM): do agents act the same when their prompt
# changes slightly? Runs prompt_sensitivity.py on one block's recorded calls: pairs (real cross-branch
# pairs, offline), then run (controlled edits of recorded prompts, sent cold to SGLang with the plan's
# base server flags and the radix cache off), then report. Used for the GPU edit test (job 63405557).
# Outputs in $OUT (default BLOCK/prompt_sensitivity_<jobid>): pairs.txt, run.log, results.jsonl.gz,
# plan.json, report.txt.
#
# Size it first without a GPU (prints requests and estimated prompt tokens):
#   python branchserve/prompt_sensitivity.py run BLOCK --server x --out /tmp/ps --n 60 --dry-run
# Then, from the repo root:  N=60 bash branchserve/prompt_sensitivity_job.sh <run dir>/<block>
# Env: N base prompts (60), CONC requests in flight (8), ARM (iso_int), PLAN (plans/w250/systems.json:
# model and base server flags), EDITS (comma list, default all), OUT.
set -euo pipefail
BLOCK=$(realpath "${1:?usage: prompt_sensitivity_job.sh BLOCK_DIR}")
HERE=branchserve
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
source "$HERE/sgl_toolchain.sh"

PS="$ENV/bin/python $HERE/prompt_sensitivity.py"
$PS pairs "$BLOCK" --arm "$ARM" --json "$OUT/pairs.json" | tee "$OUT/pairs.txt"
$PS run "$BLOCK" --arm "$ARM" --plan "$PLAN" --out "$OUT" --n "${N:-60}" --concurrency "${CONC:-8}" \
  ${EDITS:+--edits "$EDITS"} 2>&1 | tee "$OUT/run.log"
$PS report "$OUT" --json "$OUT/report.json" | tee "$OUT/report.txt"
du -sh "$OUT"
echo "[ps] done"
