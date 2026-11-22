#!/usr/bin/env bash
# Cannon GPU job (one full A100 80 GB on the charged `gpu` partition; submissions are
# Michelle's): runs one pilot plan with orchestrate.py.
# Plans (make_plans.py): stage 1 is plans/w30/ (timing_pilot first, it sizes the rest, then
# cross_job1, cross_job2, speculation); stage 2 is plans/w111/ and plans/size_axis.json.
#
# Needs setup_client_env.sh first. Run from the repo root, e.g. (partition, time, cores, mem):
#   printf 'gpu\n02:00:00\n16\n64G\n' | FAS_NODEPS=1 fas gpu env GIT_REV=$(git rev-parse HEAD) \
#       PROFILES_DIR=outputs/profiles/gen_<jobid> \
#       bash bench/oasis_steptime/job.sh bench/oasis_steptime/plans/w30/timing_pilot.json
# PROFILES_DIR is gen_job.sh's output (profiles_<n>.csv for every world size in the plan).
# 16 cores: 3 for SGLang, 1 for the proxy, 12 for up to 8 OASIS clients (plan "cpu").
set -euo pipefail
PLAN=${1:?usage: job.sh PLAN.json}
HERE=bench/oasis_steptime
export OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
PROFILES_DIR=${PROFILES_DIR:?set PROFILES_DIR to a gen_job.sh output directory}
export PROFILES_DIR=$(realpath "$PROFILES_DIR")   # clients run from their block directory
STAGE=$(basename "$(dirname "$PLAN")")
# MW_RUN_DIR: resume a resumable (rounds) run in its first job's directory
RUN=${MW_RUN_DIR:-outputs/pilot/${STAGE}_$(basename "$PLAN" .json)_${SLURM_JOB_ID:-local}}
mkdir -p "$RUN"
# Sim DBs on node-local disk: OASIS commits to sqlite on every platform action, and on the NFS
# home each commit took 0.1-0.3 s (timing pilot 56900853). run_sim.py copies each DB to $RUN.
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
# Keep generated tokens out of the server's radix cache (sglang_hooks; docs/oasis_rumour_and_determinism.md):
# in deterministic mode, decoded KV reused as a cache prefix changes later outputs, which broke
# sequential-vs-concurrent same-work from the fifth step. No measurable cost.
export MW_SGL_NO_OUTPUT_INSERT=1
# Envs and model weights on node-local disk too (pack_stage.sh; falls back to NFS with a warning).
# MW_SGL_ENV: sglang 0.5.10.post1, torch 2.9.1+cu128, aiohttp. MW_CLIENT_ENV: OASIS client.
source "$HERE/pack_stage.sh"
T_STAGE=$(date +%s)
stage_all "$MW_LOCAL_DIR/stage"
cp "$MW_LOCAL_DIR/stage/stage.jsonl" "$RUN/stage.jsonl"
echo "[job] staged in $(( $(date +%s) - T_STAGE )) s: $(tr -d '\n' < "$RUN/stage.jsonl")"
ENV=$MW_SGL_ENV

# Toolchain for SGLang's JIT kernels (the same sm80 kernels serve the full A100) (ManyWorldSim manyworlds/smallville/cluster/sglang_env.sh,
# BUILD_LOG 2026-09-30): ninja from the venv, gcc 12 from Lmod, CUDA 12.9 nvcc without
# `module load cuda`, kernel caches shared with ManyWorldSim's runs of the same SGLang.
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
export PATH="$PATH:$CUDA_HOME/bin"
C=$HOME/.cache/mw-smallville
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
