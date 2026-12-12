#!/usr/bin/env bash
# Stage 1 screen of the MAC optimization study (README, "Which optimizations to run", 2026-12-12) on Cannon.
# Setups B20, B40, B20K, B40K; two jobs each (repeats r1, r2), every job central_nodefense + decentral_nodefense
# for 25 steps on one A100 80 GB of the charged `gpu` partition, all submitted together so the B20 baseline runs
# in the same campaign as the candidates.
#
# Each job reproduces the Modal containers of modal_full_b20b exactly (modal_mac.py SETUPS):
#   vLLM 0.8.5.post1, --generation-config auto, prefix caching on, block 32, GPU_UTIL 0.45 (286k-token KV pool),
#   twhin-bert on the same GPU, CONC 2, REPLAY_N 0, DEBUNK_STEP 12 (unused by these two arms).
#   B20  20 ports per run             B20K B20 + vllm_hooks/kv_keep.py keep-opening
#   B40  40 ports, --max-num-seqs 48  B40K B40 + keep-opening
#
# Run from the worktree root on the VM:  DRY=1 bash replication/mac/cannon_screen.sh   (plan and cost only)
#                                         bash replication/mac/cannon_screen.sh         (plan, cost, submit)
# Partition/time/cores/mem can be overridden: PART, TLIM, CORES, MEM.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
PART=${PART:-gpu} TLIM=${TLIM:-01:30:00} CORES=${CORES:-8} MEM=${MEM:-56G}
STEPS=${STEPS:-25}
GIT_REV=$(git rev-parse HEAD)$( [ -n "$(git status --porcelain --untracked-files=no replication/mac)" ] && echo -dirty || true)
CAMPAIGN=${CAMPAIGN:-screen_$(date -u +%Y%m%d)}

declare -A EXTRA=(
  [B20]="PORTS_PER_RUN=20"
  [B40]="PORTS_PER_RUN=40 VLLM_MAX_SEQS=48 VLLM_KV_BLOCKS=8934"
  [B20K]="PORTS_PER_RUN=20 MAC_KV_KEEP=opening"
  [B40K]="PORTS_PER_RUN=40 VLLM_MAX_SEQS=48 VLLM_KV_BLOCKS=8934 MAC_KV_KEEP=opening"
)
SETUPS=(${SETUPS:-B20 B40 B20K B40K})
REPS=(${REPS:-r1 r2})

# Cost: measured B20 jobs (modal_full_b20b g0/g2/g4) reached step 25 of decentral_nodefense at 2,381-2,484 s;
# vLLM start-up 106-156 s; analyze.py and copies ~120 s. A slow node (the smoke test's 1.2x) stretches the runs.
python3 - "$PART" "$TLIM" "$CORES" "${MEM%G}" "${#SETUPS[@]}" "${#REPS[@]}" <<'EOF'
import sys
part, tlim, cores, mem, ns, nr = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
jobs = ns * nr
lo, hi = (2430 + 150 + 120) / 3600, (2430 * 1.2 + 160 + 120) / 3600
h, m, s = map(int, tlim.split(":"))
cap = h + m / 60 + s / 3600
tres_per_h = 3600 * (836.5 + 0.9 * cores + 0.058 * mem)   # A100 + Ice Lake cores + gpu-partition memory
print(f"Stage 1 screen: {jobs} jobs x 1 A100 80 GB on '{part}', {cores} cores, {mem} GB, limit {tlim}")
print(f"  per job {lo:.2f}-{hi:.2f} h; total {jobs*lo:.1f}-{jobs*hi:.1f} A100-h (budget ~8); ceiling at the time limit {jobs*cap:.1f} A100-h")
if part in ("gpu_test", "test"):
    print("  fairshare: exempt partition")
else:
    print(f"  fairshare (rcai_lab): {jobs*lo*tres_per_h/1e6:.1f}-{jobs*hi*tres_per_h/1e6:.1f} M TRES-s"
          f" (A100 weight 836.5; {tres_per_h/1e6:.2f} M per job-hour)")
if jobs * hi > 8:
    print("  OVER the 8 A100-h budget: stop for Michelle's OK")
EOF

for s in "${SETUPS[@]}"; do
  for r in "${REPS[@]}"; do
    CMD="env STEPS=$STEPS RUN_SPEC=decentral_nodefense:$r,central_nodefense:$r CONC=2 TAG=${CAMPAIGN}_$s \
VLLM_GENCFG=auto VLLM_PREFIX=1 GPU_UTIL=0.45 BLOCK=32 REPLAY_N=0 DEBUNK_STEP=$( [ "$STEPS" -gt 50 ] && echo 50 || echo 12) GIT_REV=$GIT_REV ${EXTRA[$s]} \
bash replication/mac/job.sh"
    echo "  $s $r: $CMD"
    if [ "${DRY:-0}" != 1 ]; then
      printf '%s\n%s\n%s\n%s\n' "$PART" "$TLIM" "$CORES" "$MEM" | FAS_NODEPS=1 fas gpu $CMD
    fi
  done
done
