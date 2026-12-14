#!/usr/bin/env bash
# Fork test of the MAC study (README, "Forked arms", 2026-12-13) on Cannon: does forking de-bunking from a
# no-defense run at step 50 save the time and the run-to-run noise that the existing runs predict?
#
# One job per family (REPS: r1 r2), one A100 80 GB each, two runs at a time, B20's server settings on
# mac_s2.patch with seeded draws and ordered apply:
#   decentral_nodefense:rK                              the parent: saves its state at the end of step 50, runs on
#   decentral_debunking:rKa@decentral_nodefense_rK      fork: de-bunking applied to the saved state, steps 51-100
#   decentral_nodefense:rKb@decentral_nodefense_rK      fork: a second no-defense continuation (the noise floor)
#   decentral_debunking:rKc@decentral_nodefense_rK      fork: a second de-bunking continuation
# The first fork starts when the parent passes step 50 and runs beside it; the other two follow as slots free.
# job.sh ends with fork_report.py (the fork's first-step prompts against the parent's, wall times, outcomes).
#
# Needs a MAC checkout carrying mac_s2.patch at MAC_SRC_S2 (default $MAC_ROOT/src/mac-b6daeff-s2); make it once:
#   printf 'test\n01:00:00\n4\n16G\n' | FAS_NODEPS=1 FAS_EXEMPT_ONLY=1 fas cpu env MAC_SRC=<that path> MAC_PATCH=mac_s2.patch bash replication/mac/setup.sh
#
# Run from the worktree root on the VM:
#   DRY=1 bash replication/mac/cannon_fork.sh            plan and cost only
#   SMOKE=1 bash replication/mac/cannon_fork.sh          one 12-step family forked at step 6 (checks the fork on a GPU)
#   bash replication/mac/cannon_fork.sh                  plan, cost, submit
# Overrides: REPS, STEPS, FORK_STEP, PART, TLIM, CORES, MEM, CAMPAIGN, MAC_SRC_S2.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MAC_ROOT=${MAC_ROOT:-/n/netscratch/hoffman_lab/Lab/$USER/mac}
MAC_SRC_S2=${MAC_SRC_S2:-$MAC_ROOT/src/mac-b6daeff-s2}
PART=${PART:-gpu} CORES=${CORES:-8} MEM=${MEM:-56G}
if [ "${SMOKE:-0}" = 1 ]; then
  STEPS=${STEPS:-12} FORK_STEP=${FORK_STEP:-6} TLIM=${TLIM:-01:15:00} REPS=(${REPS:-r1})
  CAMPAIGN=${CAMPAIGN:-forksmoke_$(date -u +%Y%m%d)}
else
  STEPS=${STEPS:-100} FORK_STEP=${FORK_STEP:-50} TLIM=${TLIM:-06:00:00} REPS=(${REPS:-r1 r2})
  CAMPAIGN=${CAMPAIGN:-fork_$(date -u +%Y%m%d)}
fi
GIT_REV=$(git rev-parse HEAD)$( [ -n "$(git status --porcelain --untracked-files=no replication/mac)" ] && echo -dirty || true)

# The checkout must carry exactly this repo's mac_s2.patch (job.sh checks again when it starts).
if [ -d "$MAC_SRC_S2/.git" ]; then
  [ "$(git -C "$MAC_SRC_S2" diff | sha256sum | cut -c1-16)" = "$(sha256sum < replication/mac/mac_s2.patch | cut -c1-16)" ] \
    || { echo "MAC_SRC_S2=$MAC_SRC_S2 does not carry this mac_s2.patch: rerun setup.sh as in the header"; [ "${DRY:-0}" = 1 ] || exit 1; }
else
  echo "MAC_SRC_S2=$MAC_SRC_S2 is missing: run setup.sh as in the header first"; [ "${DRY:-0}" = 1 ] || exit 1
fi

# Cost. A B20 decentral_nodefense run took 2,011 s to step 25 on Cannon (screen_20261212), about 8,600 s for 100
# steps beside another run; steps 1-50 are 47% of it and a fork's steps 51-100 about 55%. The parent runs alone
# until the fork step, then beside fork a; forks b and c then run together.
python3 - "$PART" "$TLIM" "$CORES" "${MEM%G}" "${#REPS[@]}" "$STEPS" "$FORK_STEP" <<'EOF'
import sys
part, tlim, cores, mem, jobs, steps, fork = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:8])
run = 8600 * steps / 100                     # one whole decentral run, s
tail = run * (0.55 if fork * 2 == steps else 1 - fork / steps)
lo = (run + tail + 150 + 300) / 3600         # parent, then forks b and c together; start-up and analysis
hi = lo * 1.2                                # a slow node
h, m, s = map(int, tlim.split(":"))
cap = h + m / 60 + s / 3600
tres_per_h = 3600 * (836.5 + 0.9 * cores + 0.058 * mem)   # A100 + Ice Lake cores + gpu-partition memory
print(f"Fork test: {jobs} job(s) x 1 A100 80 GB on '{part}', {cores} cores, {mem} GB, limit {tlim}; {steps} steps, forks from step {fork}")
print(f"  per job {lo:.2f}-{hi:.2f} h; total {jobs*lo:.1f}-{jobs*hi:.1f} A100-h; ceiling at the time limit {jobs*cap:.1f} A100-h")
print(f"  the same four arms as whole runs would take about {jobs*2*run/3600:.1f} A100-h")
if part in ("gpu_test", "test"):
    print("  fairshare: exempt partition")
else:
    print(f"  fairshare (rcai_lab): {jobs*lo*tres_per_h/1e6:.1f}-{jobs*hi*tres_per_h/1e6:.1f} M TRES-s ({tres_per_h/1e6:.2f} M per job-hour)")
if hi > cap:
    print(f"  the time limit {tlim} is below the slow-node estimate: raise TLIM (a killed MAC run cannot resume)")
EOF

for r in "${REPS[@]}"; do
  P=decentral_nodefense_$r
  SPEC="decentral_nodefense:$r,decentral_debunking:${r}a@$P,decentral_nodefense:${r}b@$P,decentral_debunking:${r}c@$P"
  CMD="env STEPS=$STEPS RUN_SPEC=$SPEC CONC=2 TAG=${CAMPAIGN}_B20F FORK_STEP=$FORK_STEP DEBUNK_STEP=$FORK_STEP \
MAC_SRC=$MAC_SRC_S2 MAC_PATCH=mac_s2.patch MAC_KEYED_RNG=mac MAC_ORDERED_APPLY=1 \
PORTS_PER_RUN=20 VLLM_GENCFG=auto VLLM_PREFIX=1 GPU_UTIL=0.45 BLOCK=32 REPLAY_N=0 GIT_REV=$GIT_REV \
bash replication/mac/job.sh"
  echo "  family $r: $CMD"
  if [ "${DRY:-0}" != 1 ]; then
    printf '%s\n%s\n%s\n%s\n' "$PART" "$TLIM" "$CORES" "$MEM" | FAS_NODEPS=1 fas gpu $CMD
  fi
done
