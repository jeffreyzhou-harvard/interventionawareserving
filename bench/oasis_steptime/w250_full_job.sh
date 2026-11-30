#!/usr/bin/env bash
# The full w250 run (make_w250_full.py): K shard plans on K GPUs of one node, one orchestrate.py
# per shard, each with its own GPU (CUDA_VISIBLE_DEVICES), ports (MW_PORT_OFFSET), cores
# (taskset) and run directory <RUN>/s<i>. Node telemetry goes to <RUN>/telemetry/<job id>. Each shard forks from the same warm-up snapshot
# (SNAP, job 62879616's, copied into <RUN>/s<i>/worlds/w250/snap unless already there).
# Resumable: rerun with the same MW_RUN_DIR and the shards continue from their checkpoints.
#
# Usage (repo root, inside a Slurm job with K GPUs; same env as job.sh):
#   bash bench/oasis_steptime/w250_full_job.sh PLAN_PREFIX K
# e.g. PLAN_PREFIX=bench/oasis_steptime/plans/w250/full_s, K=4 (full_s0.json .. full_s3.json).
# MW_STUB=1 runs orchestrate --stub (stub_server.py, no GPU, no staging) for a VM check.
set -euo pipefail
PREFIX=${1:?usage: w250_full_job.sh PLAN_PREFIX K}
K=${2:?usage: w250_full_job.sh PLAN_PREFIX K}
HERE=bench/oasis_steptime
export OASIS_DIR=${OASIS_DIR:-$HOME/src/oasis-ca8caa5}
PROFILES_DIR=${PROFILES_DIR:?set PROFILES_DIR to a gen_job.sh output directory}
export PROFILES_DIR=$(realpath "$PROFILES_DIR")
RUN=${MW_RUN_DIR:-outputs/pilot/w250_full_${SLURM_JOB_ID:-local}}
mkdir -p "$RUN"
RUN=$(realpath "$RUN")
# Frozen set-up of this job (code, hooks, plans, scripts, git rev), so set-ups compare across runs.
SET=$RUN/setup/${SLURM_JOB_ID:-local}
mkdir -p "$SET"
cp "$HERE"/*.py "$HERE"/*.sh "$HERE"/*.sbatch "$SET"/ 2>/dev/null || true
cp -r "$HERE/sglang_hooks" "$SET"/ 2>/dev/null || true
cp "${PREFIX}"*.json "$SET"/
echo "GIT_REV=${GIT_REV:-unknown} PREFIX=$PREFIX K=$K SNAP=${SNAP:-} PROFILES_DIR=$PROFILES_DIR" > "$SET/setup.txt"
export MW_LOCAL_DIR=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mw_${SLURM_JOB_ID:-local}
mkdir -p "$MW_LOCAL_DIR"
trap 'rm -rf "$MW_LOCAL_DIR"' EXIT
export MW_SGL_NO_OUTPUT_INSERT=1   # see job.sh
export MW_KEEP_PLAIN=1             # resumable: later jobs append to the per-sim .jsonl files
STUB=()
if [ "${MW_STUB:-0}" = 1 ]; then
  STUB=(--stub); PY=${MW_PY:-python3}
else
  source "$HERE/pack_stage.sh"
  T_STAGE=$(date +%s)
  stage_all "$MW_LOCAL_DIR/stage"
  cp "$MW_LOCAL_DIR/stage/stage.jsonl" "$RUN/stage.jsonl"
  echo "[job] staged in $(( $(date +%s) - T_STAGE )) s"
  ENV=$MW_SGL_ENV; PY=$ENV/bin/python
  export PATH="$ENV/bin:$PATH"
  set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
  export CC=$(command -v gcc) CXX=$(command -v g++)
  export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
  export PATH="$PATH:$CUDA_HOME/bin"
  C=$HOME/.cache/mw-smallville
  export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
  export HF_HUB_OFFLINE=1
fi

# GPUs and cores per shard. On a GPU node, each shard gets the cores of its GPU's NUMA node
# (sysfs local_cpulist, intersected with the job's cores), split evenly among the GPUs on that
# node, and its memory bound to that NUMA node when numactl exists, so host<->GPU KV copies
# (HiCache) stay NUMA-local. The stub shares all cores.
IFS=, read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((K - 1)))}"
if [ "${MW_STUB:-0}" = 1 ]; then
  ALL=$(python3 -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0)))))")
  for i in $(seq 0 $((K - 1))); do SH_CORES[$i]=$ALL; SH_NUMA[$i]=""; done
else
  mapfile -t LINES < <(python3 - "$K" <<'PY'
import os, subprocess, sys
k = int(sys.argv[1])
allowed = sorted(os.sched_getaffinity(0))
bus = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                     capture_output=True, text=True, check=True).stdout.split("\n")
bus = {int(a): b.strip() for a, b in (l.split(",") for l in bus if l.strip())}
vis = [int(x) for x in os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(k)))).split(",")][:k]
def cpulist(t):
    out = []
    for part in t.strip().split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out
info = []
for g in vis:
    d = "/sys/bus/pci/devices/" + bus[g].lower()[-12:]   # 00000000:07:00.0 -> 0000:07:00.0
    node = int(open(d + "/numa_node").read())
    cpus = [c for c in cpulist(open(d + "/local_cpulist").read()) if c in allowed]
    info.append((g, node, cpus))
for g, node, cpus in info:
    peers = [x for x in info if x[1] == node]
    j = peers.index((g, node, cpus))
    n = len(cpus) // len(peers)
    mine = cpus[j * n:(j + 1) * n]
    print(f"{','.join(map(str, mine))} {node} {bus[g]}")
PY
)
  for i in $(seq 0 $((K - 1))); do
    read -r c n b <<< "${LINES[$i]}"; SH_CORES[$i]=$c; SH_NUMA[$i]=$n
    nc=$(tr ',' '\n' <<< "$c" | grep -c .)
    [ "$nc" -ge 5 ] || { echo "[job] shard $i: only $nc NUMA-local cores ($c)"; exit 1; }
  done
fi
export MAX_JOBS=4
NUMACTL=$(command -v numactl || true)

# Hardware record for the paper: node, CPU, NUMA layout, GPUs, topology, clocks, driver.
{
  echo "== date"; date -Is; echo "== host"; hostname; echo "== slurm"; env | grep -E '^SLURM_(JOB_ID|JOB_PARTITION|JOB_NODELIST|CPUS_ON_NODE|MEM_PER_NODE|JOB_GPUS|GPUS_ON_NODE)=' | sort || true
  echo "== lscpu"; lscpu 2>&1; echo "== numa"; ${NUMACTL:+$NUMACTL -H} 2>&1 || true
  echo "== free"; free -g; echo "== uname"; uname -a
  if [ "${MW_STUB:-0}" != 1 ]; then
    echo "== nvidia-smi"; nvidia-smi; echo "== topo"; nvidia-smi topo -m
    echo "== gpus"; nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,vbios_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem,clocks.applications.graphics,clocks.applications.memory,persistence_mode,mig.mode.current,ecc.mode.current --format=csv
    echo "== other gpu processes"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  fi
  echo "== shards"; for i in $(seq 0 $((K - 1))); do echo "s$i gpu=${GPUS[$i]:-?} numa=${SH_NUMA[$i]:-} cores=${SH_CORES[$i]}"; done
} > "$RUN/hardware.${SLURM_JOB_ID:-local}.txt" 2>&1
# GPU clocks/power/utilisation every 10 s for the whole run (thermal or power throttling shows here).
if [ "${MW_STUB:-0}" != 1 ]; then
  nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks_throttle_reasons.active \
    --format=csv -l 10 > "$RUN/gpu_clocks.${SLURM_JOB_ID:-local}.csv" 2>&1 &
  SMI=$!
fi

# Node telemetry at 1 s (node_telemetry.py): GPU dmon (SM/memory utilisation, power, clocks, PCIe
# MB/s), the node's DCGM exporter (SM active, tensor active, DRAM active, PCIe bytes, energy), every
# server's /metrics (KV and HiCache host occupancy, evicted and loaded-back tokens), per-core busy
# time, memory and NUMA counters, and other users' processes. Unpinned (all job cores); it records
# its own CPU time in telemetry_meta.json.
TEL=$RUN/telemetry/${SLURM_JOB_ID:-local}
mkdir -p "$TEL"
python3 "$HERE/node_telemetry.py" --out "$TEL" --ports-from "$RUN" \
  $( [ "${MW_STUB:-0}" = 1 ] && echo --no-dmon ) > "$TEL/sampler.log" 2>&1 &
TELPID=$!

DEADLINE=""
if [ -n "${SLURM_JOB_ID:-}" ]; then
  left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null || true)
  DEADLINE=$(python3 -c "
import sys; s = sys.argv[1].strip()
d, _, s = s.rpartition('-'); p = [int(x) for x in s.split(':')]
while len(p) < 3: p.insert(0, 0)
print(int(d or 0) * 86400 + p[0] * 3600 + p[1] * 60 + p[2])" "$left" 2>/dev/null || true)
fi

PIDS=()
for i in $(seq 0 $((K - 1))); do
  out=$RUN/s$i
  mkdir -p "$out/worlds/w250"
  if [ -n "${SNAP:-}" ] && [ ! -e "$out/worlds/w250/snap/state.pkl" ]; then
    cp -r "$SNAP" "$out/worlds/w250/snap"
  fi
  cs=${SH_CORES[$i]}
  BIND=(taskset -c "$cs")
  if [ -n "$NUMACTL" ] && [ -n "${SH_NUMA[$i]}" ] && [ "${SH_NUMA[$i]}" -ge 0 ]; then
    BIND=("$NUMACTL" --physcpubind="$cs" --membind="${SH_NUMA[$i]}")
  fi
  echo "[job] shard $i: GPU ${GPUS[$i]:-?}, NUMA ${SH_NUMA[$i]:-none}, cores $cs, bind ${BIND[0]##*/}, plan ${PREFIX}$i.json -> $out"
  CUDA_VISIBLE_DEVICES=${GPUS[$i]:-} MW_PORT_OFFSET=$(( 100 * (i + 1) + 20 * (${SLURM_JOB_ID:-0} % 50) )) \
    "${BIND[@]}" "$PY" "$HERE/orchestrate.py" --plan "${PREFIX}$i.json" --out "$out" \
    ${DEADLINE:+--deadline-s "$DEADLINE"} "${STUB[@]}" > "$RUN/s$i.log" 2>&1 &
  PIDS+=($!)
  sleep 20   # stagger server start-ups (JIT kernel compiles share caches)
done
rc=0
for i in "${!PIDS[@]}"; do
  wait "${PIDS[$i]}" || { echo "[job] shard $i exited $?"; rc=1; }
  tail -3 "$RUN/s$i.log"
  # orchestrate exits 0 when a block fails (it records it and moves on): check its records
  if grep -q '"skipped": "block_failed"\|"ok": false' "$RUN/s$i/phases.jsonl" 2>/dev/null; then
    echo "[job] shard $i has failed items (phases.jsonl)"; rc=1
  fi
done
[ -n "${SMI:-}" ] && kill "$SMI" 2>/dev/null || true
kill "$TELPID" 2>/dev/null || true; wait "$TELPID" 2>/dev/null || true
du -sh "$RUN"
echo "[job] done rc=$rc"
exit $rc
