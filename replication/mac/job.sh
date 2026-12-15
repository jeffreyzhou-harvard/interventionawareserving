#!/usr/bin/env bash
# Cannon GPU job on the charged `gpu` partition: serves Qwen2.5-7B-Instruct with vLLM and runs MAC
# simulations against it, CONC at a time.
# Layout (2026-11-06, Michelle: match the paper's system setup): with two GPUs (submit with --gres=gpu:2),
# vLLM runs alone on the first at their settings (utils/scripts/run_vllm-1.sh: --gpu-memory-utilization 0.9,
# --block-size 32) and the simulations, with their twhin-bert recommender, run on the second, as in their
# shipped configs, which point each run at a vLLM server on another machine. With one GPU (jobs up to
# 58073728) both share it and vLLM gets GPU_UTIL (0.28-0.32).
# Each MAC run keeps MAC's own concurrency (one inference thread per configured port, so one
# request in flight per run); runs share the server, which batches across them.
#
# Needs setup.sh first. Run from the repo root, e.g. the pilot (partition, time, cores, mem):
#   printf 'gpu\n02:00:00\n16\n96G\n' | FAS_NODEPS=1 fas gpu env STEPS=20 REPEATS=1 CONC=4 \
#       GIT_REV=$(git rev-parse HEAD) bash replication/mac/job.sh
# Env: STEPS (100 as in MAC), REPEATS (10 as in MAC), CONC (runs at once),
#      CONDITIONS (default: all in make_configs.py), TAG (output name),
#      RUN_SPEC (optional explicit run list, e.g. decentral_nodefense:r1,central_nodefense:r4;
#      overrides REPEATS and CONDITIONS, so a full run can be split into batches with unique repeat ids).
# Forks (2026-12-13; need MAC_PATCH=mac_s2.patch): a RUN_SPEC item cond:rep@parent is a fork of the run named
#      parent (cond_rep, listed earlier in the same RUN_SPEC). The parent saves its whole state at the end of step
#      FORK_STEP (default DEBUNK_STEP) to $OUT/forks/<parent>.snap and runs on; the fork waits for that file,
#      restores it, applies its own condition's end-of-step intervention (de-bunking when its step is FORK_STEP)
#      and runs steps FORK_STEP+1..STEPS. A fork holds one of the CONC slots while it waits. With MAC_KEYED_RNG a
#      fork gets its parent's seed, so parent and forks make the same draws. Example, one no-defense run with a
#      second no-defense continuation and two de-bunking continuations:
#        RUN_SPEC=decentral_nodefense:r1,decentral_debunking:r1a@decentral_nodefense_r1,decentral_nodefense:r1b@decentral_nodefense_r1,decentral_debunking:r1c@decentral_nodefense_r1
#      fork_report.py checks each fork against its parent and compares outcomes and wall time.
#      FORK_FROM=<dir> holds <parent>.snap and <parent>.snap.db of an earlier job ($OUT/forks there): a fork of
#      such a parent can be listed without the parent, e.g. to run again a fork that died. Two runs after step 50
#      on one GPU can run out of GPU memory (run fork1, 2026-12-14, three runs of one family: twhin-bert's
#      embedding in the recommendation phase took 24.7 GB at its peak in a run that had the GPU to itself, next to
#      vLLM's 37 GB at GPU_UTIL 0.45), so such reruns go one run per GPU (CONC=1).
#      MAC_STUB=1 serves stub_server.py (no model, no GPU; a reply depends only on its prompt) in place of vLLM,
#      to test the scripts end to end.
# Server setup (2026-11-22, the repost probe; defaults are jobs 1-4's setup):
#      VLLM_GENCFG  vllm (default: no model defaults), auto (vLLM >= 0.8 default: Qwen2.5's repetition_penalty
#                   1.05 applies even at temperature 0), none (flag left out: vLLM's own default, e.g. 0.7.3's None)
#      VLLM_PREFIX  1 (default: --enable-prefix-caching), 0 (flag left out: the version's default)
#      PORTS_PER_RUN 1 (default: MAC's shipped configs, one inference thread, one request in flight per run);
#                   N > 1 lists N ports in each config, N-1 of them forwarded to the one vLLM by port_fanout.py,
#                   as their deploy scripts forward 20-32 ports (utils/scripts/run_vllm-1.sh) to one server
#      REPLAY_N     prompts for the replay probe at the end (default 300; 0 skips it)
#      MAC_PATCH    mac.patch (default) or mac_s2.patch (Michelle's setup S2: the same telemetry plus switches,
#                   all off unless set). MAC_SRC must be the checkout that carries that patch.
#                   MAC_KEYED_RNG=<seed>: every random decision draws from its own keyed stream; each run gets
#                   <seed>-<repeat>, so the same repeat of different conditions shares its draws and repeats
#                   differ. MAC_ORDERED_APPLY=1: actions are applied in agent order whatever order replies
#                   arrive in. Both need mac_s2.patch.
#      MAC_KV_KEEP  unset (default: vLLM's eviction order), opening or reused: vllm_hooks/kv_keep.py takes free KV
#                   blocks so that reusable prefixes are evicted last (kv_policy_sim.py). vLLM 0.8.5 only.
#                   MAC_KV_KEEP_MARK: token ids that end an action prompt's fixed opening (default: "### Self
#                   Memory" in Qwen2.5's tokenizer)
#      VLLM_MAX_SEQS unset (default: vLLM's own, 256 in 0.8.5) or N: --max-num-seqs N, the most requests the
#                   server runs at once; the rest wait in vLLM's queue without KV. With 40 threads per run
#                   (mac_opt_predict.py, section 5) it keeps two runs' 80 requests from filling the KV pool.
#      VLLM_KV_BLOCKS unset (default: what profiling leaves at GPU_UTIL) or N: --num-gpu-blocks-override N
# The whole script is one { ... } block, so bash parses all of it before running any of it. bash otherwise
# reads a script from disk as it goes, and a fas sync that replaced this file mid-job (2026-11-06) left jobs
# 2-4 on a stale NFS handle: each ended silently after its runs, skipping replay, gzip and analyze.
{
set -euo pipefail
HERE=$(realpath replication/mac)
STEPS=${STEPS:-100}
REPEATS=${REPEATS:-10}
CONC=${CONC:-8}
CONDITIONS=${CONDITIONS:-decentral_nodefense,decentral_prebunking,decentral_debunking,decentral_misinfo,central_nodefense}
RUN_SPEC=${RUN_SPEC:-}
if [ -n "$RUN_SPEC" ]; then
  CONDITIONS=$(for x in ${RUN_SPEC//,/ }; do echo "${x%%:*}"; done | sort -u | paste -sd,)
fi
DEBUNK_STEP=${DEBUNK_STEP:-50}   # 50 as shipped; pilots shorter than 50 steps set it lower
FORK_STEP=${FORK_STEP:-$DEBUNK_STEP}   # forks (RUN_SPEC items with @parent) start from the end of this step
MAC_ROOT=${MAC_ROOT:-/n/netscratch/hoffman_lab/Lab/$USER/mac}   # setup.sh's venvs and weights
# Devices: the first visible GPU serves vLLM; a second one, if present, takes the simulations.
IFS=, read -ra DEVS <<< "${CUDA_VISIBLE_DEVICES:-}"
if [ "${#DEVS[@]}" -ge 2 ]; then
  SPLIT=1; VLLM_DEV=${DEVS[0]}; RUN_DEV=${DEVS[1]}; GPU_UTIL=${GPU_UTIL:-0.9}; BLOCK=${BLOCK:-32}
else
  SPLIT=0; VLLM_DEV=${CUDA_VISIBLE_DEVICES:-}; RUN_DEV=${CUDA_VISIBLE_DEVICES:-}; GPU_UTIL=${GPU_UTIL:-0.28}; BLOCK=${BLOCK:-16}
fi
export HF_HOME=${HF_HOME:-$MAC_ROOT/hf}
export MAC_SRC=${MAC_SRC:-$MAC_ROOT/src/mac-b6daeff}
export MAC_PY=${MAC_ENV:-$MAC_ROOT/envs/mac-client}/bin/python
VLLM_ENV=${VLLM_ENV:-$MAC_ROOT/envs/vllm-mac}
MODEL=Qwen/Qwen2.5-7B-Instruct
SERVED=/mnt/petrelfs/renqibing/workspace/models/qwen   # MAC's model_type, unchanged in configs
# A free port: gpu_test nodes are shared, and a fixed 8000 collided with another job (smoke 58046296).
PORT=${PORT:-$(python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}
METRICS_S=${METRICS_S:-10} GPU_S=${GPU_S:-5} HOST_S=${HOST_S:-15}   # sampler periods (s)
# Outputs go to netscratch: a 100-step job writes ~6 GB plus ~12 GB of progress copies, and the home quota
# nearly filled during 58073728. outputs/mac/<name> in the project is a symlink to it.
NAME=${TAG:-run}_${SLURM_JOB_ID:-local}
OUT=${OUT_ROOT:-$MAC_ROOT/outputs}/$NAME
mkdir -p outputs/mac && ln -sfn "$OUT" "outputs/mac/$NAME"
LOCAL=$( [ -d /scratch ] && echo /scratch || echo "${TMPDIR:-/tmp}" )/$USER/mac_${SLURM_JOB_ID:-local}
mkdir -p "$OUT" "$LOCAL"
# '|| true': under set -e a kill with no jobs left would fail the trap and exit 2.
# On exit (normal, time limit or scancel): stop runs (run_one.sh writes done.json on TERM), copy
# whatever is on node-local disk to $OUT, then clean up.
salvage() {
  kill $(jobs -p) 2>/dev/null || true
  sleep 5
  for d in "$LOCAL"/*/; do
    [ -d "$d" ] || continue
    n=$(basename "$d"); rm -f "$d"/{scripts,oasis,data}
    mkdir -p "$OUT/partial/$n" && cp -r "$d". "$OUT/partial/$n"/ 2>/dev/null || true
  done
  rm -rf "$LOCAL"
}
trap salvage EXIT
trap 'exit 143' TERM INT
export TZ=UTC HF_HUB_OFFLINE=1 TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$MAC_ROOT/tiktoken}
T0=$(date +%s)
say() { echo "[job $(( $(date +%s) - T0 ))s] $*"; }

# MAC_SRC must carry exactly this repo's patch (setup.sh applies it; fas sync does not). A patch's new files
# count because setup marks them intent-to-add.
MAC_PATCH=${MAC_PATCH:-mac.patch}
PATCH_SHA=$(git -C "$MAC_SRC" diff | sha256sum | cut -c1-16)
if [ "$PATCH_SHA" != "$(sha256sum < "$HERE/$MAC_PATCH" | cut -c1-16)" ]; then
  say "MAC_SRC diff does not match $MAC_PATCH: run setup.sh first"; exit 1
fi
if [ "$MAC_PATCH" = mac.patch ] && [ -n "${MAC_KEYED_RNG:-}${MAC_ORDERED_APPLY:-}" ]; then
  say "MAC_KEYED_RNG and MAC_ORDERED_APPLY need MAC_PATCH=mac_s2.patch"; exit 1
fi
if [[ "$RUN_SPEC" == *@* ]]; then
  [ "$MAC_PATCH" = mac_s2.patch ] || { say "forks (RUN_SPEC items with @parent) need MAC_PATCH=mac_s2.patch"; exit 1; }
  [ "$FORK_STEP" -ge 1 ] && [ "$FORK_STEP" -lt "$STEPS" ] || { say "FORK_STEP=$FORK_STEP must be in 1..$((STEPS - 1))"; exit 1; }
  [ -n "${MAC_KEYED_RNG:-}" ] || say "warning: forks without MAC_KEYED_RNG do not share their parent's draws after the fork"
fi
# Metadata for the run: versions, hardware, flags. Package lists and GPU details beside it.
mkdir -p "$OUT/env"
# uv-made venvs have no pip; uv pip freeze reads them directly.
UV=${UV:-$HOME/envs/mw-smallville-uv/bin/uv}
"$UV" pip freeze --python "$MAC_PY" > "$OUT/env/client_freeze.txt" 2>/dev/null || true
"$UV" pip freeze --python "$VLLM_ENV/bin/python" > "$OUT/env/vllm_freeze.txt" 2>/dev/null || true
nvidia-smi -q > "$OUT/env/nvidia_smi_q.txt" 2>/dev/null || true
lscpu > "$OUT/env/lscpu.txt" 2>/dev/null || true
env | grep -E '^(SLURM_|CUDA_|HF_|MAC_|VLLM_)' | sort > "$OUT/env/env.txt" || true
"$MAC_PY" - "$OUT/meta.json" <<EOF
import json, subprocess, sys, platform
meta = {"git_rev": "${GIT_REV:-unknown}", "slurm_job": "${SLURM_JOB_ID:-local}",
        "mac_rev": subprocess.run(["git", "-C", "$MAC_SRC", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "mac_patch": subprocess.run(["git", "-C", "$MAC_SRC", "diff", "--stat"], capture_output=True, text=True).stdout, "mac_patch_sha": "$PATCH_SHA",
        "model": "$MODEL", "served_as": "$SERVED", "steps": $STEPS, "repeats": $REPEATS, "conc": $CONC,
        "conditions": "$CONDITIONS".split(","), "run_spec": "$RUN_SPEC", "gpu_util": "$GPU_UTIL", "block_size": $BLOCK, "split_gpus": $SPLIT, "vllm_dev": "$VLLM_DEV", "run_dev": "$RUN_DEV", "mac_run_gpu": "${MAC_RUN_GPU:-1}", "debunk_step": $DEBUNK_STEP,
        "vllm_generation_config": "${VLLM_GENCFG:-vllm}", "vllm_prefix_flag": "${VLLM_PREFIX:-1}", "ports_per_run": ${PORTS_PER_RUN:-1}, "node": platform.node(),
        "kv_keep": "${MAC_KV_KEEP:-off}", "vllm_max_num_seqs": "${VLLM_MAX_SEQS:-default}", "vllm_kv_blocks": "${VLLM_KV_BLOCKS:-profiled}",
        "mac_patch_file": "$MAC_PATCH",
        "keyed_rng": "${MAC_KEYED_RNG:-off}", "ordered_apply": "${MAC_ORDERED_APPLY:-off}",
        "fork_step": $FORK_STEP if "@" in "$RUN_SPEC" else None, "stable_ids": "${MAC_STABLE_IDS:-off}",
        "server": "stub_server.py (MAC_STUB=1: no model)" if "${MAC_STUB:-0}" == "1" else "vllm",
        "logprobs": "top-5 per generated token (calls.jsonl.gz)",
        "reasoning": "none: Qwen2.5-7B-Instruct has no reasoning channel; recorded as null per call",
        "ban_arm": "skipped (Michelle, 2026-11-04): needs the paid gpt-4o-mini detector",
        "model_snapshot": subprocess.run(["bash", "-c", "ls $HF_HOME/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots"], capture_output=True, text=True).stdout.strip(),
        "gpu": subprocess.run(["bash", "-c", "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "cpus": "${SLURM_CPUS_PER_TASK:-unknown}", "mem": "${SLURM_MEM_PER_NODE:-unknown}",
        "t_job_start": $T0}
json.dump(meta, open(sys.argv[1], "w"), indent=1)
EOF

# vLLM server. Prefix caching is on (vLLM V1 default); it changes speed, not sampling.
# --enable-prompt-tokens-details returns cached prompt tokens in each reply's usage (calls.jsonl).
# vLLM keeps its default 10 s stats lines in vllm.log (throughput, running/waiting, KV, prefix hits).
# Per-request server records (vllm_hooks/sitecustomize.py): timings and prefix-cache hits per
# request, joined to calls.jsonl by X-Request-Id.
export VLLM_REQ_LOG_DIR=$OUT/telemetry/vllm_req
if [ -n "${MAC_KV_KEEP:-}" ]; then
  export MAC_KV_KEEP MAC_KV_KEEP_MARK=${MAC_KV_KEEP_MARK:-14374,10115,13850}
fi
# Split layout: vLLM alone on its GPU at 0.9, block 32 (theirs). Shared layout (below): GPU_UTIL 0.28 of an A100 80 GB (~22 GB): ~15 GB weights + a KV cache several times what 10
# concurrent ~2.5k-token requests need. The rest (~57 GB) is for the runs' twhin-bert: MAC embeds
# profiles and posts in batches of 1000 on the GPU, and at 0.55 all 10 runs ran out of memory in
# the step-1 refresh at 3.3-3.7 GB each (pilot 57913583). MAC_RUN_GPU=0 runs twhin-bert on CPU
# (smoke tests on a 20 GB MIG slice, where vLLM needs nearly all of it); speed only.
VLLM_GENCFG=${VLLM_GENCFG:-vllm} VLLM_PREFIX=${VLLM_PREFIX:-1}
VLLM_ARGS=(serve "$MODEL" --served-model-name "$SERVED" --port "$PORT"
  --gpu-memory-utilization "$GPU_UTIL" --block-size "$BLOCK" --max-model-len "${MAX_LEN:-32768}"
  --max-logprobs 5 --disable-log-requests)
[ "$VLLM_PREFIX" = 1 ] && VLLM_ARGS+=(--enable-prefix-caching)
[ "$VLLM_GENCFG" != none ] && VLLM_ARGS+=(--generation-config "$VLLM_GENCFG")
[ -n "${VLLM_MAX_SEQS:-}" ] && VLLM_ARGS+=(--max-num-seqs "$VLLM_MAX_SEQS")
# VLLM_KV_BLOCKS: fix the KV pool at N blocks (--num-gpu-blocks-override). --max-num-seqs 48 shrinks vLLM's
# profiling peak, so at the same GPU_UTIL the pool grows (B40 job 1948017: 369,248 tokens vs B20's 285,888);
# 8934 blocks of 32 = 285,888 tokens holds B40/B40K at B20's pool.
[ -n "${VLLM_KV_BLOCKS:-}" ] && VLLM_ARGS+=(--num-gpu-blocks-override "$VLLM_KV_BLOCKS")
# --generation-config vllm (VLLM_GENCFG's default): vLLM 0.8.5 defaults to "auto", which applies the model's
# generation_config.json (Qwen2.5: repetition_penalty 1.05) to every request even at temperature 0.
# MAC sends only temperature 0, so "vllm" (no model defaults) gives plain greedy decoding.
# (--enable-prompt-tokens-details is dropped: the V1 engine in 0.8.5 never fills cached_tokens.)
echo "vllm ${VLLM_ARGS[*]}" > "$OUT/env/vllm_cmd.txt"
if [ "${MAC_STUB:-0}" = 1 ]; then say "starting stub_server.py in place of vLLM (MAC_STUB=1: no model, test only)"
else say "starting vLLM $("$VLLM_ENV/bin/python" -c 'import vllm; print(vllm.__version__)')"; fi
T_VLLM=$(date +%s.%N)
# On a MIG slice (gpu_test) Slurm sets CUDA_VISIBLE_DEVICES to a MIG UUID, which vLLM 0.8.5
# parses as an int and crashes (smoke job 57900775). The cgroup exposes only our slice, so index 0
# is the same device. Full GPUs (the gpu partition) already get an index.
VLLM_CVD=$VLLM_DEV
[[ "$VLLM_DEV" == MIG-* ]] && VLLM_CVD=0
if [ "${MAC_STUB:-0}" = 1 ]; then
  "$MAC_PY" "$HERE/stub_server.py" --port "$PORT" --deterministic > "$OUT/vllm.log" 2>&1 &
else
  CUDA_VISIBLE_DEVICES=$VLLM_CVD PYTHONPATH="$HERE/vllm_hooks${PYTHONPATH:+:$PYTHONPATH}" \
    "$VLLM_ENV/bin/vllm" "${VLLM_ARGS[@]}" > "$OUT/vllm.log" 2>&1 &
fi
VLLM_PID=$!
# kill -0 also succeeds on a zombie (vLLM is our child and is not reaped until the job ends), so check its state.
vllm_alive() { local st; st=$(ps -o stat= -p "$VLLM_PID" 2>/dev/null) && [[ "$st" != Z* ]]; }
for i in $(seq 1 120); do
  curl -sf "localhost:$PORT/health" >/dev/null && break
  vllm_alive || { say "vLLM exited during start-up"; break; }
  sleep 5
done
curl -sf "localhost:$PORT/health" >/dev/null || { say "vLLM did not start"; tail -50 "$OUT/vllm.log"; exit 1; }
say "vLLM ready"
echo "{\"vllm_ready_s\": $(awk "BEGIN{print $(date +%s.%N) - $T_VLLM}")}" > "$OUT/env/vllm_startup.json"
grep -iE "KV cache|maximum concurrency|GPU blocks" "$OUT/vllm.log" | tail -5 || true
if [ -n "${MAC_KV_KEEP:-}" ]; then
  grep -ls '"patched": \["queue", "pool", "manager"\]' "$VLLM_REQ_LOG_DIR"/kv_keep_*.json >/dev/null \
    || { say "MAC_KV_KEEP=$MAC_KV_KEEP was not installed in vLLM"; grep -i kv_keep "$OUT/vllm.log" | tail -5; exit 1; }
  say "KV eviction policy: $MAC_KV_KEEP"
fi

# Samplers (each in the background, killed by the EXIT trap). Telemetry/ files:
#   vllm_metrics.prom  full Prometheus dump every $METRICS_S s, "## <unix time>" headers
#                      (running/waiting requests, KV usage, prefix-cache queries/hits, token counters,
#                      TTFT / queue / prefill / decode / e2e histograms, preemptions)
#   gpu.csv            every $GPU_S s: utilization, memory, power, SM clock, temperature
#   gpu_procs.csv      every $GPU_S s: GPU memory per process (vLLM, each run's twhin-bert)
#   host.txt           every $HOST_S s: load, free memory, and pid/ppid/%cpu/rss/etime/args
#                      of this user's processes (runs map by their pid file)
#   progress/<run>/    every $SYNC_S s: copies of each active run's steps.jsonl, calls.jsonl and
#                      channel.jsonl, so a killed job keeps nearly all records
T=$OUT/telemetry; mkdir -p "$T/progress"
( while :; do
    echo "## $(date +%s.%N)"; curl -sf -m 5 "localhost:$PORT/metrics" || echo "# scrape failed"
    sleep "$METRICS_S"
  done ) > "$T/vllm_metrics.prom" &
# (uuid last, so older parsers keep their column indices; one row per GPU per sample)
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu,uuid \
  --format=csv -l "$GPU_S" > "$T/gpu.csv" 2>/dev/null &
( while :; do
    nvidia-smi --query-compute-apps=timestamp,pid,process_name,used_memory,gpu_uuid --format=csv,noheader 2>/dev/null
    sleep "$GPU_S"
  done ) > "$T/gpu_procs.csv" &
( while :; do
    echo "## $(date +%s.%N) load $(cut -d' ' -f1-3 /proc/loadavg) memavail_kb $(awk '/MemAvailable/{print $2}' /proc/meminfo)"
    ps -u "$USER" -o pid=,ppid=,pcpu=,rss=,etimes=,args= | cut -c1-200
    sleep "$HOST_S"
  done ) > "$T/host.txt" &
SYNC_S=${SYNC_S:-120}
( while sleep "$SYNC_S"; do
    for d in "$LOCAL"/*/; do
      [ -f "$d/steps.jsonl" ] || continue
      p=$T/progress/$(basename "$d"); mkdir -p "$p"
      for f in steps.jsonl calls.jsonl channel.jsonl; do
        [ -f "$d/$f" ] && cp "$d/$f" "$p/$f.tmp" && mv "$p/$f.tmp" "$p/$f"
      done
    done
  done ) &

# Watchdog. vLLM dead, or /health failing WATCHDOG_FAILS checks in a row (60 s apart): every call would
# fail and the runs would go on producing empty steps until the time limit, so stop them (run() then
# starts no more) and say why. Separately, warn in the job log when no active run has written a call
# for STALL_S seconds (warning only: a slow step must not kill a healthy run).
( fails=0
  while sleep 60; do
    if vllm_alive && curl -sf -m 20 "localhost:$PORT/health" >/dev/null; then
      fails=0
    else
      fails=$((fails + 1)); say "watchdog: vLLM unhealthy ($fails/${WATCHDOG_FAILS:-5})"
      if [ "$fails" -ge "${WATCHDOG_FAILS:-5}" ] || ! vllm_alive; then
        say "watchdog: vLLM down; stopping all runs"; tail -30 "$OUT/vllm.log"
        echo "vllm_down $(date +%s.%N)" >> "$OUT/telemetry/run_events.txt"; touch "$OUT/VLLM_DOWN"
        for p in "$LOCAL"/*/pid; do [ -f "$p" ] && kill "$(cat "$p")" 2>/dev/null; done
        break
      fi
    fi
    now=$(date +%s); newest=0; active=0
    for d in "$LOCAL"/*/; do
      [ -f "$d/pid" ] && [ ! -f "$d/done.json" ] || continue
      active=1; m=$(stat -c %Y "$d/calls.jsonl" 2>/dev/null || echo 0); [ "$m" -gt "$newest" ] && newest=$m
    done
    [ "$active" = 1 ] && [ "$newest" -gt 0 ] && [ $((now - newest)) -gt "${STALL_S:-900}" ] &&
      say "watchdog: no run has written a call for $((now - newest)) s"
  done ) &

# PORTS_PER_RUN > 1: N-1 extra ports, each forwarded to vLLM, so MAC starts N inference threads per run.
PORTS=$PORT
if [ "${PORTS_PER_RUN:-1}" -gt 1 ]; then
  EXTRA=$(python3 -c "import socket; ss=[socket.socket() for _ in range(${PORTS_PER_RUN}-1)]; [s.bind(('127.0.0.1', 0)) for s in ss]; print(','.join(str(s.getsockname()[1]) for s in ss))")
  python3 "$HERE/port_fanout.py" "$PORT" "$EXTRA" > "$OUT/telemetry/port_fanout.log" 2>&1 &
  PORTS=$PORT,$EXTRA
  for i in $(seq 1 30); do
    curl -sf "localhost:${EXTRA##*,}/health" >/dev/null && break; sleep 1
  done
  curl -sf "localhost:${EXTRA##*,}/health" >/dev/null || { say "port_fanout did not start"; exit 1; }
  say "ports per run: $PORTS"
fi
"$MAC_PY" "$HERE/make_configs.py" --out "$OUT/configs" --ports "$PORTS" --steps "$STEPS" \
  --conditions "$CONDITIONS" --debunk-step "$DEBUNK_STEP"

# One line per run: condition and repeat. Conditions interleave so a cut-short job has all of them.
# forks.txt: one line per fork, "<fork run> <parent run>" (run names are cond_rep); empty without forks.
RUNS=$OUT/runs.txt; : > "$RUNS"
FORKS=$OUT/forks.txt; : > "$FORKS"; mkdir -p "$OUT/forks"
if [ -n "$RUN_SPEC" ]; then
  for x in ${RUN_SPEC//,/ }; do
    item=${x%%@*}; c=${item%%:*}; r=${item##*:}
    if [[ "$x" == *@* ]]; then
      parent=${x##*@}
      if grep -qx "${parent%_*} ${parent##*_}" "$RUNS"; then :
      elif [ -n "${FORK_FROM:-}" ] && [ -f "$FORK_FROM/$parent.snap" ] && [ -f "$FORK_FROM/$parent.snap.db" ]; then
        cp "$FORK_FROM/$parent.snap.db" "$FORK_FROM/$parent.snap" "$OUT/forks/"   # an earlier job's parent
        say "fork $x: snapshot of $parent from $FORK_FROM"
      else
        say "fork $x: parent $parent must be listed before it in RUN_SPEC, or its snapshot be in FORK_FROM"; exit 1
      fi
      grep -q "^$parent " "$FORKS" && { say "fork $x: parent $parent is itself a fork (one level only)"; exit 1; }
      echo "${c}_$r $parent" >> "$FORKS"
    fi
    echo "$c $r" >> "$RUNS"
  done
else
  for r in $(seq 1 "$REPEATS"); do
    for c in ${CONDITIONS//,/ }; do echo "$c r$r" >> "$RUNS"; done
  done
fi
say "$(wc -l < "$RUNS") runs, $CONC at a time"
[ -s "$FORKS" ] && say "$(wc -l < "$FORKS") forks from the end of step $FORK_STEP: $(awk '{print $1 "<-" $2}' "$FORKS" | paste -sd' ')"
export OUT LOCAL HERE MAC_RUN_GPU RUN_DEV FORK_STEP
run() {
  local c=$1 r=$2 name="$1_$2"
  [ -f "$OUT/VLLM_DOWN" ] && { echo "[job] $name skipped: vLLM down"; return; }
  # Forks: a parent saves its state at the end of step FORK_STEP; a fork waits for it (holding its slot) and gets
  # the parent's seed. The snapshot is complete once its file exists (fork_state.save renames it into place last).
  local parent seed_rep=$r fork_env=()
  parent=$(awk -v n="$name" '$1 == n {print $2}' "$OUT/forks.txt")
  if [ -n "$parent" ]; then
    seed_rep=${parent##*_}
    echo "$name wait $(date +%s.%N)" >> "$OUT/telemetry/run_events.txt"
    while [ ! -f "$OUT/forks/$parent.snap" ]; do
      if [ -f "$OUT/$parent/done.json" ] || [ -f "$OUT/VLLM_DOWN" ]; then
        echo "[job] $name skipped: $parent ended without a snapshot at step $FORK_STEP"
        echo "$name skipped_no_snapshot $(date +%s.%N)" >> "$OUT/telemetry/run_events.txt"; return
      fi
      sleep "${FORK_POLL_S:-10}"
    done
    fork_env=(MAC_FORK_LOAD="$OUT/forks/$parent.snap")
  elif grep -q " $name\$" "$OUT/forks.txt"; then
    fork_env=(MAC_FORK_SAVE="$OUT/forks/$name.snap" MAC_FORK_STEP="$FORK_STEP")
  fi
  echo "$name start $(date +%s.%N)" >> "$OUT/telemetry/run_events.txt"
  # Allocator setting only (less fragmentation between twhin-bert batches); results unchanged.
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  local dev=$RUN_DEV; [ "${MAC_RUN_GPU:-1}" = 0 ] && dev=
  # the run's own seed (see MAC_KEYED_RNG above); the variable stays unset when no seed was asked for
  env ${MAC_KEYED_RNG:+MAC_KEYED_RNG="$MAC_KEYED_RNG-$seed_rep"} ${fork_env[@]+"${fork_env[@]}"} CUDA_VISIBLE_DEVICES="$dev" \
    "$HERE/run_one.sh" "$OUT/configs/$c.yaml" "$LOCAL/$name" > /dev/null 2>&1
  echo "$name end $(date +%s.%N)" >> "$OUT/telemetry/run_events.txt"
  rm -f "$LOCAL/$name"/{scripts,oasis,data}
  mkdir -p "$OUT/$name" && cp -r "$LOCAL/$name"/. "$OUT/$name"/ && rm -rf "$LOCAL/$name"
  echo "[job] $name $(cat "$OUT/$name/done.json")"
}
export -f run
xargs -P "$CONC" -L 1 bash -c 'run "$0" "$1"' < "$RUNS"
say "all runs finished"
if ! grep -qh '"rc": 0' "$OUT"/*_r*/done.json 2>/dev/null; then
  say "every run failed; skipping replay (see <run>/stdout.log)"
  REPLAY_N=0
fi
rm -rf "$T/progress"   # finished runs are complete in $OUT/<run>/
if [ -s "$FORKS" ]; then
  "$MAC_PY" "$HERE/fork_report.py" "$OUT" --json "$OUT/fork_report.json" > "$OUT/fork_report.txt" 2>&1 \
    || say "fork_report.py failed (see fork_report.txt)"
  cat "$OUT/fork_report.txt"
fi
# Determinism probe: resend recorded prompts one at a time to the same server and compare the
# replies (greedy decoding; differences come from batching, not sampling).
[ "${REPLAY_N:-300}" -gt 0 ] && { "$MAC_PY" "$HERE/replay.py" "$OUT" "http://localhost:$PORT/v1" "$SERVED" --n "${REPLAY_N:-300}" \
  > "$OUT/replay_summary.txt" 2>&1 || say "replay probe failed (see replay_summary.txt)"; }
kill $(jobs -p) 2>/dev/null || true
for f in "$OUT/telemetry/vllm_metrics.prom" "$OUT/telemetry/host.txt"; do
  [ -f "$f" ] && gzip -f "$f"
done
echo "{\"t_job_end\": $(date +%s.%N)}" > "$OUT/env/job_end.json"
"$MAC_PY" "$HERE/analyze.py" "$OUT" > "$OUT/summary.txt" 2>&1 || say "analyze.py failed (see summary.txt)"
tail -40 "$OUT/summary.txt"
du -sh "$OUT"
exit $?
}
