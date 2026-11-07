#!/usr/bin/env bash
# Run one MAC simulation in its own working directory, so concurrent runs do not share MAC's
# relative ./log, ./results and DB paths. Writes into RUN_DIR:
#   config.yaml
#   calls.jsonl.gz    every LLM call: ids, agent, step, caller, queued/start/end times, prompt,
#                     reply, top-5 logprobs, usage (incl. cached tokens if the server reports them)
#   channel.jsonl.gz  every channel message (LLM requests and platform actions): queued and
#                     picked-up times, step, agent, kind, caller
#   steps.jsonl       per step: phase end times (feed refresh, pre, actions, reflections, shared
#                     reflection, end) and the number of agents that acted and reflected
#   state/            per step: rng/<step>.pkl (Python random state), rec/<step>.json.gz (feeds);
#                     db/step<k>.db sqlite snapshots at MAC_SNAPSHOT_STEPS (default 25,50,75)
#   results/ (MAC's post_stats_data_*.npy and plots), log/ (MAC's logs), sim.db, stdout.log,
#   pid, done.json
# Usage: run_one.sh CONFIG.yaml RUN_DIR
# Env: MAC_SRC (patched MAC checkout), MAC_PY (client python), MAC_TWHIN_PATH (optional).
# The whole script is one { ... } block, so bash parses all of it before running any of it. bash otherwise
# reads a script from disk as it goes, and a fas sync that replaced this file mid-job (2026-11-06) left jobs
# 2-4 on a stale NFS handle: each ended silently after its runs, skipping replay, gzip and analyze.
{
set -uo pipefail
CFG=$(realpath "${1:?config}")
RUN_DIR=${2:?run dir}
MAC_SRC=$(realpath "${MAC_SRC:?set MAC_SRC}")
MAC_PY=${MAC_PY:-python}
# MAC's script runs `del os.environ["http_proxy"]` (and HTTP_PROXY) at import and crashes when
# they are unset; empty values keep its behaviour (no proxy) without editing their code.
export http_proxy=${http_proxy:-} HTTP_PROXY=${HTTP_PROXY:-}
mkdir -p "$RUN_DIR"/{log,results,db}
cd "$RUN_DIR"
for d in scripts oasis data; do ln -sfn "$MAC_SRC/$d" "$d"; done
cp "$CFG" config.yaml
export PYTHONPATH="$MAC_SRC${PYTHONPATH:+:$PYTHONPATH}"
export MAC_CALL_LOG="$PWD/calls.jsonl" MAC_CHANNEL_LOG="$PWD/channel.jsonl" MAC_STEP_LOG="$PWD/steps.jsonl"
export MAC_STATE_DIR="$PWD/state" MAC_SNAPSHOT_STEPS=${MAC_SNAPSHOT_STEPS:-25,50,75}
T0=$(date +%s.%N)
PID=
# On TERM/INT (job time limit, scancel) stop MAC and still write done.json, so a cut run keeps
# its records; rc 143 marks it.
trap 'TERMINATED=1; [ -n "$PID" ] && kill "$PID" 2>/dev/null' TERM INT
TERMINATED=0
"$MAC_PY" scripts/twitter_simulation/align_with_real_world/twitter_simulation_large.py \
  --config_path config.yaml > stdout.log 2>&1 &
PID=$!
echo "$PID" > pid   # job.sh's host sampler maps process samples to runs by this pid
wait "$PID"
RC=$?
# wait returns early when a trapped signal arrives; wait again for MAC to exit.
[ "$TERMINATED" = 1 ] && { wait "$PID" 2>/dev/null; RC=143; }
T1=$(date +%s.%N)
DB=$(MAC_PY_CFG=config.yaml "$MAC_PY" -c "import yaml,os;print(yaml.safe_load(open(os.environ['MAC_PY_CFG']))['data']['db_path'])")
[ -f "$DB" ] && mv "$DB" sim.db && rmdir db 2>/dev/null
NCALLS=$( [ -f calls.jsonl ] && wc -l < calls.jsonl || echo 0)
NSTEPS=$( [ -f steps.jsonl ] && wc -l < steps.jsonl || echo 0)
for f in calls.jsonl channel.jsonl; do [ -f "$f" ] && gzip -f "$f"; done
NPY=$(ls results/post_stats_data_*.npy 2>/dev/null | wc -l)
printf '{"rc": %d, "terminated": %d, "t_start": %s, "t_end": %s, "wall_s": %.0f, "calls": %d, "steps": %d, "npy": %d, "pid": %d}\n' \
  "$RC" "$TERMINATED" "$T0" "$T1" "$(awk "BEGIN{print $T1 - $T0}")" "$NCALLS" "$NSTEPS" "$NPY" "$PID" > done.json
cat done.json
exit $RC
}
