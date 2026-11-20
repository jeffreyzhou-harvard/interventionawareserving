#!/usr/bin/env bash
# Cannon GPU job (one A100) for step 2 of the replication plan (README, "Replication status and plan"): resend the
# same recorded benign action prompts to several vLLM setups and compare how often the model reposts. No
# simulation runs; about 1-1.5 A100-h for 2 x 400 prompts per setup.
#
#   label  server                                                      client requests in flight
#   A      vLLM 0.8.5, --generation-config vllm, prefix caching on      1    our job.sh server
#   A20    same server as A                                             20   batching alone
#   B      vLLM 0.8.5, default generation config (Qwen2.5: rep. 1.05)   1    decoding defaults alone
#   B20    same server as B                                             20   their setup if they ran vLLM >= 0.8
#   C      vLLM 0.7.3, defaults (no model generation config, no         20   their setup if they ran vLLM 0.7.x
#          prefix caching)
# Same model, served name, 0.9 / block 32 (their run_vllm-1.sh) and request (temperature 0, MAC's stop tokens).
#
# Needs: setup.sh as for job.sh, plus a vLLM 0.7.3 venv, once (CPU job):
#   VLLM_ENV=$MAC_ROOT/envs/vllm-073 VLLM_VERSION=0.7.3 VLLM_TRANSFORMERS=4.49.0 bash replication/mac/setup.sh
# Run from the repo root, e.g.
#   printf 'gpu\n03:00:00\n8\n64G\n' | FAS_NODEPS=1 fas gpu env OUTS="$HOME/projects/interventionawareserving/outputs/mac/full_b1_58073728 \
#       $MAC_ROOT/outputs/full_b2_58335230 $MAC_ROOT/outputs/full_b3_58335281 $MAC_ROOT/outputs/full_b4_58335356" \
#       bash replication/mac/action_probe_job.sh
# Env: OUTS (job outputs holding <run>/calls.jsonl.gz; needed only for the first setup, which writes the sample),
#      SETUPS (default "A A20 B B20 C"), N (prompts per stratum, 400), PROBE_DIR (default $MAC_ROOT/outputs/probe_<job id>).
# Then: python replication/mac/action_probe.py report "$PROBE_DIR" --baseline A --measured 0.213
{
set -euo pipefail
HERE=$(realpath replication/mac)
MAC_ROOT=${MAC_ROOT:-/n/netscratch/hoffman_lab/Lab/$USER/mac}
export HF_HOME=${HF_HOME:-$MAC_ROOT/hf} HF_HUB_OFFLINE=1 TZ=UTC
MAC_SRC=${MAC_SRC:-$MAC_ROOT/src/mac-b6daeff}
MAC_PY=${MAC_ENV:-$MAC_ROOT/envs/mac-client}/bin/python
VLLM_085=${VLLM_ENV:-$MAC_ROOT/envs/vllm-mac}
VLLM_073=${VLLM_073_ENV:-$MAC_ROOT/envs/vllm-073}
MODEL=Qwen/Qwen2.5-7B-Instruct
SERVED=/mnt/petrelfs/renqibing/workspace/models/qwen   # MAC's model_type, as in job.sh
CSV=${CSV:-$MAC_SRC/data/our_twitter_sim/nodefense/test_1000_good_bad_random_bernoulli_wlx_nodefense.csv}
SETUPS=${SETUPS:-A A20 B B20 C}
N=${N:-400}
PROBE_DIR=${PROBE_DIR:-$MAC_ROOT/outputs/probe_${SLURM_JOB_ID:-local}}
SAMPLE=${SAMPLE:-$PROBE_DIR/sample.json.gz}
PORT=${PORT:-$(python3 -c 'import socket; s=socket.socket(); s.bind(("", 0)); print(s.getsockname()[1])')}
mkdir -p "$PROBE_DIR"
T0=$(date +%s); say() { echo "[probe $(( $(date +%s) - T0 ))s] $*"; }
VPID=""
stop_server() { [ -n "$VPID" ] && kill "$VPID" 2>/dev/null && wait "$VPID" 2>/dev/null || true; VPID=""; }
trap stop_server EXIT

# server <venv> <name> <extra args...>: start vLLM on $PORT, wait for /health
server() {
  local env=$1 name=$2; shift 2
  stop_server
  local args=(serve "$MODEL" --served-model-name "$SERVED" --port "$PORT" --gpu-memory-utilization 0.9
              --block-size 32 --max-model-len 32768 --disable-log-requests "$@")
  echo "$env/bin/vllm ${args[*]}" > "$PROBE_DIR/server_$name.cmd"
  say "server $name: vLLM $("$env/bin/python" -c 'import vllm; print(vllm.__version__)') $*"
  "$env/bin/vllm" "${args[@]}" > "$PROBE_DIR/server_$name.log" 2>&1 &
  VPID=$!
  for _ in $(seq 1 180); do
    curl -sf "localhost:$PORT/health" >/dev/null && { say "server $name ready"; return 0; }
    kill -0 "$VPID" 2>/dev/null || break
    sleep 5
  done
  say "server $name did not start"; tail -40 "$PROBE_DIR/server_$name.log"; exit 1
}

probe() {  # probe <label> <conc> <note>
  # shellcheck disable=SC2086
  "$MAC_PY" "$HERE/action_probe.py" run ${OUTS:-} --csv "$CSV" --n "$N" --sample "$SAMPLE" --probe-dir "$PROBE_DIR" \
    --base-url "http://localhost:$PORT/v1" --model "$SERVED" --label "$1" --conc "$2" --note "$3"
}

current=""
for s in $SETUPS; do
  case $s in
    A|A20) want=A; [ "$current" = A ] || server "$VLLM_085" A --enable-prefix-caching --generation-config vllm ;;
    B|B20) want=B; [ "$current" = B ] || server "$VLLM_085" B --enable-prefix-caching ;;
    C)     want=C; [ "$current" = C ] || server "$VLLM_073" C ;;
    *) say "unknown setup $s"; exit 1 ;;
  esac
  current=$want
  case $s in
    A)   probe A 1  "vLLM 0.8.5, --generation-config vllm (job.sh), 1 in flight" ;;
    A20) probe A20 20 "vLLM 0.8.5, --generation-config vllm (job.sh), 20 in flight" ;;
    B)   probe B 1  "vLLM 0.8.5 default generation config (Qwen2.5 repetition_penalty 1.05), 1 in flight" ;;
    B20) probe B20 20 "vLLM 0.8.5 default generation config, 20 in flight" ;;
    C)   probe C 20 "vLLM 0.7.3 defaults (no model generation config, no prefix caching), 20 in flight" ;;
  esac
done
stop_server
"$MAC_PY" "$HERE/action_probe.py" report "$PROBE_DIR" --baseline A --measured "${MEASURED:-0.213}" | tee "$PROBE_DIR/report.txt"
exit 0
}
