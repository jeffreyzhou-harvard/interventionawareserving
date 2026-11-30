# MAC replication telemetry (2026-11-05, revised after the adversarial review)

What the MAC replication jobs ([replication/mac](../replication/mac/README.md)) record, and which question each signal
answers. The goals are (1) to check the replication, (2) to size the full run from the pilot, and (3) to
characterise the workload for the serving work that follows, including fork-from-checkpoint experiments. The
instrumentation records times, counts and state only. It does not change what MAC sends, its order, or its
control flow. Every record is on by default in `job.sh` / `run_one.sh`.

## Per run (in `OUT/<condition>_r<k>/`)

| File | Source | Contents | Answers |
|---|---|---|---|
| `calls.jsonl.gz` | `mac.patch`, inference thread | one line per LLM call: message id, **request id** (sent as `X-Request-Id`), agent id, **step**, **caller** (`perform_action_by_llm`, `update_reflection_memory`, the shared-reflection call in `running`, ...), queued / start / end / logged times, **each HTTP attempt** (request and response time, status), full prompt, reply, top-5 logprobs, usage, finish reason, error | calls per step by type; prompt growth; output length; per-call latency; hidden client retries; replay and sampling analyses |
| `channel.jsonl.gz` | `mac.patch`, `Channel` | every message on any channel: queued and picked-up times, step, agent, kind (`llm` or the platform `ActionType`), caller | platform action latency by type; client overhead (queued → sent; reply ready → picked up; MAC polls every 0.1 s) |
| `steps.jsonl` | `mac.patch`, main loop | per step: end time of each phase (feed refresh, feed dump, state updates, agent actions, reflections, shared reflection, de-bunking and rest), agents that acted and reflected, **DB size and row counts per table** | where a step's time goes; activation per step; state growth |
| `state/rng/<step>.pkl` | `mac.patch` | Python `random` state at the start of each step (MAC seeds nothing) | exact re-runs and forks from step k |
| `state/rec/<step>.json.gz` | `mac.patch` | the rec table (each user's 5-post feed) after the step's refresh | feed overlap between runs and arms; recommender cost per step |
| `state/db/step<k>.db` | `mac.patch` | sqlite snapshot at the start of steps 25, 50, 75 (`MAC_SNAPSHOT_STEPS`) | fork points for the phase-2 design |
| `results/post_stats_data_*.npy` | MAC | cumulative likes, reposts, good and bad comments on malicious posts per step | the replication result (Figs. 2, 5a) |
| `sim.db`, `log/`, `stdout.log` | MAC | the platform DB and MAC's own logs | debugging and content analysis |
| `done.json`, `pid` | `run_one.sh` | exit code, whether it was terminated, start and end, calls, steps, process id | run health; maps host samples to runs |

## Per job (in `OUT/`)

| File | Every | Contents | Answers |
|---|---|---|---|
| `telemetry/vllm_req/vllm_req_front_<pid>.jsonl` | per request | `vllm_hooks/sitecustomize.py` in the API server: request id, prompt and generated tokens, finish reason, arrival, queued, scheduled, first- and last-token times | per-request queue, prefill and decode time, joined to `calls.jsonl` by request id |
| `telemetry/vllm_req/vllm_req_core_<pid>.jsonl` | per scheduling | the same hook in the engine core: request id, prompt tokens, **prefix-cache hit in tokens** (full blocks), time; a request scheduled twice was preempted | prefix reuse per call and per caller; preemptions |
| `telemetry/vllm_metrics.prom.gz` | 10 s | the full Prometheus dump: running and waiting requests, KV usage, prefix-cache queries and hits (tokens), prompt and generation token counters, TTFT / queue / prefill / decode / e2e histograms with buckets, preemptions | server load over time; whether KV or the batch binds; throughput |
| `vllm.log` | 10 s | vLLM's stats lines plus start-up numbers (KV blocks, max concurrency) | the same, plus the KV capacity |
| `telemetry/gpu.csv`, `gpu_procs.csv` | 5 s | GPU utilisation, memory, power, clock, temperature; memory per process | GPU idle time; memory per run's twhin-bert |
| `telemetry/host.txt.gz` | 15 s | load, free memory, %CPU and RSS of every process of the job | CPU and RAM per run |
| `telemetry/progress/<run>/` | 120 s | copies of active runs' steps, calls and channel logs (deleted when all runs finish) | progress mid-job; records survive a killed job |
| `partial/<run>/` | on kill | whatever a run had on node-local disk when the job was stopped | salvage after a time-out or `scancel` |
| `telemetry/run_events.txt` | per run | start and end of each run | concurrency over time |
| `replay.jsonl.gz`, `replay_summary.txt` | end | 300 recorded prompts resent one at a time: identical or not, first differing character, logprob deltas | how much batching changes greedy outputs |
| `meta.json`, `env/` | once | git and MAC revisions, patch stat, model snapshot, vLLM flags (incl. `--generation-config vllm`), de-bunk step, GPU and driver, CPUs and memory, pip freezes, vLLM start-up time, `lscpu` | reproducibility |
| `summary.txt`, `summary.json` | end | `analyze.py`: all of the above, results by condition with MAC's 90% interval, and a per-condition projection of the full run | pilot sizing |

All clocks are wall time (UTC, `TZ=UTC` in the job) except vLLM's queued/scheduled/token times, which are the engine's
monotonic clock; `vllm_clock_<pid>.json` holds both at process start to align them.

## Caveats

- vLLM 0.8.5's V1 engine never fills `cached_tokens` in replies, and OpenTelemetry tracing would fall back to the V0
  engine, so prefix hits and per-request timings come only from the hooks. They were checked on the VM to install
  and to record a synthetic request; the pilot is their first test on a live server (`analyze.py` prints how many
  server records it joined).
- Prefix-cache hits count full KV blocks (16 tokens), so a hit is rounded down.
- MAC retries a failed action itself (up to 2 times); those show as separate calls with the same agent and step.
- **Reasoning traces:** Qwen2.5-7B-Instruct has none; each call records `reasoning: null`.
- Overhead: one JSON line per call and per channel message (about 400 per run-step), a feed dump and a DB row count
  per step (timed as their own phase), and three DB snapshots per run. Size the full run's disk from the pilot's `du`.
