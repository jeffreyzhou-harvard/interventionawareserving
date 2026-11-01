# OASIS pilot harness (cross-branch scheduling and feed speculation)

Implements the telemetry requirements in [cross_branch_pilot_telemetry.md](../../docs/cross_branch_pilot_telemetry.md)
(X0–X7) and [speculation_pilot_telemetry.md](../../docs/speculation_pilot_telemetry.md) (R1–R6), as of 2026-11-01.
Those docs are not final. **Nothing here has run on a GPU.** Everything has been tested on the VM against
`stub_server.py`; the SGLang features were checked by reading the installed 0.5.10.post1 source on Cannon, and
`probe.py` confirms them on the first real job.

## Pieces

| File | Role |
|---|---|
| `orchestrate.py` | Runs a plan on the node. Each block is one SGLang server plus one proxy. Items: warm-ups, arms, probe, calibration, replay. Writes `phases.jsonl` and `cpu.jsonl`, pins CPUs, and drops items that would overrun the deadline. `--dry-run` lists the branch-steps; `--stub` runs on the VM. |
| `make_plans.py` → `plans/*.json` | `timing_pilot` (11 branch-steps), `cross_job1` (275), `cross_job2` (366), `speculation` (10). Every compared pair sits in one job. |
| `run_sim.py` | One OASIS process. Modes: `warmup` (world + snapshot at t\*), `branch` (restore + intervention), `stock`. |
| `world.py` | World construction and the fork layer, ported from the spike. |
| `instrument.py` | Client-side controls and records; it patches a live OASIS env and leaves OASIS unmodified. |
| `proxy.py` | Records every call and joins it to the server (headers → `rid`). Adds keyed seeds, logprobs, barrier priority and the pre-prefill endpoint, and samples `/metrics`. |
| `sglang_hooks/sitecustomize.py` | Logs the scheduling policy SGLang actually applies (LPM falls back to FCFS above 128 waiting requests). |
| `probe.py`, `calibrate.py`, `replay_requests.py` | Checks SGLang features, runs the cost-model sweep, and measures logprob overhead. |
| `replay_check.py`, `render_check.py`, `spec_cost.py` | Offline checks: action-log replay (R1.3), byte-exact prompt rendering and prompt anatomy (R2.5), speculation CPU cost (R4.6). |
| `analyze.py` | Per-arm summary and gain_1 → `summary.json`. |
| `job.sh`, `setup_client_env.sh` | Cannon wrappers: run one plan, and build the client env. |

## Requirement map

| Req | Where | Notes |
|---|---|---|
| X0.1 fixed apply order, keyed RNG | `instrument.ApplyGate`, `KeyedRandom` | Every agent renders its observation, then actions apply in ascending agent id. Refresh and RANDOM recsys draws are keyed on (world seed, branch, stream, agent/user, step, n). The applied order is logged per step. Stub check: one branch alone and three concurrent copies give identical tables; stock copies do not. Refresh still writes trace rows in arrival order, which changes trace ids only, not prompts. |
| X0.2 no timeouts/retries | `run_sim.py` | Own `AsyncOpenAI` client: timeout 3600 s, `max_retries=0`. Failed, empty and retried calls are counted, and any of them marks the arm rejected in `analyze.py`. |
| X0.3 per-token normalisation | `analyze.py` | `s_per_1k_tokens` and `s_per_1k_uncached_prompt`. |
| X0.4 context length | `make_plans.py --context-length` | Default 32768. Prompt length per call is recorded, so the pilot gives the growth per step. |
| X1.1 real forks, replicate | plans, `run_sim --mode branch` | Warm-up of 3 steps, then 8 steps after t\*. Branches b1–b7 (agent k posts at t\*). `rep` has no intervention and a different RNG key. |
| X1.2 baselines (a), (b) | `iso*` arms (flush each), `seq_noflush` | Every flush is retried until it returns 200, and every attempt is recorded. |
| X1.3 K ∈ {2, 4, 8} | `cross_job1` | |
| X1.4 capacity axis | `cross_job2` `halfkv` block, `w30` world | Half KV is `max_total_tokens_frac: 0.5` of the measured pool. |
| X1.5 fcfs/lpm, priority | `cross_job2` `lpm` and `prio` blocks, policy hook | Priority = 1000 − the branch's calls in flight. Needs `--enable-priority-scheduling` (preemption threshold 10 by default). |
| X1.6 fidelity pair | `det` block | Only `--enable-deterministic-inference` toggles. Fixed order. |
| X1.7 ABBA, repeats | `cross_job1` (iso/k4), `cross_job2` (fcfs/lpm) | |
| X1.8 staggered | `fcfs3` block, `layout: staggered` | Last in the job, so the deadline guard drops it first. |
| X2 join keys, server records | proxy `rid`; `--export-metrics-to-file` | The export gives received/finished times, queue, prefill-finish, inference time, cached tokens and retractions per request. `--enable-request-time-stats-logging` is unused in 0.5.10's code. Batch logs: `--decode-log-interval 1`, `SGLANG_LOG_MS=1`, `SGLANG_LOG_FORWARD_ITERS=1`. Time to first token is not reported for non-streaming calls. |
| X3, R3 timelines, CPU, lag | `instrument` `agent_steps` and `steps`; `orchestrate.CpuSampler` | Monotonic clock with wall anchors. Render, platform round trips, HTTP send/receive, tools, astep return, gate wait. Per-process CPU every second by role. 10 ms loop-lag ticker. Pinning: 2 cores SGLang, 1 proxy, rest clients. Step-index skew is in `analyze.py`. |
| X4 sharing bound vs realised | `analyze.py` `sharing` | The bound is the longest prefix in characters of the serialised messages (an approximation). `render_check.py --tokenizer` gives tokens. |
| X5, R4.5 cost model | `calibrate.py`, batch-log parsing | Points that would not fit the KV pool are skipped. |
| X6, R5.5 overheads | logprobs on everywhere; `replay_requests.py` | |
| X7, R6 metadata | `run_meta.json`, `server_config.json`, `sim_meta/*.json` | |
| R1.1 DB snapshots | `--db-snapshots` | Taken before and after `update_rec_table` and timed. |
| R1.2 platform action log | `platform_actions` | Every dequeued message with args and full result, including refresh and listen_from_group. |
| R1.3 replay check | `replay_check.py` | Passes on the stub run. |
| R1.4 RNG | `--log-rng`, `DrawCounter` | State at step start and before each refresh. Draws are counted per calling module. |
| R1.5, R1.6 | `sim_meta` | RANDOM recsys records the globals as unused; platform parameters and `OASIS_DB_PATH` are recorded. |
| R2.1, R2.2 | proxy | Full request and response, top-5 logprobs, reasoning (null for this model), `x-stainless-retry-count`. `--enable-cache-report` is on. |
| R2.3 slot mapping, the 28-of-30 | `agent_steps` | **Explained:** the profile CSV has multi-line fields, so the spike's "first 31 lines" held 28 profiles. `world.subset_profiles` now parses the CSV. |
| R2.4 | as X0.2 | |
| R2.5 render check | `render_check.py` | Byte-exact on the stub run. Token-level LCP needs `--tokenizer`. |
| R4.4 live pre-prefill | `--preprefill alt`, proxy `/mw/preprefill` | One step of each pair (keyed coin). The prefix-only request uses the agent's last tools and parameters, with `max_tokens=1`. |
| R4.6 speculation CPU | `spec_cost.py` | |
| R5 run design | `speculation` plan | Stock order, global RNG, 10 steps, RANDOM recsys. Actions include comment (R5.3). |

## Decisions to review

1. **Event-driven platform replies in fixed-order arms.** OASIS agents poll for platform replies every 100 ms. Fixed
   order serialises the apply phase, which would add about 0.1 s per agent per step (about 11 s at 111 agents; 3×
   slower steps on the stub). Fixed-order arms therefore wake on reply (`--channel event`). Stock (speculation) runs
   keep polling, because the speculation window depends on it.
2. **Sampling seeds** are keyed on (world seed, branch, agent, step, call), as the doc keys RNG on branch. Sibling
   branches then get different sampling noise. `--rng-key` can share one key across branches (common random
   numbers) if that is preferred.
3. **Interventions** are a seed post by agent k at t\*, as in the spike.

## Before the first real job

`setup_client_env.sh` (CPU job) builds `~/envs/oasis-client` and caches Qwen3-4B-Instruct-2507. Then run
`timing_pilot` and read `*/probe.json` and the seconds per branch-step before sizing the long jobs.

Test everything on the VM with the stub (no GPU):

```bash
python3 make_plans.py && python3 orchestrate.py --plan plans/cross_job2.json --out /tmp/x --dry-run
```
