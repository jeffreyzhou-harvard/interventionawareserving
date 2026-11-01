# OASIS pilot harness (cross-branch scheduling and feed speculation)

Implements the telemetry requirements in [cross_branch_pilot_telemetry.md](../../docs/cross_branch_pilot_telemetry.md)
(X0–X7) and [speculation_pilot_telemetry.md](../../docs/speculation_pilot_telemetry.md) (R1–R6), as of 2026-11-01.
Those docs are not final. **Nothing here has run on a GPU.** Everything has been tested on the VM against
`stub_server.py`; the SGLang features were checked by reading the installed 0.5.10.post1 source on Cannon, and
`probe.py` confirms them on the first real job.

**Target (2026-11-01):** one full A100 80 GB on the charged `gpu` partition (3-day limit), not a gpu_test MIG
slice. Submissions are Michelle's. See "Workloads" and "Full-A100 settings" below.

## Workloads

Seeds give two workloads, each run and reported on its own, never pooled (Michelle, 2026-11-01):

| Workload | Branches | RNG key | Differ by |
|---|---|---|---|
| intervention (`*_int`) | `ctrl` (no intervention), `b1`–`b7` (agent k posts at t\*) | one shared key `crn` (common random numbers) | the intervention only |
| replicate (`*_rep`) | `r0`–`r7`, all intervention `b1` | `rep0`–`rep7`, one each | sampling noise only |

The key feeds both the platform's keyed RNG and the proxy's per-call sampling seed (stub check: `ctrl` and `b1`
got the same seed on all 40 shared calls; `r0` and `r1` on none). K sets are the first K branches of a workload,
so no set mixes the two. Every cross-branch arm family runs on both workloads (Michelle, 2026-11-01:
`--replicate-arms all`). She may trim the replicate copies before cross_job1/2 if timing_pilot shows the two
workloads with nearly the same prefix overlap and step times (`make_plans.py --replicate-arms iso,k4,...`).
`analyze.py` prints and stores (`by_workload`) the arms of each workload apart; gain_1 compares an arm only with
isolated runs of its own branches.

## Full-A100 settings

| Setting | MIG slice (before) | Full A100 80 GB | Why |
|---|---|---|---|
| KV pool | ~55–65k tokens | ~420k at mem-fraction 0.88 (36 layers × 8 KV heads × 128 × bf16 = 144 KiB/token) | Read from `server_config.json` capacity on the first job. About one 111-agent world fits; K ≥ 4 binds. |
| Attention backend | triton (flashinfer OOMed) | **triton, kept** | Under `--enable-deterministic-inference` only triton and fa3 keep the radix cache (`RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND`); flashinfer would turn it off in the det block only, so the fidelity pair would differ by more than the toggle. `timing_pilot` has one flashinfer arm to price the choice. |
| cuda-graph-max-bs | 64 | 256 | SGLang's own A100-80GB default; K = 8 has ~900 calls in flight. |
| chunked-prefill-size | 4096 | 4096 | Deterministic triton needs a multiple of 4096; same on every arm. |
| Cores, memory | 7 (2 / 1 / 4) | 16 (3 SGLang / 1 proxy / 12 clients), 64 GB | 8 concurrent OASIS clients. `cpu.jsonl` shows whether the proxy core saturates at K = 8. |
| Capacity axis (X1.4) | half KV, w30 | **World size** 30, 111 and a bigger world (Michelle, 2026-11-01); no KV-fraction arms | See "World-size axis". |
| Job split | two 12 h jobs | one job per plan, each under 3 days | Sized from `timing_pilot`. |

### World-size axis

The capacity axis is world size (30, 111, bigger), not a cut KV pool. The big world's size is set after
`timing_pilot` measures seconds per branch-step on the A100, and proposed to Michelle with its fairshare cost.

- **Profiles.** OASIS's bundled files hold at most 111 distinct people: `group_polarization/197_baoshou.csv` and
  `197_progressive.csv` are the same users (184 of 196 usernames shared) with different stance text, and each
  has only 182 distinct personas. Duplicated profiles would inflate cross-branch prefix sharing, so the big world
  needs its own file of distinct profiles: `make_plans.py --big-agents N --big-profiles CSV` refuses one without
  the other. Candidates: OASIS's own generator (`generator/twitter/gen.py`, LLM + RAG personas, and `ba.py`
  for a Barabási–Albert follow graph) or an external persona set (licence to check). The source changes the
  persona content as well as the count, so the 30 and 111 worlds may need to come from the same file.
- **More than 128 agents.** `OasisEnv` holds a 128-slot semaphore across each agent's step; with the fixed
  apply order's render barrier that deadlocks above 128 agents (seen on the stub at 222). `world.build_env`
  gives one slot per agent (no change at ≤ 128) and `sim_meta` records it as `llm_semaphore`.
- **Client bound.** One OASIS process is one asyncio loop with sqlite and 100 ms reply polling (the event
  channel replaces polling in fixed-order arms). `analyze.py` gives per arm the busy cores of each client process
  within its own step span and the event-loop lag, and sets `client_bound` when a client stays at ≥ 0.85 of a
  core or its median per-second p99 lag reaches 100 ms. `timing_pilot` runs the big world (iso and K = 2, one
  step) to check this before cross_job2.
- **Client floor, measured on the VM (2026-11-01).** One client against the stub (instant replies, fixed order,
  keyed RNG; synthetic profiles, valid for client cost only), seconds per step after the first:
  111 agents 2.2, 222 about 4–5, 444 6.5, 888 16–17. One core stays saturated (user time ≈ wall). This is a
  floor per branch: concurrent branches run in their own processes, so it does not grow with K while cores last
  (12 client cores on the `gpu` job). The big world's client binds if the A100's step time for one branch is
  near this floor; timing_pilot gives that number.

LPM falls back to FCFS when more than 128 requests wait; at K = 4 on 111 agents that can happen, and the policy
hook records it per scheduling decision.

## Pieces

| File | Role |
|---|---|
| `orchestrate.py` | Runs a plan on the node. Each block is one SGLang server plus one proxy. Items: warm-ups, arms, probe, calibration, replay. Writes `phases.jsonl` and `cpu.jsonl`, pins CPUs, and drops items that would overrun the deadline. `--dry-run` lists the branch-steps; `--stub` runs on the VM. |
| `make_plans.py` → `plans/*.json` | `timing_pilot` (27 branch-steps; 31 with a big world), `cross_job1` (547), `cross_job2` (662; 793 with a big world: its warm-up plus iso and K = 4 on both workloads), `speculation` (10). Every compared pair sits in one job. |
| `run_sim.py` | One OASIS process. Modes: `warmup` (world + snapshot at t\*), `branch` (restore + intervention), `stock`. |
| `world.py` | World construction and the fork layer, ported from the spike. |
| `instrument.py` | Client-side controls and records; it patches a live OASIS env and leaves OASIS unmodified. |
| `proxy.py` | Records every call and joins it to the server (headers → `rid`). Adds keyed seeds, logprobs, barrier priority and the pre-prefill endpoint, and samples `/metrics`. |
| `sglang_hooks/sitecustomize.py` | Logs the scheduling policy SGLang actually applies (### World-size axis

The capacity axis is world size (30, 111, bigger), not a cut KV pool. The big world's size is set after
`timing_pilot` measures seconds per branch-step on the A100, and proposed to Michelle with its fairshare cost.

- **Profiles.** OASIS's bundled files hold at most 111 distinct people: `group_polarization/197_baoshou.csv` and
  `197_progressive.csv` are the same users (184 of 196 usernames shared) with different stance text, and each
  has only 182 distinct personas. Duplicated profiles would inflate cross-branch prefix sharing, so the big world
  needs its own file of distinct profiles: `make_plans.py --big-agents N --big-profiles CSV` refuses one without
  the other. Candidates: OASIS's own generator (`generator/twitter/gen.py`, LLM + RAG personas, and `ba.py`
  for a Barabási–Albert follow graph) or an external persona set (licence to check). The source changes the
  persona content as well as the count, so the 30 and 111 worlds may need to come from the same file.
- **More than 128 agents.** `OasisEnv` holds a 128-slot semaphore across each agent's step; with the fixed
  apply order's render barrier that deadlocks above 128 agents (seen on the stub at 222). `world.build_env`
  gives one slot per agent (no change at ≤ 128) and `sim_meta` records it as `llm_semaphore`.
- **Client bound.** One OASIS process is one asyncio loop with sqlite and 100 ms reply polling (the event
  channel replaces polling in fixed-order arms). `analyze.py` gives per arm the busy cores of each client process
  within its own step span and the event-loop lag, and sets `client_bound` when a client stays at ≥ 0.85 of a
  core or its median per-second p99 lag reaches 100 ms. `timing_pilot` runs the big world (iso and K = 2, one
  step) to check this before cross_job2.
- **Client floor, measured on the VM (2026-11-01).** One client against the stub (instant replies, fixed order,
  keyed RNG; synthetic profiles, valid for client cost only), seconds per step after the first:
  111 agents 2.2, 222 about 4–5, 444 6.5, 888 16–17. One core stays saturated (user time ≈ wall). This is a
  floor per branch: concurrent branches run in their own processes, so it does not grow with K while cores last
  (12 client cores on the `gpu` job). The big world's client binds if the A100's step time for one branch is
  near this floor; timing_pilot gives that number.

LPM falls back to FCFS above 128 waiting requests). |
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
| X1.1 real forks, replicate | plans, `run_sim --mode branch` | Warm-up of 3 steps, then 8 steps after t\*. Two workloads (see Workloads). |
| X1.2 baselines (a), (b) | `iso*` arms (flush each), `seq_noflush` | Every flush is retried until it returns 200, and every attempt is recorded. |
| X1.3 K ∈ {2, 4, 8} | `cross_job1` | Per workload. |
| X1.4 capacity axis | world-size axis: `w30`, `w111`, `cross_job2` `big` block | Big world only once `--big-agents` and `--big-profiles` are set. |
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
2. **Sampling seeds:** decided (2026-11-01) as the two workloads above, all arm families on both.
3. **Interventions** are a seed post by agent k at t\*, as in the spike.

## Before the first real job

`setup_client_env.sh` (CPU job) builds `~/envs/oasis-client` and caches Qwen3-4B-Instruct-2507. Then run
`timing_pilot` on `gpu` (command in `job.sh`; 2 h limit, likely about 1 h: five server start-ups and 27
branch-steps) and read `*/probe.json`, the capacity in `*/server_config.json`, the prompt lengths, and the seconds
per branch-step for each workload and K = 8 before sizing the long jobs. The MIG-era per-step numbers do not
carry over.

Test everything on the VM with the stub (no GPU):

```bash
python3 make_plans.py && python3 orchestrate.py --plan plans/cross_job2.json --out /tmp/x --dry-run
```
