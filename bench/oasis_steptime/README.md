# OASIS pilot harness (cross-branch scheduling and feed speculation)

Implements the telemetry requirements in [cross_branch_pilot_telemetry.md](../../docs/cross_branch_pilot_telemetry.md)
(X0–X7) and [speculation_pilot_telemetry.md](../../docs/speculation_pilot_telemetry.md) (R1–R6), as of 2026-11-01.
Those docs are not final. **Nothing here has run on a GPU.** Everything has been tested on the VM against
`stub_server.py`; the SGLang features were checked by reading the installed 0.5.10.post1 source on Cannon, and
`probe.py` confirms them on the first real job.

**Target (2026-11-01):** one full A100 80 GB on the charged `gpu` partition (3-day limit), not a gpu_test MIG
slice. Submissions are Michelle's. See "Workloads", "Stages", "Profiles" and "Full-A100 settings" below.

## Workloads

Seeds give two workloads, each run and reported on its own, never pooled (Michelle, 2026-11-01):

| Workload | Branches | RNG key | Differ by |
|---|---|---|---|
| intervention (`*_int`) | `ctrl` (no intervention), `b1`–`b7` (agent k posts at t\*) | one shared key `crn` (common random numbers) | the intervention only |
| replicate (`*_rep`) | `r0`–`r7`, all intervention `b1` | `rep0`–`rep7`, one each | sampling noise only |

The key feeds both the platform's keyed RNG and the proxy's per-call sampling seed (stub check: `ctrl` and `b1`
got the same seed on all 40 shared calls; `r0` and `r1` on none). SGLang uses that seed only with
`--enable-deterministic-inference`, so every cross-branch server runs deterministic (decision 4) and the key covers
the model's sampling too. K sets are the first K branches of a workload,
so no set mixes the two. Every cross-branch arm family runs on both workloads (Michelle, 2026-11-01:
`--replicate-arms all`). She may trim the replicate copies before cross_job1/2 if timing_pilot shows the two
workloads with nearly the same prefix overlap and step times (`make_plans.py --replicate-arms iso,k4,...`).
`analyze.py` prints and stores (`by_workload`) the arms of each workload apart; gain_1 compares an arm only with
isolated runs of its own branches.

## Full-A100 settings

| Setting | MIG slice (before) | Full A100 80 GB | Why |
|---|---|---|---|
| KV pool | ~55–65k tokens | ~420k at mem-fraction 0.88 (36 layers × 8 KV heads × 128 × bf16 = 144 KiB/token) | Read from `server_config.json` capacity on the first job. At 30 agents a branch-step is ~100–150k tokens: K ≤ 3 fits, K = 4 is at the edge, K = 8 overflows. |
| Attention backend | triton (flashinfer OOMed) | **triton, kept** | Under `--enable-deterministic-inference` only triton and fa3 keep the radix cache (`RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND`); every cross-branch arm is deterministic (decision 4), so flashinfer would turn the cache off. `timing_pilot` has one normal-mode flashinfer arm to price the choice. |
| cuda-graph-max-bs | 64 | 256 | SGLang's own A100-80GB default; K = 8 has ~900 calls in flight. |
| chunked-prefill-size | 4096 | 4096 | Deterministic triton needs a multiple of 4096; same on every arm. |
| Cores, memory | 7 (2 / 1 / 4) | 16 (3 SGLang / 1 proxy / 12 clients), 64 GB | 8 concurrent OASIS clients. `cpu.jsonl` shows whether the proxy core saturates at K = 8. |
| Capacity axis (X1.4) | half KV, w30 | **World size** 30, 111 and a bigger world (Michelle, 2026-11-01); no KV-fraction arms | `plans/size_axis.json`, stage 2. |
| Job split | two 12 h jobs | one job per plan, each under 3 days | Sized from `timing_pilot`. |

## Stages

Every arm runs on the 30-agent world first, then on the larger ones (Michelle, 2026-11-01).
`make_plans.py --world N` writes one stage's suite to `plans/w<N>/` (timing_pilot, cross_job1, cross_job2,
speculation, the same arms at every size); `plans/size_axis.json` runs iso and K = 4 on each world size
(30, 111, and `--big-agents N` once set) in one job.

| Stage | Plans | Branch-steps |
|---|---|---|
| 1: 30 agents | `w30/timing_pilot` → `w30/cross_job1`, `w30/cross_job2`, `w30/speculation` | 33, 675, 323, 10 |
| 2: 111 and bigger | `w111/*` (same arms), `size_axis` (30, 111, big) | 33, 675, 323, 10; 262 without the big world |

A 30-agent branch-step costs about a quarter of a 111-agent one in tokens, so stage 1 is the cheap stage; its
timing_pilot gives seconds per branch-step at 30 on the A100 and sizes the rest of stage 1.

**What the 30-agent stage can tell us before the bigger runs**
- The whole harness on the real model: probe results, rejected-arm rate (failed, retried calls, exceptions), the
  same-work check (deterministic arms must match their isolated runs), the deterministic slowdown and the
  normal-mode realism pair, replay and render checks, record sizes.
- gain_1 across the KV boundary on its own: K = 2 fits, K = 4 is at the edge, K = 8 overflows (retractions,
  queueing). This is the first measurement of whether cross-branch concurrency pays at all, and how it falls as
  the pool binds.
- Prefix sharing per workload: how fast intervention (shared-seed) branches diverge from the control, and how
  much replicates share, as realised cached tokens against the sharing bound.
- The policy comparisons (fcfs vs lpm, staggered start), the offline gain-2 bound (decision 5), and the cost-model
  calibration at this batch size.
- Speculation statistics (windows, pre-prefill on vs off, replay check) for a small world.
- Seconds per branch-step at 30, which with the 111 timing_pilot gives the per-agent scaling used to size the
  big world.

**What it cannot tell us**
- Large-batch behaviour: at 30 agents a step has 30 × K calls (240 at K = 8), so at small K the GPU is
  underfilled and packing branches together looks better than it will when one branch already fills the
  batch. gain_1 at 30 is an upper-side estimate for 111+.
- The step tail as the world grows: stragglers and the barrier wait scale with agents per step.
- KV pressure at a given K for bigger worlds: a 111-agent world fills the pool near K = 3–4 instead of 3–4
  branches of 30 agents; the same K is a different regime.
- LPM's fallback to FCFS above 128 waiting requests, which 30-agent arms reach only at K = 8.
- Client binding: at 30 agents the client costs well under a second per step; only the big world tests it.
- Population effects on sharing: with the RANDOM recsys a small world has fewer posts, so an intervention's post
  reaches more feeds sooner and branches diverge faster; feed overlap between agents is also higher. Sharing
  measured at 30 does not carry over to 111+ without stage 2.

## Profiles

Every world is cut from one persona set made with OASIS's own Twitter generator recipe (Michelle, 2026-11-01):
`gen_profiles.py` (run by `gen_job.sh`) generates N personas (default 1500) and writes
`profiles_<n>.csv` for each size as the first n personas, so worlds are nested and persona content does not
change with size. Plans read `$PROFILES_DIR/profiles_<n>.csv`; `job.sh` needs `PROFILES_DIR`.

- **Faithful to OASIS** (`generator/twitter/gen.py`, `rag.py`, `ba.py` at ca8caa5): demographic sampling and
  probabilities, the profile prompt verbatim, the `RAG: …\n\nPrompt: …` message, temperature 0.7, JSON output
  {realname, username, bio, persona}, 5 retries, random follow graph at ba.py's mean out-degree (7000 edges on
  997 agents, about 7), empty `previous_tweets` (worlds start with no posts; the warm-up makes them).
- **Filled in, because OASIS does not ship it:** rag.py retrieves examples from `complete_user_char.csv` through a
  prebuilt Chroma store of bge-m3 embeddings; neither is in the repo. The corpus here is the distinct real
  profiles bundled with OASIS (461 documents from anonymous_topic_200_1h and group_polarization), embedded with
  bge-m3, top 4 by cosine (langchain's default; rag.py's `top_k=3` is not a retriever option). Some examples are
  real public accounts (e.g. CNN This Morning) and the group_polarization personas repeat their stance sentence.
  network.py's topic-based following needs `new_stars.csv`, also missing, so the follow graph is ba.py's random
  one, drawn per world size so small worlds are not sparse slices of the big one.
- **Fixed:** gen.py passes MBTI and gender in swapped order, so its prompts read "gender: INTJ";
  `--keep-oasis-swap` reproduces that. The fix is on by default (accepted by Michelle, 2026-11-01).
- **Real names are assigned, not generated** (Michelle, 2026-11-01, after job 56891403 below). Each persona gets a
  distinct full name from `data/names.json` (`build_names.py`; public-domain US data: SSA first names, top 300
  per 5-year birth cohort and sex, birth year = 2026 − age, cohorts 1950–2005, "other" from the cohort's unisex
  names; Census 2010 surnames, top 3000 by count). The prompt's Input block gets `realname: <name>` and one
  sentence, "Use the given realname unchanged."; retrieval still uses OASIS's prompt without it. A reply with
  another name is rejected (`name_mismatch`) and retried. `--names model` restores OASIS's behaviour.
- **Duplicates** (same username or same real name, ignoring case, or same persona) are regenerated with a new seed.
- **Run records:** every call with its full request and response, top-5 logprobs, `reasoning` (null per call:
  Qwen3-4B-Instruct-2507 does not think; `generate_meta.json` says so), parse failures, duplicates and
  `finish_reason=length` counts.
- **Efficiency:** about 3k characters (~800 tokens) per prompt and a few hundred output tokens, prefill-heavy, no
  shared prefix beyond the template's first words, one draw per prompt (no `n>1` to gain). Retrieval runs on the
  GPU before SGLang starts. 1500 calls fit one gpu_test MIG slice (fairshare-exempt); a pilot of the first 50
  gives the rate.
- Stub-tested on the VM (200 personas, lexical embedder): 9 parse failures retried, no duplicates, nested
  worlds of 30, 111 and 150; a 30-agent world from them runs in OASIS.
- **First real set: job 56891403** (`gpu_test`, 23 min, 2026-11-01; `outputs/profiles/gen_56891403`, small files
  fetched to the VM, `calls.jsonl.gz` (93 MB) on Cannon only). 4131 calls for **1106 personas, not 1500**: no
  parse or HTTP failures and no length cuts, but 3025 duplicate usernames and 394 personas dropped after 6
  attempts. Cache hit 63%. `profiles_30.csv` and `profiles_111.csv` are written, so stage 1 and 2 are covered;
  the big world is capped at 1106 agents from this set.
  **Open: names collapse.** The model reuses a few names (185 distinct real names in 4131 replies; "Ethan Reed"
  508 times). Usernames are unique by construction and persona texts are distinct (1092 of 1106 by their first
  60 characters), but the 111-agent world has 52 distinct real names (Ethan Reed ×11) and the 30-agent world 24.
  Names appear in system prompts and in feeds, so this adds shared tokens across agents and is unlike a real
  population. **Decided (Michelle, 2026-11-01):** assign names outside the model and reject repeated real
  names (above); regenerated as job 56896703 (`gpu_test`, 2026-11-01): 1917 calls for **1429 personas**, every
  real name and username distinct, no name mismatches, no parse/HTTP failures or length cuts; 488 duplicate
  usernames (400 of them the placeholder `user123`) and 71 personas dropped after 6 attempts. 35 kept personas
  have placeholder-style usernames (`user<digits>`), 4 of them in the 111-agent world. Bios often restate the
  profession and topics word for word, and personas name the MBTI type (as OASIS's prompt invites). A 10-persona
  sample is in `outputs/profiles/gen_56896703/sample10.md`.
  **Placeholder usernames are now rejected too** (Michelle, 2026-11-01). **Current set: job 56898427**
  (`gpu_test`, 2026-11-01; `PROFILES_DIR=outputs/profiles/gen_56898427`): 2213 calls for **1371 personas**, no
  repeated real names or usernames, no placeholders, no name mismatches; 842 placeholder replies retried, 129
  personas dropped after 6 attempts. Dropped draws leave gaps, so the 111-agent world is draws 0–117; a draw
  whose replies kept hitting a placeholder is missing, a small selection on whatever triggers it. Sample:
  `outputs/profiles/gen_56898427/sample10.md`.

### Bigger worlds

- **More than 128 agents.** `OasisEnv` holds a 128-slot semaphore across each agent's step; with the fixed
  apply order's render barrier that deadlocks above 128 agents (seen on the stub at 222). `world.build_env`
  gives one slot per agent (no change at ≤ 128) and `sim_meta` records it as `llm_semaphore`.
- **Client bound.** One OASIS process is one asyncio loop with sqlite and 100 ms reply polling (the event
  channel replaces polling in fixed-order arms). `analyze.py` gives per arm the busy cores of each client process
  within its own step span and the event-loop lag. `client_bound` is True when a client stays at ≥ 0.85 of a
  core over its step span (None without two CPU samples in it). Lag is reported but not used: on the stub
  (0.8 s steps) every second held a ~190 ms boundary block at only 0.35 busy cores, so per-second lag measures
  the longest block, not saturation; the old rule (median p99 lag ≥ 100 ms) fired on 30 of 32 stub arms.
- **Client floor, measured on the VM (2026-11-01).** One client against the stub (instant replies, fixed order,
  keyed RNG; synthetic profiles, valid for client cost only), seconds per step after the first:
  111 agents 2.2, 222 about 4–5, 444 6.5, 888 16–17. One core stays saturated (user time ≈ wall). This is a
  floor per branch: concurrent branches run in their own processes, so it does not grow with K while cores last
  (12 client cores on the `gpu` job). The big world's client binds if the A100's step time for one branch is
  near this floor.
- **Timing pilots on the A100 (2026-11-01).** 56900853 measured the NFS home, not the GPU: OASIS's sqlite commits
  took 0.1–0.3 s per platform action and forward passes filled 21–40% of arm walls. With the DBs on node-local
  disk (56915450) they fill 77–96%, arm walls fell 2–4×, and deterministic mode costs 1.5–1.7× over normal
  (prefill 1.4×, decode 2.3×). Start-up was then 54% of the job: ~5 min of imports before the first server logged,
  ~200 s per later server, ~47 s per client launch, all from the NFS envs and HF cache. `pack_stage.sh` unpacks
  packed copies to node-local disk at job start; `stage_check.sh` times it. `analyze.py` reads sglang.log stamps in
  the node's time zone (they are naive local time; read in UTC every event fell outside its arm).
- **Size.** Proposed to Michelle with its fairshare cost once the 30- and 111-agent timing pilots give seconds
  per branch-step; the persona set (1500) covers up to 1500 agents.

LPM falls back to FCFS when more than 128 requests wait; at K = 4 on 111 agents that can happen, and the policy
hook records it per scheduling decision.

## Pieces

| File | Role |
|---|---|
| `orchestrate.py` | Runs a plan on the node. Each block is one SGLang server plus one proxy. Items: warm-ups, arms, probe, calibration, replay. Writes `phases.jsonl` and `cpu.jsonl`, pins CPUs, and drops items that would overrun the deadline. `--dry-run` lists the branch-steps; `--stub` runs on the VM. |
| `make_plans.py` → `plans/w<N>/*.json`, `plans/size_axis.json` | One stage's suite per world size, and the size axis (see Stages). Every compared pair sits in one job. |
| `gen_profiles.py`, `gen_job.sh` | The persona set and the per-size profile files (see Profiles). |
| `run_sim.py` | One OASIS process. Modes: `warmup` (world + snapshot at t\*), `branch` (restore + intervention), `stock`. |
| `world.py` | World construction and the fork layer, ported from the spike. At import it fixes one OASIS ca8caa5 bug (`_patch_quote_reports`): a feed holding a quote post raised `UnboundLocalError` on `num_reports`, so the whole refresh failed (59 of 120 refreshes in smoke job 56941866; 13-22 of 60 per sim in 56915450). Runs before 2026-11-01's fix had it; sim meta lists the patches (`oasis_patches`). |
| `instrument.py` | Client-side controls and records; it patches a live OASIS env and leaves OASIS unmodified. |
| `proxy.py` | Records every call and joins it to the server (headers → `rid`). Adds keyed seeds, logprobs, barrier priority and the pre-prefill endpoint, and samples `/metrics`. |
| `sglang_hooks/sitecustomize.py` | Logs the scheduling policy SGLang actually applies (LPM falls back to FCFS above 128 waiting requests). |
| `probe.py`, `calibrate.py`, `replay_requests.py` | Checks SGLang features, runs the cost-model sweep, and measures logprob overhead. |
| `replay_check.py`, `render_check.py`, `spec_cost.py` | Offline checks: action-log replay (R1.3), byte-exact prompt rendering and prompt anatomy (R2.5), speculation CPU cost (R4.6). |
| `analyze.py` | Per-arm summary, gain_1 and the same-work check → `summary.json`. |
| `rumour_check.py` | Did a seeded rumour spread (2026-11-06): reply kinds (parsed tool call, unparsed `<tool_call>`, text only), action mix per step, feed exposure of the seed post and its reposts/quotes, engagement, keyword mentions, and the ctrl-vs-branch footprint per step. `run_sim.py --seed-text/--warmup-text` set the posts (defaults unchanged). |
| `cache_invariance.py` | Is the deterministic server invariant to the prefix cache and to batch composition at 10k tokens: a long prompt cold, after warming prefixes of several lengths with 0/1/4 generated tokens, inside batches, cold again. Found the decoded-KV reuse defect (docs/oasis_rumour_and_determinism.md). |
| `prompt_sensitivity.py`, `prompt_sensitivity_job.sh` | Do agents act the same when their prompt changes slightly, so cross-branch reuse could tolerate near-identical prompts? `pairs` (no GPU): recorded same-agent same-step pairs across branches, by where the prompts first differ (divergence_cause.py's classes). `run` (GPU): single edits of recorded prompts (an extra or missing comment, a count, a swapped or reordered post, the same in the oldest history feed it applies to, never removing what the agent acted on; controls: identity, another seed, another agent's feed, a rumour post), sent cold with the recorded seed. `report`: same action, same action+target, TV between action-name distributions, prefix share exact reuse keeps. Tests in tests/test_prompt_sensitivity.py. |
| `crossover.py` | Per block and per arm (concurrent, staggered, warm-started sequential; each repeat separately): cumulative wall to finish each branch step over the `iso*` arm's, with each arm's per-branch cache hit (where concurrency stops winning). From the steps and per-call records; drops records of runs a container restart left behind. |
| `sglang_hooks/sitecustomize.py` + `MW_SGL_NO_OUTPUT_INSERT=1` | Keeps generated tokens out of the radix cache (sets 0.5.10's unwired `disable_finished_insert`); with it, same_work is 1.0 with the cache on. With the hook loaded, `--radix-eviction-policy` also accepts `fifo`, `mru`, `filo`, `priority` (0.5.10's cache implements them; its CLI lists only lru/lfu/slru). |
| `../../scripts/modal_oasis.py` | The same harness on a Modal A100 (personas, plan, analyze, rumour_check; `--determinism-tests`, `--no-radix-cache`, `--no-output-cache`; `--blocks "lru;mru:radix-eviction-policy=mru;lpm:schedule-policy=lpm"` runs one server per block with those flags, and `--smoke` checks every flag and value against the server's CLI with the hook loaded). |
| `job.sh`, `setup_client_env.sh` | Cannon wrappers: run one plan, and build the client env. |
| `pack_stage.sh`, `stage_check.sh` | Pack the envs and model weights once (netscratch); unpack them to node-local disk in `job.sh` (NFS fallback, recorded in `stage.jsonl`); time staged vs NFS imports and server start-up. |

## Requirement map

| Req | Where | Notes |
|---|---|---|
| X0.1 fixed apply order, keyed RNG | `instrument.ApplyGate`, `KeyedRandom` | Every agent renders its observation, then actions apply in ascending agent id. Refresh and RANDOM recsys draws are keyed on (world seed, branch, stream, agent/user, step, n). The applied order is logged per step. Stub check: one branch alone and three concurrent copies give identical tables; stock copies do not. Refresh still writes trace rows in arrival order, which changes trace ids only, not prompts. |
| X0.2 no timeouts/retries | `run_sim.py` | Own `AsyncOpenAI` client: timeout 3600 s, `max_retries=0`. Failed and retried calls, client exceptions, a failed flush or a non-zero exit reject the arm in `analyze.py`. Text-only replies (no tool call) and `finish_reason=length` are model outcomes: counted, with a warning above 5%. |
| X0.3 per-token normalisation | `analyze.py` | `s_per_1k_tokens` and `s_per_1k_uncached_prompt`. |
| X0.4 context length | `make_plans.py --context-length` | Default 32768. Prompt length per call is recorded, so the pilot gives the growth per step. |
| X1.1 real forks, replicate | plans, `run_sim --mode branch` | Warm-up of 3 steps, then 8 steps after t\*. Two workloads (see Workloads). |
| X1.2 baselines (a), (b) | `iso*` arms (flush each), `seq_noflush` | Every flush is retried until it returns 200, and every attempt is recorded. |
| X1.3 K ∈ {2, 4, 8} | `cross_job1` | Per workload. Deterministic outputs are not invariant to the cached-prefix length (SGLang 0.5.10, triton): when eviction leaves two arms with different cache hits for the same prompt, logprobs differ in the 2nd–4th decimal and sampling can diverge (smoke 56941866: same-work 0.938, 190/190 equal-cache calls identical). Fix put off (Michelle, 2026-11-01): the supervisor counts KV-limit hits and same-work loss per arm; reassess if frequent. KV overflow at K = 8 and later steps: `sglang_hooks` records eviction, refused admissions and retractions (`kv_<pid>.jsonl`), `analyze.py` gives `kv` and `sharing.missed_reuse_tokens` per arm, the probe checks the hooks loaded, `kv_check.py` forces an overflow to test them. |
| X1.4 capacity axis | `size_axis` plan: 30, 111, big | Big world once `--big-agents` is set. |
| X1.5 fcfs/lpm, gain-2 bound | `cross_job2` `lpm` block, policy hook; `analyze.py` `gain2_bound` | Priority arms deferred (decision 5). The proxy's unused rule: priority = 1000 − the branch's calls in flight, fixed at admission; it needs `--enable-priority-scheduling` (higher first; preemption threshold 10) and is not barrier-aware. |
| X1.6 deterministic cost, realism | `timing_pilot` `normal` block, `cross_job1` `normal` block | Only `--enable-deterministic-inference` toggles (decision 4). |
| X1.7 ABBA, repeats | `cross_job1` (iso/k4), `cross_job2` (fcfs/lpm) | |
| X1.8 staggered | `fcfs3` block, `layout: staggered` | Last in the job, so the deadline guard drops it first. |
| X2 join keys, server records | proxy `rid`; `--export-metrics-to-file` | The export gives received/finished times, queue, prefill-finish, inference time, cached tokens and retractions per request. Stock 0.5.10 loses the scheduler's queue, forward-entry and prefill times on the way to the export (they cross the detokenizer, whose copy re-pickles as empty; timing pilot 56900853 had queue_time 0.0 throughout), so `sglang_hooks/sitecustomize.py` restores them [corrected 2026-11-01, verified on Cannon]; `analyze.py` ignores records without them (`has_sched_times`). `--enable-request-time-stats-logging` is unused in 0.5.10's code. Batch logs: `--decode-log-interval 1`, `SGLANG_LOG_MS=1`, `SGLANG_LOG_FORWARD_ITERS=1`. Time to first token is not reported for non-streaming calls. |
| X3, R3 timelines, CPU, lag | `instrument` `agent_steps` and `steps`; `orchestrate.CpuSampler` | Monotonic clock with wall anchors. Render, platform round trips, HTTP send/receive, tools, astep return, gate wait. Per-process CPU every second by role. 10 ms loop-lag ticker. Pinning: 3 cores SGLang, 1 proxy, rest clients. Step-index skew is in `analyze.py`. |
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
   keep polling, because the speculation window depends on it. Accepted by Michelle (2026-11-01). Stub check
   (2026-11-01): one fixed-order, keyed-RNG branch (30 agents, 4 steps from the same snapshot) with `--channel
   poll` and `--channel event` gives identical DB tables (user, post, follow, like, rec, comment) and identical
   prompts for all 120 agent-steps, so the wake-up changes timing only.
2. **Sampling seeds:** decided (2026-11-01) as the two workloads above, all arm families on both.
3. **Interventions** are local: a seed post by agent k at t\*, as in the spike (Michelle, 2026-11-01: local
   interventions only, no platform-wide ones; every claim from these runs is scoped to local interventions).
   **Stable ids (Michelle, 2026-11-01: "keep post ids stable across branches"; on in every cross-branch plan).**
   Stock OASIS ids are global AUTOINCREMENT counters and agents see them, in feeds (post, comment) and in tool
   results kept in memory (like_id, follow_id, ...). So the seed post shifted every later post id, and one action
   that differed between branches shifted every later id of that kind for all agents; and `random.sample` over
   a list one post longer reshuffled every user's recsys draw. Branches then differed for reasons other than the
   intervention. `--stable-ids` (run_sim.py `StableIds`) gives each row inserted after the fork an explicit id
   from a block owned by its inserter (block 0: the fork step; block 1+i: agent i; 1000 ids each), so an
   agent's ids depend only on its own actions. `--stable-sample` (keyed RNG only) samples bottom-k by keyed
   hash, a uniform k-subset that one added post changes only if it ranks among the k. Stub, w30, ctrl vs b1,
   identical prompts at t\*+1..t\*+4 (mean shared-prefix fraction): stock 11, 0, 0, 0 of 30 (0.88, 0.63,
   0.48, 0.38); stable 25, 15, 0, 0 (0.96, 0.88, 0.74, 0.59). What still differs is genuine propagation
   (the seed post or posts written only in one branch enter feeds; same-id posts carry different text). Costs:
   ids are no longer chronological (OASIS orders by num_likes, never by id, under the RANDOM recsys) and are
   up to six digits; the recsys realisation differs from stock OASIS's (same distribution). Speculation plans
   (stock mode) keep stock ids.
4. **Request seed: decided (Michelle, 2026-11-01).** SGLang 0.5.10 builds the per-request sampling seed only with
   `--enable-deterministic-inference` (`sampling_batch_info.py`). So every cross-branch server is deterministic
   (`make_plans.base()`; pytorch sampler, batch-invariant triton kernels, radix cache kept, piecewise CUDA graphs
   off), and `same_work` must show no divergence: `analyze.py` warns on any. One normal-mode realism block in
   `cross_job1` (iso and K = 4, both workloads) shows whether the gain survives on a normal server, and
   `timing_pilot`'s `k2_normal` against `k2` prices the deterministic slowdown (`det_slowdown` in summary.json).
   The separate `det` block is dropped. The speculation run stays normal mode.
5. **Barrier priority: deferred (Michelle, 2026-11-01).** The admission-time rule (1000 − calls in flight) gives a
   new branch's first requests the highest priority, so they can preempt another branch's stragglers; the `prio`
   arms are removed from every plan (the proxy code stays, unused). `analyze.py` gives instead an offline upper
   bound on gain 2 per world size and K (`gain2_upper_bound_by_world_K`): arm wall / time the server had a
   request outstanding, since no ordering can shorten time the server is already busy. A real rule
   (static oldest-step-first, or dynamic calls-left) gets built only if the bound is worth it. (2026-11-01:
   replaced the first version, max_b T_b / max_b (T_b − E_b) with the last request's queue time as E_b, which
   gave 1.08–1.44 on timing pilot 56915450 and exceeded 1 even at K = 1, where no reordering can help. The
   new bound there: 1.03–1.08 for concurrent arms, 1.06–1.29 for isolated ones, which is client time.)
   The sharing bound was also fixed the same day (per-agent and character-based, it was exceeded by the
   realised hits); it is now in tokens over all earlier prompts, and realised hits reach 99% of it at fcfs.

## Before the first real job

1. `setup_client_env.sh` (CPU job, `test`): builds `~/envs/oasis-client`, clones OASIS ca8caa5, caches
   Qwen3-4B-Instruct-2507 and BAAI/bge-m3.
2. `gen_job.sh` (`gpu_test` MIG slice, fairshare-exempt): the persona set and `profiles_30.csv`,
   `profiles_111.csv` (`SIZES=30,111,<big>` adds the big world later from the same set).
3. `w30/timing_pilot` on `gpu` (command in `job.sh`, `PROFILES_DIR` = step 2's output; 2 h limit): read
   `*/probe.json`, the capacity in `*/server_config.json`, the prompt lengths, and seconds per branch-step for each
   workload and K = 8, then size the rest of stage 1. The MIG-era per-step numbers do not carry over.

The orchestrator survives a failed block: the error and every item that block did not reach go to
`phases.jsonl` as `skipped: block_failed`, and the next block starts once the previous server's port is
free. Concurrent clients start step t\* together (a start gate in `run_sim.py`), so client start-up skew
stays out of the concurrent wall. `job.sh` removes a plain record file only after its `.gz` tests whole.

Test everything on the VM with the stub (no GPU):

```bash
python3 make_plans.py && PROFILES_DIR=/x python3 orchestrate.py --plan plans/w30/cross_job2.json --out /tmp/x --dry-run
```
