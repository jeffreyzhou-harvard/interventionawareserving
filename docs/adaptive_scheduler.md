# Branch scheduling for forked multi-agent simulations

Status, 2026-11-26. Design and simulated evaluation are done. The GPU validation pilot (job 63714890, section 7)
ran: running all branches together with agent-order dispatch cut LLM time to 0.69× of one-at-a-time. Code is in
`bench/oasis_steptime/`, tests are in `tests/test_adaptive_sched.py`, and the figures are made by
`figures_sched.py`.

## 1. Problem

One OASIS world (250 agents, Qwen3-4B-Instruct-2507) is forked after a warm-up into B counterfactual branches. Each
branch has a different agent seeding the same rumour. Every branch then runs S = 10 LLM steps (steps 7–16).

Activation is seeded, so the same agents act at the same step in every branch: 22–39 calls per branch-step.
An agent's prompt is laid out as [system | profile | memory | feed]. The part built before the fork is identical
across branches, and the rest diverges as the branches drift apart. Prompts also grow with memory, from about
4.7k tokens per call at step 7 to about 10.8k at step 16.

The serving question: **one SGLang server on one GPU gets 63 branches. In what order and grouping should their
calls run to minimise makespan?** The outputs must stay the same under every schedule. Inference is deterministic
and the RNG is keyed per branch, so a schedule should change only timing, never content. The stub run confirmed
this (500 of 500 prompts byte-identical across schedules), and so did the pilot for one-at-a-time and agent-order
dispatch (2,640 of 2,640 prompts each identical to the A100 run). **One exception was found:** some prefixes loaded
back from the HiCache host tier while other requests were finishing were not bit-exact, so a schedule can change
outputs (section 7, finding 3). The likely cause is a stream race in the load-back, not host tiering itself.

**Baseline.** Job 63508559 ran the branches one at a time per GPU, flushing the cache before each branch, on
4×A100-SXM4-80GB with 63 branches per GPU. It took 5.42 h per GPU (5 h 48 min for the job). Prefix-cache hit was
30%, although 68% of prompt tokens had already been computed by another branch. That gap is the opportunity.

## 2. Mechanisms built

| Piece | What it does |
|---|---|
| **Step gate** (`run_sim.py --step-gate DIR`) | Each branch is one long-lived client process. Before step s it writes `<sim>.at.<s>` and parks until `<sim>.go.<s>` exists. A waiting branch keeps its state in memory: no checkpoint or restart. |
| **Executor** (`orchestrate.py`, `do: "adaptive"`) | Starts every client, then releases groups step by step in lockstep: step s+1 starts when all of the group's branches finish step s. `groups` is `"all"`, `{"fixed": K}` or `"capacity"` (split tree, §4); `order` is dfs or bfs. A retraction guard handles KV running out mid-decode: it scales the remaining profile by 1.25 and only ever shrinks groups. Each segment is logged as an `adaptive_segment` record in `phases.jsonl`. |
| **Agent-major dispatch** (`proxy.py --dispatch agent`, or per item via `POST /mw/config`) | Holds incoming calls until 0.3 s pass with no new arrival (at most 3 s), then forwards them sorted by (step, agent, call, arrival), 0.5 ms apart. The same agent's call from every branch then reaches the server back to back. Each record gets `dispatch_batch`, `dispatch_rank` and `hold_s`. |

Agent-major dispatch matters because of how SGLang orders requests. Its longest-prefix-match policy groups
requests that share a prefix, but it falls back to FCFS when more than 128 requests wait. All 63 branches at about
30 calls each make roughly 1,900 waiting requests. Above that threshold, arrival order decides the cache behaviour,
and the proxy sets the arrival order.

## 3. Evaluation method: a calibrated trace-driven simulator

The prompts don't depend on the schedule, so one recorded run gives the exact token stream of every schedule. Only
the cache state each request finds changes.

**Trace.** `kv_sim.py extract` builds chained 32-token block hashes of every request of job 63508559: 159M prompt
tokens per GPU, stored in `chains.pkl` (163 MB).

**Cache model.** It follows radix semantics: a block matches only under its exact prefix, and the partial tail
block is always recomputed. It has a GPU LRU tier and an optional write-through host LRU tier. The queue policy is
LPM (ranking by GPU-resident prefix, admitting until the chunked-prefill budget of 4,096 new tokens is used), with
FCFS above 128 waiting. Arrival is either branch-major (each client sends its step's calls at once) or agent-major.

**Cache calibration** (Fig. 1). The capacity is fitted on GPU 0 to the measured per-step hit rate of the
sequential run. One effective LRU tier of C_eff = 682,242 tokens matches, which is 1.58× the 431,283-token GPU
pool. On the three held-out GPUs the per-step error is 0.73–0.76 pp. The nominal configurations are worse: GPU pool
plus a 1.5× host tier is off by 3.5 pp, and the GPU pool alone by 6.9 pp. The host tier helps, but less than a
full second tier would. The sweep reports all three cache models.

![calibration](figures/adaptive_scheduler/sched1_calibration.png)

**Time model** (Fig. 2). Each branch-step of the sequential run is fitted with non-negative least squares:
t = 0.141 ms × computed tokens + 0.076 ms × cached tokens + 2.30 ms × longest completion. R² is 0.983 over 2,510
branch-steps, and leave-one-shard-out total error is at most 1.2%. Predicted sequential makespan is 5.39–5.48 h per
GPU against 5.42 h measured. An unconstrained fit gives a negative intercept, which would credit schedules with
fewer group-steps with savings they don't make, so the intercept is constrained at 0. A group-step costs the same
formula over the group's summed tokens. That gives concurrency no batching gain. The GPU is already near-saturated
at one branch, with SM active 89%.

![time model](figures/adaptive_scheduler/sched2_time_model.png)

## 4. Policies compared

- **Sequential**: K=1, run with a flush per branch (as measured) and without one.
- **Fixed K**: groups of K branches run the whole horizon, one group after another. K = 63 means all branches
  together.
- **Capacity split tree**, the original proposal. It sizes groups from a per-step profile: one branch's prompt
  tokens W_s and the part T_s shared with other branches (the trunk). A group of K is assumed to need
  M_s(K) = T_s + K·(W_s − T_s) tokens resident. The largest group that fits is
  K*_s = ⌊(C − T_s)/(W_s − T_s)⌋. Groups only split, never merge: the size is the running minimum of K*. When the
  planned size drops, a group is cut into ⌈size/k⌉ near-equal children at the step boundary. Children run depth
  first (dfs: a subtree finishes before its sibling) or level by level (bfs). On the w250 profile with C = C_eff
  the sizes are 63, 45, 18, 8, 5, 5, 3, 2, 2, 1.

## 5. Results

Makespan per GPU for 63 branches × 10 steps, predicted. Ranges are over the 4 GPUs; computed = share of prompt
tokens computed.

| Cache model | Arrival | Sequential (flush) | K=16 | K=63 | Split tree, DFS | Split tree, BFS |
|---|---|---|---|---|---|---|
| calibrated (682k) | agent | 5.39–5.48 h (70%) | 4.48–4.55 h (39%) | **4.35–4.42 h (35%)** | 4.70–4.78 h (47%) | 4.63–4.71 h (45%) |
| calibrated (682k) | branch | 5.39–5.48 h | 4.51–4.58 h | 4.42–4.49 h (37%) | 4.71–4.78 h | 4.63–4.71 h |
| pool + host | agent | 5.51–5.59 h | 4.48–4.55 h | 4.35–4.42 h | 4.75–4.82 h | 4.70–4.77 h |
| GPU pool only | agent | 5.61–5.70 h | 4.48–4.55 h | 4.35–4.42 h | 4.78–4.85 h | 4.73–4.80 h |

**R1. Makespan falls monotonically with group size** (Fig. 3). All 63 together is 17–20% faster than the
sequential run, and computes 35% of prompt tokens against 70%.

![policy](figures/adaptive_scheduler/sched3_policy.png)

**R2. The capacity split tree is a negative result.** It is slower than fixed K=16 under every cache model and
arrival order. Loosening its capacity helps monotonically, but even at 3× it stays at 4.65 h:

| Capacity | 0.5× | 1× | 2× | 3× |
|---|---|---|---|---|
| Split tree makespan (GPU 0) | 5.07 h | 4.78 h | 4.62 h | 4.65 h |

None of these reach K=63. Fig. 4 shows why. M_s(K) assumes a group's whole step must be resident at once, but
requests are served roughly agent by agent: LPM groups shared prefixes, and agent-major dispatch enforces it. The
K branches' calls for agent a reuse agent a's trunk immediately after it is computed. The live working set is about
one agent's prompt (~10k tokens), not a whole step (~684k at step 16). Splitting buys nothing, and it gives up
cross-branch reuse at the late steps, where prompts are longest and most tokens are. At step 16 the split tree
runs one branch at a time and gets 30% hit. All 63 together get 43%.

![per step](figures/adaptive_scheduler/sched4_per_step.png)

**R3. Request order, not group size, decides whether a small cache thrashes** (Fig. 5, GPU 0). Agent-major
arrival keeps all 63 together at 4.42–4.44 h for every capacity from 682k down to 63k tokens (about one MIG
slice's pool). Branch-major arrival thrashes in small caches: at 63k, K=63 takes 6.17 h, worse than sequential,
and the best fixed group is K=4 at 5.07 h. The capacity concern is real only under branch-major order, and
reordering fixes it more cheaply than shrinking groups. The split tree collapses to sequential when the cache is
small (6.27 h at 63k).

![cache size](figures/adaptive_scheduler/sched5_cachesize.png)

**Design consequence.** The scheduler controls the request order and runs all branches together:
`groups: "all"`, `dispatch: "agent"`. The capacity split tree stays in the code, with tests, as a documented
alternative and as the retraction guard's fallback.

## 6. Limitations (what the simulator leaves out)

- **In-flight KV.** Running requests pin their KV, which shrinks the cache LRU can use. With about 1,900 calls
  in flight, decode batches are large. The calibration absorbs this for one branch at a time, not for 63.
- **Retractions.** SGLang retracts decoding requests when KV runs out, and those requests recompute. The
  executor's guard reacts to them, but the simulator never produces them.
- **Batching gains** are not credited. The time model is per-token, so concurrency gets no decode-batching
  speed-up. This is conservative.
- **Client CPU.** 63 client processes at about 600 MB RSS each, plus the platform's sqlite work, may contend on 16
  cores per GPU.
- **Dispatch hold.** The 0.3–3 s reorder window adds latency per step. The simulator does not charge for it. It
  is about 10 steps × ~1 s, which is small against ~4.4 h.
- **One workload.** This is one world size and one model. Rumour-driven divergence sets T_s/W_s, and a workload
  that diverges faster shrinks the trunk.

## 7. Validation plan

1. A `gpu_test` MIG pilot (pool ≈ 63k tokens, where order matters most). It runs 8 branches × 10 steps under three
   items: sequential `rounds`; `adaptive` with `groups: "all"` and `dispatch: "fcfs"`; and the same with
   `dispatch: "agent"`. Predictions come from `sched_eval` restricted to those 8 branches at c63000 and are written
   down before the run.

   **Predictions** (`pilot8_pred_v1.json`; shard 0's first 8 branches: ctrl, b3, b7, …, b27; GPU pool 63,210
   tokens, the MIG slice's `max_total_num_tokens`). Makespans are in A100 time-model hours, and the MIG slice is
   about 3× slower, so compare the ratios:

   | Item | Hit (pool only) | Hit (pool + 1.5× host) | Makespan vs seq |
   |---|---|---|---|
   | seq (flush per branch) | 2.5% | 2.5% | 1.00 (0.805 h) |
   | all 8, fcfs dispatch | 18.5% | 18.7% | 0.92 |
   | all 8, agent dispatch | 44.9% | 45.0% | 0.79 |

   Expected MIG wall time is about 2.5 h for seq, 2.3 h for fcfs and 2.0 h for agent. The concurrent items run
   first because `seq` checkpoints per step and can resume if the job hits its limit. The pilot also checks
   whether the MIG run reproduces the A100 run's prompts (per-call block hashes against `chains.pkl`). The
   simulator's validity rests on that.
   **Measured** (job 63714890, 2026-11-26, COMPLETED in 5 h 36 min; `pilot_check.py`; archived as
   `interventionawareserving/w250_pilot8/`). LLM-step span excludes client start-up; for seq it is the sum over
   branches:

   | Item | LLM-step span | vs seq (predicted) | Hit (predicted) | Prompts identical to A100 |
   |---|---|---|---|---|
   | seq (flush per branch) | 7,859 s | 1.00 | 5.6% (2.5%) | 2,640 / 2,640 |
   | all 8, fcfs dispatch | 6,508 s | **0.83** (0.92) | 24.2% (18.5%) | 2,005 / 2,640 |
   | all 8, agent dispatch | 5,404 s | **0.69** (0.79) | 41.9% (44.9%) | 2,640 / 2,640 |

   Findings:
   1. **The ordering holds and the gains are larger than predicted.** Agent dispatch is 0.83× of fcfs. The time
      model gives no credit for batching, which the concurrent items get and seq does not, so it overstates seq's
      relative speed. Hit rates are within 3–6 points of the simulator.
   2. **The pool binds.** Both concurrent items ran only 7–9 requests at a time with 100–200 queued and peak use of
      62,266 of 63,210 tokens; the largest prompt was 44,856 tokens (71% of the pool). Per-step hit under agent
      dispatch falls from 80% at step 7 to 25% at step 16 as prompts grow. On an A100 (6.8× the pool) the
      concurrency ceiling lifts, so the ratios there may differ.
   3. **HiCache host load-back is not always bit-exact.** fcfs drifted from step 7. Of 312 step-7 call pairs, 305
      are bit-exact in every logprob; device-only differences in cached-prefix length are harmless (199 of 200).
      All 7 non-exact calls trace to KV loaded back from host memory: 3 requests did the load (4–4.3k host
      tokens each) and 4 reused that KV, with the same difference in every copy, so the stored KV itself differs.
      Four other large load-backs were exact, and so were all 118 host-hit calls in seq (47 of ≥1k tokens), where
      one branch runs at a time. Agent dispatch had only 7 small host hits, so its exactness says nothing about
      HiCache. Likely mechanism (adversarial review, docs/reviews/2026-11-27-systems-review.md section 3;
      unverified): stock `start_loading` makes the host→device copy wait only on the scheduler stream, so under
      the overlap scheduler it can run while the last-launched batch is still writing, and
      `MW_SGL_NO_OUTPUT_INSERT` frees a finished request's slots, including the one that batch writes for its
      extra overlap step; a load-back can be given that slot. Fix under test: `mw-load-wait-forward`
      (sglang_hooks/sitecustomize.py) makes the copy also wait on the forward stream.
   4. **Dispatch worked** (no rank-order violations within a batch, mean hold 0.61 s, max 1.10 s), but the 0.3 s
      quiescence window released steps 8, 14 and 16 in two batches each, the late one a single branch's calls (38, 34
      and 39). **Fixed 2026-11-27:** each agent makes
      exactly one call per step (82,827 of 82,827 calls in the A100 trace), so a branch's call count for a step is
      known in advance. The client writes it into its step-gate marker, the orchestrator posts the group's counts to
      the proxy (`POST /mw/expect`) before releasing the step, and the proxy releases the step's calls as one sorted
      batch once all are in (timeout 120 s; `dispatch_log.jsonl` records each batch). The quiet window remains only
      as a fallback when no counts were posted.
   5. **Caveats.** Items ran in one fixed order on one server (agent, fcfs, seq). Each item starts with a flush,
      which also clears the host tier, so leftover cache is not a confound (corrected per the review).
      `client_ready_s` was measured from orchestrator start (fixed after the run). One repeat; 8 branches, not 63.
   6. **The regime is a small-cache one (review).** On this slice the pool binds even for one branch. On the A100
      cache the simulator gives agent order only +2.6 hit points and ~1.5% makespan over branch-order arrival at
      K=63, so the 0.69× should not be quoted for the A100. The fair A100 baselines are all branches on stock
      SGLang (fcfs) and one at a time without a flush.
2. A full concurrent A100 run on 4 GPUs with `groups: "all"` and `dispatch: "agent"`, using the same server block
   as `plans/w250/full_s*.json`. Its measured makespan is compared against the 4.35–4.42 h prediction.

## 8. Full A100 run with every optimization (job 64557587, 2026-11-28)

Plans `plans/w250/fullsys_s0..s3.json` (make_w250_fullsys.py --evpf): 4 shards on one 4×A100 node, 251 branches, steps
7–16, all branches of a shard in lockstep with agent-order dispatch, call memo on, HiCache load-back wait fix,
schedule-aware eviction and prefetch, `cuda-graph-max-bs 256`. Baseline: the sequential run, job 63508559.
Numbers from `fullsys_vs_seq.py` (`<run>/prelim_vs_seq.json`).

| | Sequential baseline | All optimizations |
|---|---|---|
| Job wall time | 5 h 48 min | 2 h 57 min (1.97×) |
| Item time summed over shards | 81,919 s | 40,510 s (2.02×) |
| GPU cost | ~72M TRES-s | 36.7M TRES-s |
| Calls answered by memo | — | 30,330 of 82,825 (37%) |
| Prompt tokens sent to the server | 635M | 478M |
| Prompt tokens computed (not cached) | 443M | 218M (−51%) |
| Server-side cache hit | 30.2% | 54.4% |
| Output tokens generated | 8.07M | 5.21M |

**Answer identity.** 82,435 of 82,825 answers equal the baseline's (content, tool calls, finish reason, top-5
logprobs). `fullsys_divergence.py` attributes the 387 mismatches:
- **381 come from 8 lost calls, 3 in the baseline and 5 in this run.** The proxy's upstream connection to SGLang
  dropped (`ServerDisconnectedError` / `ECONNRESET` in proxy.log, most likely SGLang closing a pooled keep-alive
  connection as the proxy reused it; unverified). The exception became a 500 with no call record, OASIS logged
  "Agent N error: 500" and the agent skipped its action, so that branch diverged from that step on. Every one of the
  381 is in a branch that lost a call, at or after the loss. Branches hit: baseline b213, b118, b202; this run b3,
  b24, b1, b2, b6. Fixed 2026-11-29: `proxy.forward` retries a dropped connection up to 4 times with a suffixed
  rid and logs it to `upstream_retries.jsonl` (test `test_proxy_retries_dropped_upstream_connection`).
- **6 are same-prompt numerical differences**: step 16, agent 16, branches b156, b164, b56 (shard 1) and b41,
  b53, b97 (shard 2), all memo leaders. Tokens, text and tool arguments are identical; only logprob values differ
  (up to 0.11). None used host-tier KV; their device-cached prefix lengths differ from the baseline's (e.g. 4,770
  against 5,098 tokens). Cause unverified. Candidates: a prefix-split or chunk-boundary dependence in prefill, or
  the >64 decode batches now under CUDA graphs. Next check: replay these 6 prompts on one slice with the cached
  prefix forced to the baseline's and to this run's length. Details: `<run>/diag_same_prompt_roots.json`.

So the optimizations did not change any simulated behaviour; the lost-call bug affects both runs. For the figures,
compare on the 243 branches that lost no call in either run, or rerun with the retry fix.

**Figures** (`figures_w250_compare.py`, outputs `outputs/w250_fullsys/figures/`, captions and numbers in
`figures.json`; token numbers on the 243 branches with no lost call, times on the whole run):
- `cmp1_time`: per GPU 5.63-5.72 h → 2.75-2.88 h (1.99-2.07×); job 5.80 → 2.95 h; 72.3M → 36.7M TRES-s.
- `cmp2_steps`: speed-up per step falls from 30× at step 7 to 1.2-1.4× at steps 14-16. The early steps are almost all
  memo (prompts still identical across branches); late steps gain only from cross-branch prefix sharing.
- `cmp3_work`: computed prefill 429M → 209M tokens (−51%); 153M prompt tokens and 2.79M output tokens (36%) skipped by
  the memo; server-side hit 30.3% → 54.7%.
- `cmp4_reuse_by_step`: computed / cached / memo share of prompt tokens per step for both runs.
- `cmp5_utilisation`: KV pool 30% → 93% used, running requests median 15 → 72, but tensor-pipe (28% → 27%) and DRAM
  activity unchanged: the gain is less work, not busier GPUs. Late steps are where the remaining time is, and
  decode attention at full pool is the likely limit (unverified).

## 9. Baselines and ablation (plans ready, not run; 2026-11-30)

Section 8's 1.97× has two gaps. The baseline flushed the cache before every branch, and the optimized run turned
every mechanism on at once, so it does not say what each one is worth. Section 7 already names the fair A100
baselines: one branch at a time without a flush, and all branches on the server without our mechanisms.

`make_w250_ablation.py` writes eight plans on shard 0's 63 branches (the four shards of the baseline took
5.63-5.72 h each, so one shard stands for the run). `w250_ablation.sbatch` runs a set of four, one per GPU, on the
same node type and snapshot as both full runs.

| Set | GPU | Plan | Configuration | Simulator's prediction (section 5) |
|---|---|---|---|---|
| a | 0 | `seq_keep` | the baseline with the cache kept between branches | not in the table above; `sched_eval` has it |
| a | 1 | `all_stock` | all 63 together; no memo, arrival-order dispatch, LRU | 4.42-4.49 h |
| a | 2 | `all_agent` | `all_stock` + agent-order dispatch | 4.35-4.42 h |
| a | 3 | `all_memo` | `all_stock` + memo | none (the simulator has no memo) |
| b | 0 | `all_evpf` | `all_stock` + schedule-aware eviction and prefetch | none |
| b | 1 | `all_agent_memo` | agent-order dispatch + memo | none |
| b | 2, 3 | `all_sys` | the optimized run, twice | measured once: 2.75-2.88 h per GPU |

- `seq_keep` is `full_s0.json` plus `"flush": "first"` on its rounds item (new in `orchestrate.py`: flush before
  the first segment only). Everything else, including per-step checkpoints, is the baseline's.
- The concurrent plans are `fullsys_s0.json` with dispatch, memo and eviction/prefetch set as listed. They keep
  its `cuda-graph-max-bs 256` and the load-back wait fix, which is a correctness fix.
- The two `all_sys` runs give run-to-run spread and, with the proxy's retry fix, an answer-identity count without
  lost calls.
- Caveat: the four configurations of a set share the node, as the four shards of the full runs did, but they
  finish at different times, so the slowest runs its tail on a quieter node.

```
python bench/oasis_steptime/make_w250_ablation.py [--stub]         # rewrites plans/w250/abl_{a,b}[_stub]_s<i>.json
# VM stub check, then on Cannon:
sbatch -A rcai_lab --export=ALL,SET=a bench/oasis_steptime/w250_ablation.sbatch
sbatch -A rcai_lab --export=ALL,SET=b bench/oasis_steptime/w250_ablation.sbatch
# per configuration, against the baseline's shard 0 (identical answers, memo counts, LLM-step span); in a job,
# since it loads full records:
python bench/oasis_steptime/fixtest_check.py --run <run>/s<i> --ref <w250_full_seq>/s0 --ref-item iso_int \
    --out <run>/s<i>/vs_seq.json
pytest tests/test_w250_ablation.py
```

Checked without a GPU: the tests, and `orchestrate.py --dry-run` on every plan. The stub run needs the client
environment and `profiles_250.csv`, which are on the VM and Cannon only, so it has not been done.

## Reproduce

```
python kv_sim.py extract --run <w250_full_seq run dir> --out chains.pkl                   # Cannon
python time_model.py --calls analysis_full/calls.csv --steps analysis_full/steps.csv --out plans/w250/time_model_63508559.json
python sched_eval.py calibrate --chains chains.pkl --out plans/w250/kv_calib_63508559.json
python sched_eval.py sweep --chains chains.pkl --profile plans/w250/profile_63508559.json \
    --time-model plans/w250/time_model_63508559.json --calib plans/w250/kv_calib_63508559.json --out sched_sweep_v1.json
python figures_sched.py --tables outputs/w250_full_seq/analysis_full --out outputs/w250_full_seq/figures_sched
pytest tests/test_adaptive_sched.py        # needs aiohttp for the proxy test
```
