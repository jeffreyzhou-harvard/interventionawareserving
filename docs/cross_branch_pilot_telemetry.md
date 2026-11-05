# What the real-model OASIS pilot must record to evaluate cross-branch scheduling (2026-10-31, revised 2026-11-01)

**Status: final (signed off by Michelle, 2026-11-01).** Revised after one adversarial review of the
requirements (2026-10-31) and one of the harness that implements them (2026-11-01). Code-checked against OASIS
`ca8caa5`, CAMEL 0.2.90 and SGLang 0.5.10.post1 (source on Cannon). Requirements changed on 2026-11-01 are marked
**[changed 2026-11-01]**, with the decision they come from. Implementation: [bench/oasis_steptime](../bench/oasis_steptime/README.md).
Companion: [speculation_pilot_telemetry.md](speculation_pilot_telemetry.md); requirements shared with it are cited by
its ids (R1–R6), not repeated.

## The optimisation being evaluated

K intervention branches of one OASIS world are forked from a snapshot at t* (fork layer:
[oasis_fork_spike.md](oasis_fork_spike.md)) and run as K processes against one SGLang server. Branches do not depend
on each other. Each keeps its own step barrier, so while one branch waits on its slowest call the server can serve
another branch's next step. Three gains to separate:

1. **Free interleaving.** K concurrent branches under the server's default scheduling versus the same branches run
   one after another. Measured directly (gain_1).
2. **Barrier-aware priority.** Favour the requests a branch's barrier is waiting on. **[changed 2026-11-01, decision
   5]** Not run in the pilot; bounded offline from the runs that are made (X1.5).
3. **Prefix-aware co-scheduling (the KVFlow idea).** Branches share long prefixes for the same agent and step; run
   those calls close together so the prefix is computed once and stays resident. Estimated from the gap between the
   sharing bound and realised reuse (X4).

The pilot must let us measure gain 1 directly, bound gains 2 and 3, and know which resource binds at each K and
world size.

Interventions are **local** only: agent k posts a seed message at t*. No platform-wide interventions; every claim from
these runs is scoped to local interventions. **[changed 2026-11-01]**

### Regime **[changed 2026-11-01: full A100]**

The pilot runs on one full A100 80 GB (`gpu` partition, charged; Michelle submits), not a MIG slice. Qwen3-4B KV is
about 144 KiB/token, so the pool at `--mem-fraction-static 0.88` is about 420k tokens. Whether a branch-step fits
depends on world size, K and history length: at 111 agents one branch-step is about 400k prompt tokens (about one
pool), so K ≥ 2 overflows; at 30 agents it is about 100–150k, so K ≤ 3 fits, K = 4 is at the edge and K = 8
overflows. The timing pilot
measures prompt lengths per step. Every result is reported against the working-set ratio (K × agents × prompt tokens
/ KV tokens), so it carries to other GPUs.

## Requirements

### X0. Make the arms compare the same work

- **X0.1 Fixed apply order and keyed RNG for every cross-branch arm.** In stock OASIS, actions apply as they complete
  (env.py:193), and refresh and the RANDOM recsys draw from the global `random` (platform.py:277, recsys.py:163).
  Completion order differs between isolated and concurrent arms, so feeds, prompts and output lengths would differ,
  and gain 1 would compare different workloads. Collect each step's responses, apply them in agent order, and key
  every random draw on (world seed, branch key, stream, agent, step). Log the order actually applied. The speculation
  study needs the stock apply order, so it gets its own run (R5.1); arms are not shared.
  **[changed 2026-11-01, decision 1]** Fixed-order arms wake agents on the platform's reply (`--channel event`)
  instead of OASIS's 100 ms polling, which fixed order would otherwise turn into about 0.1 s per agent per step.
  Checked on the stub: one branch with polling and with event wake-up gives identical DB tables and prompts for all
  120 agent-steps, so the wake-up changes timing only. Above 128 agents, OASIS's 128-slot semaphore deadlocks with
  the render barrier; the harness gives one slot per agent.
- **X0.2 No client timeouts or retries.** CAMEL defaults to a 180 s timeout and 3 retries
  (openai_compatible_model.py:104,111): queued requests would be re-sent and, if every attempt fails, swallowed
  (agent.py:153-155), so a step finishes early with less work. Timeout 3600 s, `max_retries=0`.
  **[changed 2026-11-01, harness review]** An arm is rejected for a failed or retried call, a client exception, a
  failed cache flush or a non-zero exit. Text-only replies (no tool call) and replies cut at `max_tokens`
  (`finish_reason=length`) are model outcomes, not faults: counted per arm, with a warning above 5%.
- **X0.3 Normalise anyway.** Report every comparison per token processed (prompt, cached, output) as well as wall
  time.
- **X0.4 Context length.** History grows every step with no truncation (CAMEL's 999,999,999-token default). Server
  context length 32,768; prompt length is recorded per call, and the timing pilot gives the growth per step.
- **X0.5 Deterministic inference for the main comparisons. [new 2026-11-01, decision 4]** SGLang 0.5.10 uses a
  request's `seed` only with `--enable-deterministic-inference` (`sampling_batch_info.py` builds the seed tensor only
  then); otherwise it is dropped and a branch samples different tokens alone and alongside others. So every
  cross-branch arm runs deterministic (triton attention, which keeps the radix cache; pytorch sampler;
  batch-invariant kernels). Then seeds take effect, isolated and concurrent runs of a branch do identical work, and
  the shared key covers the model's sampling too. **Same-work check:** per arm, the share of (agent, step, call)
  prompts identical to the isolated run of the same branch, by step, and the first divergent step; a deterministic
  arm must show none, and any divergence is treated as a bug. The cost of deterministic mode and whether the gain
  survives on a normal server are measured (X1.6).

### X1. Arms

- **X1.1 Real forks and two workloads. [changed 2026-11-01]** Warm up one world to t* (3 steps), snapshot, restore K
  branches, run 8 steps after t*. Two workloads, each run and reported on its own, never pooled, and every arm family
  runs on both:
  - **intervention**: `ctrl` (no intervention) and `b1`–`b7` (agent k posts at t*), all on one shared RNG key
    (common random numbers), so branches differ by the intervention only;
  - **replicate**: `r0`–`r7`, all with intervention 1, each on its own key, so branches differ by sampling noise
    only.
  K sets are the first K branches of a workload. The seed post shifts every later post id shown in feeds, so
  intervention branches stop sharing prompts with the control fast (stub: 17 of 30 agents identical at t*+1, none at
  t*+2); the sharing measurements (X4) show how much is left.
- **X1.2 Baselines.** (a) Each branch alone, with the cache flushed first: no reuse at all. (b) Branches one after
  another **without** flushing: the practical baseline, which can reuse prefixes from earlier siblings. The gap
  between (a) and (b) is cross-branch reuse without concurrency. Every `/flush_cache` is retried until it returns
  200, and every attempt is recorded.
- **X1.3 Concurrent arms** at K in {2, 4, 8}, flushed before each arm. Concurrent clients build their worlds first
  and start step t* together (a start gate), so client start-up skew stays out of the concurrent wall.
- **X1.4 Capacity axis: world size. [changed 2026-11-01]** The axis is world size (30, 111, and a bigger world), not
  a cut KV pool. All worlds are nested cuts of one persona set made with OASIS's own generator recipe (gen.py,
  rag.py, ba.py), with gen.py's swapped MBTI/gender arguments fixed, real names assigned outside the model from
  public-domain SSA/Census lists (the model reused a few names), and repeated names and placeholder usernames
  rejected. Current set: 1371 personas (job 56898427). The big world's size is proposed with its fairshare cost
  after the 30- and 111-agent timing pilots, and is at most 1371. Big worlds may bind on the client before the GPU:
  per arm, the busy cores of each client process and its event-loop lag (`client_bound` when a client nears one
  busy core).
- **X1.5 Scheduler arms. [changed 2026-11-01, decision 5]** `--schedule-policy fcfs` versus `lpm`, ABBA. SGLang falls
  back from `lpm` to FCFS above 128 waiting requests; the policy actually applied is logged per scheduling decision
  by a hook in the server. **Priority arms are deferred**: the proxy's rule (priority = 1000 − the branch's calls in
  flight, fixed at admission) gives a new burst the highest priority, so it can preempt another branch's
  stragglers, the requests that branch's barrier waits on. Instead, an **offline upper bound on gain 2** from the
  runs that are made: per branch-step, the request that finished last could at best skip its server queue time and
  the prefill it redid after retractions (per-request export: queue time, retractions, prefill span); priority
  cannot speed the shared decode. With E_b that saving summed over branch b's steps and T_b its step span, bound =
  max_b T_b / max_b (T_b − E_b), reported per world size and K. It also counts queueing a branch has alone, so the
  isolated arms give that floor. It should be near 1 where memory fits and largest where it overflows. A real rule
  is built only if the bound is worth it (candidates for later: static oldest-step-first at admission; dynamic
  calls-left).
- **X1.6 Deterministic cost and realism. [changed 2026-11-01, decision 4]** Replaces the separate fidelity pair.
  (a) `timing_pilot` runs K = 2 on a deterministic and a normal server (both workloads, same flags apart from the
  toggle): the deterministic slowdown, known before the long jobs. (b) `cross_job1` ends with a realism block: iso
  and K = 4 on a normal server, both workloads, so gain_1 on a normal server is measured and compared with the
  deterministic gain. Normal-mode arms are compared only with normal-mode baselines.
- **X1.7 Order and repeats.** ABBA order for the main pairs (iso / K = 4 in cross_job1, fcfs / lpm in cross_job2),
  and the K = 1 baseline and the main concurrent arm run twice.
- **X1.8 Optional: staggered start.** One arm with branches started a step apart; last in its job, so the deadline
  guard drops it first.

### X2. Per-call records and join keys

- Everything in R2 and R3, plus arm, repeat, branch, step, agent and call index on every call.
- **A request id** set by the proxy that encodes those fields and is passed to SGLang (`rid`), so client, proxy and
  server records join.
- **Server per request** (verified in 0.5.10): `--export-metrics-to-file` gives received and finished times, queue
  time, prefill-finished time, inference time, cached tokens and retractions per request. Stock 0.5.10 loses the scheduler's queue, forward-entry and prefill times on the way to the export (they cross the detokenizer, whose copy re-pickles as empty; timing pilot 56900853 had queue_time 0.0 throughout), so `sglang_hooks/sitecustomize.py` restores them [corrected 2026-11-01, verified on Cannon]. Time to first token is not
  reported for non-streaming calls. (`--enable-request-time-stats-logging` is unused in 0.5.10's code.)
- **Per-iteration batch log**: `--decode-log-interval 1` with millisecond timestamps, giving new and cached tokens,
  running and queued requests and token usage per scheduler iteration.
- **Retractions** ("KV cache pool is full, retract") from the log and per request from the export.
- **KV-pool overflow [added 2026-11-01, Michelle: track everything that happens when the KV cache overflows, to
  guide systems optimisations]**. SGLang 0.5.10 handles a full pool in three stages, each recorded by
  `sglang_hooks` in `kv_<pid>.jsonl`, summarised per arm as `kv` and checked by `kv_check.py`:
  (1) unreferenced cached prefixes are evicted LRU (`RadixCache.evict`): tokens asked and freed per second, by
  depth in the prefix tree (shared prompt vs an agent's own tail) and by idle age, with sample nodes;
  (2) new prefills are refused for lack of room (`PrefillAdder.add_one_req` → NO_TOKEN): refusals per second,
  the requests refused, the least room seen; (3) running decodes are retracted (`ScheduleBatch.retract_decode`,
  fewest output tokens first, then longest prompt; their KV is freed, not cached, and they prefill prompt plus
  output again later): per event the rids, prompt and output lengths, new_token_ratio after, pool before and after.
  Pool size, free, evictable and protected tokens go with each record. Lost reuse per call (the sharing bound's
  unlimited-cache prefix minus realised cached tokens) shows what eviction cost in prefill, per step.
- **Output length per call**, to test whether stragglers are predictable.
- **Proxy latency**: proxy in and out timestamps per call.

### X3. Client side and the barrier timeline

- Per branch and step: start, `update_rec_table` start and end, first call sent, last call returned, apply phase,
  clock tick.
- Per call, the non-GPU gaps: observation rendering and its platform round trips, request sent, response received,
  tool executed, `astep` return, gate wait.
- **CPU [changed 2026-11-01]**: 16 cores on the `gpu` job, pinned 3 to SGLang (tokenizer, scheduler,
  detokenizer), 1 to the proxy, 12 to up to 8 clients; per-process CPU every second by role, and the pinning
  recorded.
- Event-loop lag per client (R3). Reported, not used for `client_bound`: the step boundary's render and apply block
  lags short steps by design.
- **Step-index skew** between branches over time: gain 3 needs branches in lockstep, and FCFS lets them drift.

### X4. Cross-branch prefix sharing

- Full prompts (R2.1) to compute, per call, the longest prefix shared with any earlier prompt of the same agent,
  split into same-branch and cross-branch sources: the upper bound on reuse (in characters of the serialised request;
  token-level with the tokenizer offline).
- **Shared-prefix fraction per step after the fork**, per workload.
- Realised reuse: cached tokens per call (`--enable-cache-report`). The gap between bound and realised is the room
  for gain 3.
- Radix cache settings and `max_total_num_tokens` (R4.2).

### X5. Server cost model

- Primary source: the per-iteration batch logs (X2).
- A small calibration sweep in the same job fills gaps: prefill throughput versus prompt length and cached-prefix
  length, decode time per token versus batch size and context, skipping points that do not fit the pool. Record
  `--cuda-graph-max-bs` (256, SGLang's A100-80GB default); decode batches above it run without CUDA graphs.
- The binding resource is inferred from scheduler logs; GPU utilisation from `nvidia-smi` is not sampled.

### X6. Overheads held constant

Top-5 logprobs on in every arm (standing rule), same backend and flags within each comparison, telemetry identical
across arms; the logprob overhead is measured once by replaying a fixed set of requests (R5.5).

### X7. Metadata

R6, plus per arm: K, world size, workload, branch list and interventions, scheduler flags and the policy actually in
effect, deterministic mode, apply-order and wake-up mode, cache flush attempts and results, start and end time, node
and GPU, persona-set job id.

## Stages, budget and job split **[changed 2026-11-01]**

Each plan is one job on `gpu` (one A100 80 GB, 16 cores, 64 GB; about 855 TRES-seconds per second of wall time).
Every compared pair sits inside one job. Seconds per branch-step on the A100 are unknown until the timing pilot; the
MIG-era numbers do not carry over.

| Stage | Plan | Branch-steps | Contents |
|---|---|---|---|
| 1 | `w30/timing_pilot` | 33 | probe, iso, K = 2 deterministic and normal, K = 8, lpm, normal-mode flashinfer, calibration |
| 1 | `w30/cross_job1` | 675 | X1.2, X1.3, X1.7 ABBA, calibration, realism block (X1.6b) |
| 1 | `w30/cross_job2` | 323 | fcfs / lpm ABBA, logprob replay, staggered start |
| 1 | `w30/speculation` | 10 | the speculation run (companion doc) |
| 2 | `w111/*`, `size_axis` | as stage 1; 262 | the same suite on 111 agents; iso and K = 4 on every world size |

1. First `w30/timing_pilot`, to measure seconds per branch-step per workload, the deterministic slowdown, prompt
   growth and the server's capacity; then size the rest of stage 1 and set time limits.
2. Stage 1 on 30 agents. It can tell: the arms run on the real model, gain_1 where memory likely fits, same-work
   holds, the deterministic cost. It cannot tell: behaviour when the KV pool overflows, or how gains scale with world
   size; stage 2 does.
3. The big world's size, with its fairshare cost, after the 30- and 111-agent timing pilots.
