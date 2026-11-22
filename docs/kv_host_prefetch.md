# Within-branch KV: host-memory tier plus schedule-aware preloading

Status (2026-11-20): implemented and unit tested on CPU (`tests/test_mw_prefetch.py`, 18 tests,
including the Scheduler patch wiring against a stand-in). **Not yet run on a GPU.** The first
GPU run is the plan in "How to run" below.

## Idea

Within one branch, the KV cache stops fitting from about step 5 (30 agents, Qwen3-4B, A100 80 GB,
448k-token pool; midterm report §2.1). Two steps:

1. **Stream KV to CPU RAM.** SGLang's hierarchical cache does this already:
   `--enable-hierarchical-cache --hicache-write-policy write_through` copies every cached prefix to
   a pinned host pool (`--hicache-ratio` × the device pool) on a separate stream, and an eviction
   then only drops the device copy. `warmfork_hic` (docs/branch_overlap.md) measured it: the
   isolated arm went from 814 s to 628 s (−23%), because each agent's own history survives the
   overflow at steps 10–12 (hit rate 0.74–0.85 instead of 0.44–0.68).
2. **Preload in schedule order (new).** Stock HiCache copies an evicted prefix back only when its
   request is **admitted** (`PrefillAdder.add_one_req` → `HiRadixCache.init_load_back`). The copy
   then sits in the critical path of that request's prefill: each layer of the forward waits for
   that layer's host-to-device copy. In our simulation the schedule is known ahead of time.
   - Every agent acts every LLM step, in agent order.
   - The harness's keyed RNG decides who acts in the collusion workload.
   - Agent *a*'s step-*t* prompt is the prefix of its step-*t*+1 prompt (about 78% of it).

   So the copy can start before the request arrives, on its own CUDA stream, while other batches
   run.

## What was built

`bench/oasis_steptime/sglang_hooks/mw_prefetch.py`, loaded by the existing `sitecustomize.py`
hook when `MW_SGL_PREFETCH` is set (SGLang 0.5.10.post1; no fork of the engine).

| Mode | When it copies | What |
|---|---|---|
| `queue` | after each batch launch | the host-resident prefix of the first `MW_PF_LOOKAHEAD` waiting requests, in the order the scheduler will admit them. This helps when admission is held back by the 4096-token chunked-prefill budget or batch slots, not by KV room |
| `hints` | when nothing is waiting (end-of-step tail, gap before the next step) | the next step's agents, in the order the client sent (`POST /mw/prefetch`). Each agent's latest prompt is copied back and pinned, `MW_PF_WINDOW` agents at a time, once its own call for this step is done, until its next call is admitted. A branch's first step uses the warm-up's prompts (`key_sim`) |
| `both` | both | default for `mw-prefetch=true` |

The hint for step *t*+1 is sent at the start of step *t*, so it also covers the gap before step
*t*'s own calls arrive. In that gap nothing is waiting yet, and each agent's latest prompt (from step
*t*−1) is also the prefix of its step-*t* prompt, so it gets copied back in agent order. That pin is
released when the agent's step-*t* call is admitted. After the call finishes, the same plan brings
back its step-*t* prompt for step *t*+1.
| `observe` | never | same telemetry, no prefetch: the baseline for plain HiCache |

Client side:
- `run_sim.py --prefetch-hints` sends the next LLM step's agent order at the start of each step (`Telemetry.send_prefetch_hint`). It records the order in `prefetch_hints/<sim>.jsonl`.
- The proxy forwards it (`POST /mw/schedule` → SGLang `/mw/prefetch`) and records it in `prefetch_hints.jsonl`.
- `orchestrate.py` turns block flags `mw-prefetch=<mode>` and `mw-pf-<name>=<v>` into the server environment (`MW_SGL_PREFETCH`, `MW_PF_<NAME>`). It adds `--prefetch-hints` to the clients when the mode takes hints.
- `scripts/modal_oasis.py` lets `mw-*` flags through its CLI check and runs `prefetch_report.py` after `analyze.py`.

### Correctness rules

- **Same bytes.** The host copy was written from the device KV, and `MW_SGL_NO_OUTPUT_INSERT` keeps decoded tokens out of the tree. So a prefetched prefix gives the same logits as a device hit or a deterministic recompute. Expect same-work 1.0; check it with `prefetch_report.py --same-work`.
- **No reuse races.**
  - The copy stream first waits for everything already queued on the forward and schedule streams, because a freed slot may still be read by a batch in flight (overlap scheduler).
  - Every extend or mixed batch waits on the GPU for copies still in flight. This is conservative: a node split can move prefetched slots to a node we don't track.
  - Decode batches never wait.
- **Locks like `load_back`.** A load allocates slots (evicting unpinned LRU nodes, never below the `MW_PF_RESERVE` headroom), re-points the nodes and locks the path. The lock is dropped only after the copy has finished and the target has been admitted, or on TTL or the pressure valve. An unlock requested mid-copy is deferred until the copy finishes.
- **Bounded.**
  - Pinned KV is capped at `MW_PF_MAX_PINNED` of the pool.
  - If a prefill round admits nothing while requests wait, pins that aren't for the queue head are released, with a cooldown.
  - TP or PP > 1 disables the prefetcher, because every rank would have to make the same tree decisions.
- **Never breaks the server.** Every hook is wrapped and logs errors as `"kind": "error"` lines.

### Knobs (environment, or `mw-pf-*` block flags)

| Variable | Default | |
|---|---|---|
| `MW_PF_LOOKAHEAD` | 8 | waiting requests examined per tick |
| `MW_PF_WINDOW` | 8 | hinted agents pinned ahead, per sim |
| `MW_PF_MIN_TOKENS` | 256 | smallest host prefix worth a copy |
| `MW_PF_RESERVE` | 0.10 | pool fraction never used for prefetch |
| `MW_PF_MAX_PINNED` | 0.30 | pool fraction pinned at most |
| `MW_PF_EVICT` | 1 | may evict unpinned LRU nodes to make room |
| `MW_PF_TTL_S` | 600 | a pin unused this long is dropped |
| `MW_PF_RECHECK_TICKS` | 16 | a target that needed nothing is matched again only after this many ticks |

## How to run (first GPU run)

Use the same world as `warmfork_hic`, with three blocks on one server each:
- `hic`: plain HiCache with `observe`, the baseline;
- `hicq`: queue lookahead only;
- `hicpf`: queue lookahead plus hints.

```bash
HIC="schedule-policy=lpm,enable-hierarchical-cache,hicache-ratio=1.5,hicache-write-policy=write_through"
IASERVE_OASIS_MEM_GB="128,176" modal run --detach scripts/modal_oasis.py --run-id hicpf1 \
  --profiles-from evict2 --no-output-cache \
  --blocks "hic:$HIC,mw-prefetch=observe;hicq:$HIC,mw-prefetch=queue;hicpf:$HIC,mw-prefetch=both" \
  --arms "iso_int=sequential;flush=each|k2_int=concurrent;flush=before"
```

Run `modal run scripts/modal_oasis.py --smoke` first. Afterwards:

```bash
python bench/oasis_steptime/prefetch_report.py runs/modal/hicpf1/pilot --same-work hic hicpf
python bench/oasis_steptime/crossover.py runs/modal/hicpf1/pilot   # per-step walls and hits
```

**What decides it**

1. **Same work is 1.0** between `hic` and `hicpf` (and `hicq`). Anything less is a bug in this module.
2. **Exposed-copy share.** This is the share of host tokens still copied at admission. It is 1.0 for `hic` by construction. Its token count bounds what preloading can save: at about 20 GB/s and 147 KB per token, every 100k exposed tokens is about 0.7 s of copy.
3. **Wall time and hit rate** per step, steps 9–12 especially, for `iso_int` and `k2_int` against `hic`.
4. **No regressions:** `valve`, `extend_waits` and retractions (`kv_*.jsonl`) should not rise sharply against `hic`.

**Expectation, written before the run:** a small win.
- Stock HiCache already overlaps the copy layer by layer with the same request's prefill. Only the part of the copy that runs longer than the compute is exposed, plus the first layer's latency.
- The likely gain is a few seconds per late step: low single-digit percent of the 628 s isolated arm.
- `hints` should matter most at the first batch of each step, `queue` within a step.
- If the exposed-copy share in `hic` is already small, preloading can't pay, and the next lever is the eviction order (below).

## Schedule-aware eviction (2026-11-22)

Status: implemented and unit tested on CPU (`tests/test_mw_evict.py`, 19 tests; the 18 prefetch
tests still pass). **Not yet run on a GPU.**

**Why.** LRU is the worst policy for this schedule. Every agent calls once per step in agent order,
so the prefixes served earliest in step *t* are the oldest when the pool overflows, and they are
also the first ones step *t*+1 needs. Belady's rule (evict what is needed furthest in the future)
is computable here because the schedule is known.

**What was built** (in `mw_prefetch.py`, switched on by `MW_SGL_EVICT=schedule`, independent of
`MW_SGL_PREFETCH`, with or without `--enable-hierarchical-cache`):

- **Node owners.** After each prefill (`RadixCache.cache_unfinished_req`) and before a finished
  request is cached, the request's prompt nodes are tagged with its `(sim, agent)`, from the leaf
  up, stopping at the first node that already has that owner. `_split_node` copies the child's
  owners to the new parent. An untagged node (an output tail, or a request without a harness rid)
  takes the owners of its nearest tagged ancestor. Shared prefixes collect every agent that uses them.
- **Next use (`ScheduleModel`).** It counts calls of that sim until the agent's next call.
  - An agent that hasn't called yet in its sim's current step is at its position in that step.
  - One that has called is at N + its position in the next step.
  - Positions come from the hints (the same `POST /mw/prefetch` message the prefetcher uses).
    Without hints, they come from the order each agent's first call of the last step arrived.
  - A node's next use is its soonest owner's.
  - Branch first steps: a hint with `key_sim` makes the warm-up's prompts count as used at the
    branch's planned position, until that branch's agent makes its own call.
- **Queued and running calls are needed now** (distance 0, evicted last). A call counts as done
  only when it finishes (`cache_finished_req`), not when it arrives.
  - In OASIS all 30 agents of a step call at once, so a whole step sits in the queue together.
  - The first version counted arrival as done. It then evicted the prefixes of requests still
    waiting in the queue before anything else.
  - Pilot job 62774205 (block evpf, ctrl branch, same work 240/240): hit rate 0.19 against LRU's
    0.40 at LLM step 12, and wall +8% over the 8 steps. That job was cancelled after ctrl.
  - LRU had avoided this by accident: LPM re-matches every waiting request each scheduling
    round, which refreshes those prefixes' access times.
  - Among finished agents, the furthest in the next step's order go first. So the same agents are
    evicted every step and the rest stay resident: Belady on a cyclic schedule whose working set
    (about 1.2M prompt tokens per step by LLM step 10) is 2.7× the 448k-token device pool.
- **No next use** (evicted first, LRU among them):
  - the sim has had no request or hint for `MW_EV_STALE_S` (default 900 s; it must exceed the gap
    between two steps of one sim);
  - the sim is hinted and has no plan for the agent's next step (the run's last step, or the agent
    does not act);
  - nobody owns the node.
- **Order (`ScheduleEvictionStrategy`, put on the tree's `eviction_strategy`).**
  - No known next use goes first.
  - Then known next use, furthest first, with the original strategy (LRU) breaking ties.
  - The root sorts last, because `evict_host` stops when it pops the root.
  - The same order governs device eviction (`evict`, which demotes to host under write_through),
    host eviction (`evict_host`) and the evictions the prefetcher's own loads trigger.
- **Bounded cost.** A priority is a walk up to the nearest tagged node plus memoized dictionary
  lookups. The memo is cleared on every request or hint and once a second.
- **Same work.** Eviction order changes only which prefixes are cached, never the KV values, so
  same-work should stay 1.0 under `MW_SGL_NO_OUTPUT_INSERT`, as for any cache change.
- **Disabled with TP or PP > 1.** Ranks would decide staleness by their own clocks, and their trees
  would diverge.

**Telemetry** (same `prefetch_<pid>.jsonl`):
- `evict_config`: enabled, tree class, fallback strategy.
- `evict_state`, once a second, cumulative:
  - `hints`, `calls`: hints and calls the model has seen;
  - `tagged`: nodes tagged;
  - `splits`: owners copied at node splits;
  - `known` / `unknown`: priorities computed with and without a next use.
  A high `unknown` share in a live run means the tags or the staleness setting are off.
  The existing `kv_<pid>.jsonl` "evict" lines still show what was freed (plain `RadixCache` only;
  `HiRadixCache` overrides `evict`).

**Knobs.** Block flags `mw-evict=schedule` (or `true`) → `MW_SGL_EVICT`; `mw-ev-stale-s=<s>` →
`MW_EV_STALE_S`. With `mw-evict` set, the clients send next-step hints even without `mw-prefetch`.

**First GPU run.** Same world and arms as the prefetch run, on one server each. The first two blocks
isolate eviction, and the last asks whether eviction and preloading add up:

```bash
HIC="schedule-policy=lpm,enable-hierarchical-cache,hicache-ratio=1.5,hicache-write-policy=write_through"
IASERVE_OASIS_MEM_GB="128,176" modal run --detach scripts/modal_oasis.py --run-id hicev1 \
  --profiles-from evict2 --no-output-cache \
  --blocks "hic:$HIC,mw-prefetch=observe;hicev:$HIC,mw-prefetch=observe,mw-evict=schedule;hicevpf:$HIC,mw-prefetch=both,mw-evict=schedule" \
  --arms "iso_int=sequential;flush=each|k2_int=concurrent;flush=before"
```

A plain-radix pair (`schedule-policy=lpm` with and without `mw-evict=schedule`) tests the same rule
where an eviction means recompute rather than a host copy. That is where the gap to LRU should be
largest.

**What decides it:**
1. Same work 1.0 against `hic`.
2. Cache hit rate and wall time at steps 9-12, where the pool overflows. Expectation, written before
   the run: hits up by several points over LRU at those steps. Under HiCache much of the gain is
   already taken by host copies, so wall gains should be modest. On plain radix they should be larger.
3. Exposed-copy tokens (`prefetch_report.py`): Belady keeps the next agents on the device, so fewer
   copies should be needed at admission.
4. The `evict_state` `unknown` share stays small while sims are running.

### Seeded activation and the horizon (2026-11-22)

The w30 pilot (Cannon job 62766574) showed a workload flaw: with 30 agents all acting every step,
the rumour reached 90-100% of agents within one or two steps of the fork, so branches differed
everywhere at once. The workload now has a second shape:

- `run_sim.py --activation P`: in each LLM step every agent acts independently with probability P.
  The draw is keyed on (world seed, step) only, so the warm-up and every branch of a world share one
  schedule, fixed before the run. Active agents act in agent-id order. The value is stored in the
  snapshot, and a branch with a different value refuses to start. Default 1 = the old workload.
- Bigger worlds: `profiles_1000.csv` was cut from the same 1371 generated personas
  (`gen_profiles.py worlds --sizes 1000`; worlds are nested, so its first 30 and 111 agents are the
  old worlds' personas). The follow graph is still `ring:k=4,p=0.1,seed=7`, built for N.
- Hints: the next step's active agents go in `agents` (the prefetcher reads only those). The rest
  of the run's schedule goes in a new `horizon` field ({step: agents}). Only the eviction model reads
  it: an agent's distance is the calls of every step from the current one up to its next active
  step, plus its position there. Without a horizon, behaviour is unchanged.
- Plans: `plans/w1000/act_pilot.json` (1000 agents, P = 0.1, about 100 calls a step, 5-step warm-up,
  10 LLM steps, ctrl + b1, b2, b10, b12, blocks `lru` and `evpf`). `act_stub.json` is the VM stub
  check.

Why it matters for eviction: an agent's prefix is now reused about 1/P steps later, after roughly
N x per-agent-prefix tokens of other agents' traffic, which is far past the device pool. LRU keeps
the most recently used agents, who are the least likely to act next. The schedule-aware rule keeps
the agents due soonest.

## Not done / next

- **Schedule-aware eviction:** built 2026-11-22, see the section above; not yet run on a GPU.
- **Prefetch evictions bounded by the target's next use.** A prefetch load still evicts the furthest-away
  prefix even when that prefix is needed sooner than the agent being preloaded. Eviction should stop
  at the target's own distance.
- **Collusion workload.** It runs on vLLM 0.8.5, where the same idea would go into vLLM's KV offloading connector. The harness side (activation known from the keyed RNG) carries over.
- **TP > 1.**
- **Newer SGLang.** On 0.5.21+, `disable_finished_insert` is gone, so same-work may break regardless of this module.
