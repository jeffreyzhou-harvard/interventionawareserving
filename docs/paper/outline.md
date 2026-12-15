# Paper outline: serving counterfactual branches of LLM agent simulations

Draft, 2026-12-14. Structure follows ScaleSim (Pan et al., 2026,
[arXiv:2601.21473](https://arxiv.org/abs/2601.21473)), our closest prior work, adapted to our claims. Writing guide:
Neel Nanda, [Highly opinionated advice on how to write ML papers](https://www.alignmentforum.org/posts/eJGptPbbFPZGLpjsp/highly-opinionated-advice-on-how-to-write-ml-papers).
Items marked **(new run)** come from the one additional GPU job (§5.1), and items marked **(normal-server run)** from
the normal-server comparison Minlan asked for (§5.1); everything else uses runs we already have.

## Narrative in three sentences

Researchers study interventions in LLM social simulations by forking one world into many branches, and the branches
recompute work other branches already did: in our 250-agent OASIS world, 68 % of prompt tokens had already been computed
by another branch, but a per-branch prefix cache captured only 30 %. Running all branches of a step together, sending
their calls agent by agent and answering byte-identical calls once, captures most of that redundancy. On 251 branches
over 4×A100 it halves GPU cost (2.0×) while 99.5 % of answers stay identical, and we traced the remaining 0.5 % to
dropped connections.

Claims:
1. Branches share most of their compute, and the share falls over steps (measurement).
2. The order of requests decides whether that sharing is captured, more than group size or cache capacity (design).
3. The full system is 2.0× cheaper with outputs kept exact (end to end). The speed-up must be restated against the
   fair baselines from the one new job (§5.1), and given separately for a normal, non-deterministic server (§5.2): the
   2.0× was measured with deterministic inference on.

## Title

"[Name]: Serving Counterfactual Branches of an LLM Social Simulation with Exact Cross-Branch Reuse"

Narrowed from "LLM Agent Simulations": the evaluation has one workload (§5.6).

## Abstract

- Researchers fork one simulation into many branches, one per intervention.
- The branches recompute what other branches already computed: 68 % of prompt tokens, of which a per-branch cache
  captures 30 %.
- Two observations: within a step, every branch's call for an agent shares that agent's prefix and is known in advance;
  and outputs must not change with the schedule.
- Result: 2.0× lower GPU cost on 251 branches with 99.5 % of answers identical (replace with the speed-up over a fair
  baseline once measured, and add the speed-up on a normal server).

## 1. Introduction

- **Fig. 1 (concept).** A world forked into B branches; each step's calls grouped by agent across branches, with the
  shared prefix drawn once.
- **Fig. 2.** Share of prompt tokens already computed by another branch (68 %) against the share captured (30 %), per
  step.
- **Fig. 3.** Reusable prefix falling from about 0.75 to 0.14 over 10 steps: the redundancy is front-loaded and decays.
- **Two key observations.**
  1. Within a step, all branches' calls for one agent share that agent's prefix, and the number of calls per
     branch-step is known in advance (each active agent makes exactly one call).
  2. Intervention studies need outputs that do not depend on the schedule, so every optimization must leave answers
     exact.
- **Contributions**, each tied to a section: (1) characterization of cross-branch redundancy (§3); (2) the design:
  branches in lockstep, agent-major dispatch, identical calls answered once, schedule-aware eviction, and an exactness
  fix (§4); (3) the evaluation (§5).

## 2. Background and related work

Short, as in ScaleSim.
- LLM social simulations and interventions: OASIS, MAC, AgentSociety. Forking for counterfactuals is the setting; no
  OASIS fork offers it ([survey](../oasis_forks_survey.md)).
- Prefix caching and serving systems: SGLang radix cache and HiCache, vLLM.
- Systems for agent workloads: ScaleSim, KVFlow, AI Metropolis, InferCept, one sentence each on what they assume;
  TokenDance as the closest multi-branch system.
- Full comparison table in Appendix B, with two columns ScaleSim's table lacks: reuse across branches, and outputs
  unchanged by schedule.

## 3. The workload: counterfactual branching

New; ScaleSim has no such section. Carries claim 1.
- How a fork works: exact snapshot and restore, seeded activation, a keyed random seed per branch.
- The 250-agent rumour world, one branch per seeding agent.
- Measurements: prompt layout and growth (4.7k to 10.8k tokens per call), the redundancy figures, and why redundancy
  decays: an agent's prompt carries every earlier feed, so once it differs it differs at every later step.

## 4. Design

- **4.1 Why existing systems fail.** Toy timeline (like ScaleSim's Fig. 4) with two failures: one branch at a time
  recomputes the shared prefix; all branches together on stock SGLang fall back to first-come-first-served once more
  than 128 requests wait, so calls from many branches interleave and the cache thrashes.
- **4.2 Abstraction.** Step-synchronous release: the proxy knows each branch's call count and releases the step as one
  batch sorted by agent. Takes the place of ScaleSim's invocation distance.
- **4.3 Mechanisms.** Agent-major dispatch; identical calls answered once (memo); eviction and prefetch that use the
  branch schedule, with a plain statement of how this differs from ScaleSim's eviction.
- **4.4 Keeping outputs exact.** The HiCache load-back race and the fix (load-back waits for the forward stream).
- Interfaces (`/mw/expect`, memo, gate files) in Appendix A, as in ScaleSim's Table 1.

## 5. Evaluation

Scoped to one additional GPU job on Cannon, plus the normal-server comparison Minlan asked for, which runs on Modal.
Everything else comes from runs we already have, the MIG pilots or the simulator.

- **5.1 Setup.** Qwen3-4B-Instruct-2507 on SGLang 0.5.10 (deterministic inference), 4×A100-SXM4-80GB on Cannon (one
  server per GPU) and a MIG slice; 251-branch workload. Baselines:
  - (a) one branch at a time, cache flushed before each (job 63508559, have);
  - (b) one branch at a time, cache kept between branches (`seq_keep`) **(new run)**;
  - (c) all branches together on stock SGLang settings: arrival order, no memo, LRU eviction (`all_stock`)
    **(new run)**.

  Baselines (a)–(c) all use HiCache with LRU eviction, so it needs no run of its own. ScaleSim is compared in §2 and
  Appendix B from its design, not run: its paper links no code (check before submission).

  **The one new job.** One 4×A100 node on Cannon (`gpu`, `rcai_lab`), about 4.5 h, roughly 55M TRES-s. Each
  configuration runs on one GPU with shard 0's 63 branches, the same per-GPU workload as the original runs:

  | GPU | Configuration | Use |
  |---|---|---|
  | 0 | `seq_keep`, first 45 of the 63 branches | baseline (b); compared with the same 45 branches of baseline (a) |
  | 1 | `all_memo`: `all_stock` plus the memo | the memo's share of the speed-up (§5.4) |
  | 2 | `all_stock` | baseline (c) |
  | 3 | `all_sys`: the full system | second headline run (n = 2), and a check on sharing the node |

  Sharing the node: the configurations finish at different times and share CPU and host-memory bandwidth. GPU 3 repeats
  the original optimized run's shard 0, so if its time matches that run's within about 2 %, the node sharing did not
  distort timing. The cap at 45 branches keeps `seq_keep` within the concurrent runs' wall time; time per branch is
  steady in one-at-a-time runs (305–354 s in job 63508559). Plans to adapt: `make_w250_ablation.py` on branch
  `w250-baselines` (056891b).

  **The normal-server comparison (requested by Minlan).** The two full runs repeated with deterministic inference
  off, on all 251 branches: for each of the four shards, one branch at a time with the cache flushed before each
  (`normal_full_s0..3`, the normal-server copy of baseline (a)), then the full system (`normal_fullsys_s0..3`). Plans
  and the seed test are on `OASIS` (690e778, 472cf27). Run on Modal on 2026-12-14 (run `norm2`, volume `iaserve-runs`
  under `w250/norm2/`): one A100-SXM4-80GB per shard, 6.3 h each, roughly $120 in all. Each shard's baseline and full
  system ran back to back in one container on one GPU, because Modal's machines differ in speed and a ratio is only
  fair within one. All eight runs finished with no failed calls and no preemption. The Modal runner for this
  (`scripts/modal_oasis.py`) is on branch `w250-baselines` (9b0728c).

  Seeded sampling was tested first and is not used (`seed_test.py`, Modal run `seed1`). The hook loads, but answers
  still change with what else is in the batch: 19–22 % of answers matched across batch compositions, no better than
  without the hook (6–20 %), against 100 % in deterministic mode. So these are the plain plans, and answers cannot be
  compared call by call (§5.3). The same test measured output at 105 tokens/s against 75 in deterministic mode.

  Shard 0 also has normal-server versions of `seq_keep`, `all_stock` and `all_sys` (Modal run `norm1`: 5.55 h, 3.47 h
  and 2.59 h, no failed calls). Each ran on a different machine and the `seq_keep` one was slow, so take no ratios
  from them: the same `all_sys` plan took 2.31 h in `norm2`, slower at every step from the first.
- **5.2 End-to-end.** Time per GPU and GPU cost of the full system against baselines (a), (b) and (c) (**new run** for
  b and c), on 63 branches per GPU; time per step against step number (have: 30× → 1.3×). The 8-branch MIG pilot
  (job 63714890) gives a second, small-cache point; no sweep over branches per GPU.

  On a normal server (**normal-server run**, have): time per GPU of the full system against the one-at-a-time
  baseline, next to the deterministic figures. Result: 1.80× in total, 16.01 against 8.90 GPU-hours, where
  deterministic mode gave 2.0×.

  | Shard | One at a time, flushed | Full system | Speed-up |
  |---|---|---|---|
  | 0 | 3.94 h | 2.31 h | 1.71× |
  | 1 | 4.00 h | 2.25 h | 1.78× |
  | 2 | 4.04 h | 2.15 h | 1.88× |
  | 3 | 4.03 h | 2.19 h | 1.84× |

  Times are the sum of the run phases, as in `fullsys_vs_seq.py`. Both runs are faster than in deterministic mode, the
  baseline by more (213–284 s per branch against 305–354 s in job 63508559), which is why the ratio is lower.
  Shard 2 ran on a card limited to 400 W, the others at 500 W. Over the 82,830 calls the full system computed 232 M
  prompt tokens against 448 M and 5.4 M output tokens against 8.1 M; the memo answered 29,777 calls (36 %).
- **5.3 Exactness.** Share of answers identical to the one-at-a-time run, and where the 0.5 % comes from (dropped
  connections) (have). The new job adds the same check for each of its four configurations. It does not apply to the
  normal-server runs, where answers differ from run to run (§5.1): the check counts 0 of 82,830 identical there, as it
  must, since it includes tool-call ids and token probabilities. For those runs report completed and failed calls
  (all 82,830 completed in both, none failed) and tokens computed. On a normal server the memo still answers
  byte-identical calls once, so those branches share one sample where separate calls would each draw their own: state
  this.
- **5.4 Ablation and breakdown.**
  - On the A100 (**new run**): `all_stock` → `all_memo` → `all_sys`. This splits the speed-up into running branches
    together, the memo, and the rest (agent order and eviction together).
  - Agent order and eviction one at a time, on the MIG slice (have; 8 branches × 10 steps): one at a time 7,859 s;
    all together, arrival order 6,508 s (0.83×); agent order 5,404 s (0.69×); agent order with memo 5,218 s; plus
    eviction and prefetch 5,121 s (jobs 63714890, 64480100, 64480993). State that this is a small-cache regime: on the
    A100 cache the simulator predicts agent order is worth only about 1.5 %.
  - Tokens computed, and time split into prefill, decode and queueing, for each run (have for the two full runs).
- **5.5 Sensitivity.** Cache size 63k to 682k tokens in the calibrated simulator, agent order against branch order
  (have). Simulator error against measured runs in one sentence; details in Appendix C.
- **5.6 Generality.** Not evaluated: one workload (rumour seeding in one 250-agent OASIS world). The title and claims are
  narrowed to match, and §6 says so.

## 6. Limitations

ScaleSim has none; we should.
- One model and one workload. The headline run has n = 2; the other configurations n = 1.
- The A100 ablation does not separate agent order from eviction; that split is measured only on a MIG slice.
- Branches per GPU tested at two points only (8 on MIG, 63 on A100), plus the simulator.
- Exactness holds in deterministic mode only. On a normal server the speed-up is measured (§5.2), but answers cannot
  be compared call by call, seeded sampling did not make them repeatable (§5.1), and the memo makes byte-identical
  calls share one sample.
- On a normal server only baseline (a) is run on all four shards; baselines (b) and (c) and the ablation are not. Those
  runs are on Modal, one container per shard, not on the Cannon node.
- The four ablation configurations shared one node (checked with GPU 3, §5.1).
- The memo depends on deterministic decoding with keyed seeds.
- The capacity-aware split tree did not help; reusing outputs across branches is not viable.

## 7. Conclusion

## Appendices

- A. Interfaces.
- B. Related-work comparison table.
- C. Trace-driven simulator and its calibration.
- D. Negative results: split tree, prompt-sensitivity test, near/far branch pairs.
- E. Reproduction: commits, seeds, Blob archive.

## Changes from ScaleSim's structure, and why

- A workload section (§3) before the design: claim 1 is a measurement and needs its own evidence.
- Exactness gets design and evaluation subsections: it most clearly separates us from ScaleSim.
- An ablation, not only a time breakdown: ScaleSim never separates prefetch from eviction, and a reviewer will ask how
  much of the 2.0× comes from running branches together. Ours is one GPU job (§5.4) plus existing MIG runs.
- Limitations stated.

## Experiments still needed

1. One GPU job (§5.1): one 4×A100 node on Cannon, about 4.5 h, roughly 55M TRES-s, running `seq_keep` (45 branches),
   `all_memo`, `all_stock` and `all_sys` side by side.
2. The normal-server comparison (§5.1), which Minlan asked for: `normal_full_s0..3` and `normal_fullsys_s0..3` on
   Modal, four A100s for 6.3 h. Done 2026-12-15 as run `norm2`: 1.80× (§5.2).

Dropped to save GPU time, each covered by existing data or stated as a limitation: a separate A100 ablation of agent
order and eviction, a sweep over branches per GPU, a second workload, and a ScaleSim run.

Sources: [`docs/adaptive_scheduler.md`](../adaptive_scheduler.md) (§1, §5, §8),
`docs/mac_optimizations.md` (not yet pushed), and `TODO.md`.
