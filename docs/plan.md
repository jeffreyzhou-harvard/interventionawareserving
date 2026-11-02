# Working plan

Last updated 2026-11-01 (first GPU results). The proposal is in [proposal.md](proposal.md); the
engine reading that this plan relies on is in [engine_notes.md](engine_notes.md).

## Where we are

Verdict from reading the ScaleSim/KVFlow fork: **viable; the engine risk is bounded, the
hypothesis risk is not.** EAGLE's draft and verify are cleanly separated, so a draft-model-free
"SIBLING" algorithm that verifies a sibling branch's committed tokens is a contained change. That
change exists (`engine/kvflow/.../speculative/sibling_*.py`) and **runs end to end on a GPU**
(Modal L4, `scripts/modal_run.py`): lineage is pushed, drafts are proposed and 91% of them are
accepted, nothing crashes. The first measurements, below, answer Track A's question for the toy
world and surface a second problem we had not planned for: greedy decoding is not reproducible on
this engine version, so "outputs must match" has to be judged against a noise floor.

## The next-steps checklist, mapped to the repo

| Step | Status | Where |
| --- | --- | --- |
| Set up ScaleSim: clone the full repository and run its modified SGLang backend | vendored at `engine/kvflow` (`engine/UPSTREAM.md`); runs on Modal (`scripts/modal_run.py`, L4) after fixing two fork crashes (hardcoded log path, stale radix nodes after `flush_cache`) | engine/, scripts/, configs/server/ |
| Connect a simulator, including the agent timing metadata ScaleSim needs | tagged client (`agent_id`, `branch_id`, `sim_step`), `/v1/update` push (`--push-timesteps`), toy feed world as the stand-in simulator | `iaserve/sim/` |
| Run one baseline world and three intervention worlds, controlled model and initial conditions | runner supports N branches, seeds, greedy, three modes; 2 interventions implemented (`warning_label`, `remove_post`), add a third once the platform is chosen | `iaserve/sim/run_branches.py`, `iaserve/sim/world.py` |
| Record prompts, outputs, runtime, GPU memory for every branch | JSONL per branch + `summary.json` + nvidia-smi monitor | `iaserve/overlap/schema.py`, `iaserve/sim/gpu_monitor.py` |
| Measure reuse beyond exact caching: accepted draft tokens, how fast overlap disappears | measured twice on the toy world (§First GPU results): identical inputs exist only at step 0; changed-input agents share a 7-14 token prefix, then 25-28% of trigrams | `iaserve/overlap/metrics.py`, `analyze.py`, `runs/modal/*/track_a` |
| Implement cross-branch drafting and verification using only drafts already available | SIBLING worker + registry + `/v1/branches` lineage, exercised live: 4.5k drafts proposed per run, 91% accepted, 15% fewer forwards per request | `engine/kvflow/python/sglang/srt/speculative/sibling_*.py` |
| Add the scheduler deciding when branches generate, reuse drafts, or briefly wait | pure policy (`decide`, `schedule_tick`, `plan_order`) + `step-donor-first` mode in the runner; not yet driven by live server stats | `iaserve/sched/policy.py` |
| Compare batching, ScaleSim, ScaleSim + exact caching, and ours on identical workloads/hardware | first table below (plain, exact cache, SIBLING with/without lineage, two schedules); ScaleSim's hierarchical-cache config not yet run | `scripts/modal_run.py`, `iaserve/bench/compare.py`, `configs/server/` |
| Verify matching outputs and world states; report completion time, GPU-seconds, memory | implemented, but **greedy outputs are not reproducible on this engine version** (89-93% of 96-token outputs differ between two runs of the same workload); SIBLING sits inside that noise floor, which is the strongest statement possible until deterministic inference is available | `scripts/modal_run.py` (`suite.json`), `iaserve/bench/compare.py` |
| Ask ScaleSim's authors for the experiment scripts and configs | draft written, not sent | `docs/upstream_request.md` |


## First GPU results (Modal L4, 2026-11-01)

Setup: Qwen2.5-1.5B-Instruct in bf16 on one L4, the toy feed world with 30 agents, 4 steps,
three branches (`baseline`, `warning_label`, `remove_post`), 96 max tokens, greedy; 357
requests and about 29.5k generated tokens per run. `modal run scripts/modal_run.py`; raw data in
`runs/modal/suite4` and `runs/modal/suite5` (not committed), cross-run report in `suite.json`.

| Configuration | wall (s) | tok/s | peak MiB | outputs differing from reference |
| --- | --- | --- | --- | --- |
| plain server, sequential, concurrency 32 (reference) | 34.7 | 842 | 5978 | 0 / 357 |
| plain server, sequential, concurrency 4 | 118.2 | 246 | 6050 | 331 / 357 |
| plain server, step-donor-first | 26.1 | 1122 | 6046 | 327 / 357 |
| plain server, step-donor-first + exact response cache | 20.7 | 908 | 6000 | 206 / 213 (144 cache hits) |
| SIBLING server, no lineage (verify path, no drafts) | 41.4 | 714 | 6032 | 316 / 357 |
| SIBLING server, lineage 1←0, 2←0, sequential | 39.8 | 737 | 6164 | 316 / 357 |
| SIBLING server, lineage, step-donor-first (earlier suite) | 38.2 | 768 | 6388 | 322 / 357 |

SIBLING counters for the lineage runs: 4.5-4.8k draft tokens proposed, 91% accepted, 0.16-0.17
accepted drafts per request-forward averaged over all requests (the donor branch gets none),
69.7 verify forwards per request against 81.8 without lineage. Under step-donor-first the
receivers run in a bigger batch than the donor and acceptance drops (2.5k drafted, 82%
accepted, 0.08 per forward). CUDA graphs are off for SIBLING, and every request pays for a
6-token verify chain whether or not it has a draft, which is the 714 vs 842 tok/s gap.

**Finding 1: greedy decoding is not reproducible on this engine.** The same plain server, the
same prompts, greedy: concurrency 32 vs 4 changes 331 of 357 outputs; two runs with identical
settings (branch 0 of two sibling runs, of two step-donor-first runs) differ in 89-93% of
outputs. Divergence comes early (mean matching prefix 11-12 of ~86 tokens; 16% of outputs
differ from the first token). Request arrival order changes batch composition, bf16 kernels are
not batch-invariant, and near-ties flip. SGLang `0.5.2rc1` predates `--enable-deterministic-inference`.
Consequences: (a) the "hard output-equality" metric is unusable as written; SIBLING's mismatch
rate and depth equal the plain-vs-plain floor, which rules out a gross verify bug but proves no
more; (b) identical-input agents are not exact-cache territory for the engine either: 44-69% of
them diverge from their own sibling within 96 tokens; (c) sibling drafts stop matching at the
first flip, so nondeterminism caps SIBLING's gain even where inputs are identical.

**Finding 2: the pre-registered decision rule says pivot.** Track A with the HF tokenizer, two
replicates:

| Population | n | exact output | mean matching prefix (tokens) | prefix k=5 accepted/forward | oracle forward reduction prefix / ngram |
| --- | --- | --- | --- | --- | --- |
| identical input (step 0 only) | 29-32 | 31-56% | 27-42 | 1.9-3.2 | 45-61% / 54-67% |
| changed input (steps 1-3) | 87-90 | 0-4.5% | 7-14 | 0.08-0.34 | 6-12% / 27-34% |

From step 1 on, every agent's input has changed (the intervention touches every feed). For that
population prefix-aligned drafting accepts 0.08-0.34 drafts per forward against the threshold of
3: it will not beat plain decoding, and the engine confirms it (15% fewer forwards, 3% wall-clock
gain). The `ngram` proposer is the one column worth pursuing (27-34% fewer forwards in the oracle;
a live run with `--policy ngram` is queued). Caveat: 96-token social posts are a high-entropy
workload; a structured simulation platform with longer, more templated outputs could overlap more.

**What this changes.** Determinism first: either rebase the fork onto an SGLang release with
`--enable-deterministic-inference`, or backport its batch-invariant kernels, before any
"outputs match" claim or a clean acceptance measurement. Then evaluate the pivot options on the
real platform: retrieval-style (`ngram`) sibling drafts, and KV-sharing-only via ScaleSim's
hierarchical cache. Engine work that still pays: CUDA graphs for the verify path and not padding
draft-less requests into verify chains (serve the donor on a plain server, open decision 2).

## Tracks (independent; one person each)

### Track A: hypothesis test (do this first; no fork needed)

1. Pick the simulator (open decision 1). Until then the toy feed world is enough to exercise the
   pipeline and get a first number.
2. Run two branches with identical seeds and one intervention, greedy decoding, any
   OpenAI-compatible server: `scripts/track_a_demo.sh` (sequential mode so the baseline branch
   is fully logged first).
3. `python -m iaserve.overlap.analyze --donor branch_0.jsonl --receiver branch_1.jsonl --tokenizer <model> --out ... --plot`.
   It reports, separately for agents whose **input is identical** across branches (exact-cache
   territory) and agents whose **input changed** (the population our mechanism is for):
   fraction of identical outputs, mean matching output prefix, n-gram overlap after the first
   divergence, and the oracle chain-verification savings for `k ∈ {3,5,8}` under the `prefix`
   and `ngram` proposers, per simulation step.
4. **Decision rule.** If, for changed-input agents, mean accepted drafts per target forward
   (`prefix`, k=5) is under 3 to 4, prefix-aligned drafting will not beat plain decoding. Then
   either the `ngram` proposer columns justify a retrieval-style proposer, or pivot to
   KV-sharing-only (ScaleSim's path). This single experiment is most of the midterm report.
5. Repeat for a stronger model and a second intervention type to characterise where the
   hypothesis holds.

### Track B: engine

1. GPU bring-up: `scripts/setup_env.sh`, launch `configs/server/dev_qwen2.5-1.5b.yaml`, then
   `configs/server/dev_sibling_qwen2.5-1.5b.yaml`. Expected first failure modes are import or
   attention-backend details on the verify path; everything is tagged `[iaserve]`.
2. **Greedy equivalence**: done as far as this engine allows (§First GPU results). The SIBLING
   server with and without lineage sits inside the plain-vs-plain noise floor, and `sibling_stats`
   shows accepted tokens only with lineage set. A bit-exact check needs deterministic inference
   (rebase the fork or backport SGLang's batch-invariant kernels); that is now the first engine task.
3. Instrument accepted tokens per forward (already counted) and confirm the numbers agree with
   Track A's oracle simulation on the same logs.
4. Then: CUDA graph capture for `TARGET_VERIFY` under SIBLING (`CudaGraphRunner` keys on
   `is_eagle()`); the batching problem (today draft-less requests ride along in the verify batch
   as 1-token chains; measure the overhead, then either split batches or cap chain length when
   few requests have drafts); page size > 1 testing; hierarchical cache + SIBLING together.

### Track C: simulator and scheduler

1. Platform choice (open decision 1), then patch it to send `agent_id`, `branch_id`, `sim_step`
   per call (`iaserve.ids.make_tags`) and to run two processes/branches against one server.
2. Scheduler policy: donor branch first; its outputs register as drafts; the sibling waits up to
   a bounded number of steps or runs independently (`iaserve/sched/policy.py`). Wire it to live
   acceptance stats from `/get_server_info`. Then reuse SScheduler's timestep managers to push
   invocation distances so ScaleSim's holding pins the donor's KV subtree.
3. Multi-intervention lineage (three interventions sharing one donor; later, chains of donors).

## Evaluation protocol (commit to it now)

- **Workload**: fixed seeds, fixed agents/steps, greedy decoding, same prompts for every
  configuration; the toy world until the platform is chosen.
- **Baselines**: independent batched inference; plus exact response cache keyed on the full
  prompt; ScaleSim (hierarchical cache + holding, `/v1/update` driven); SGLang EAGLE or an
  n-gram lookup proposer over the request's own context (retrieval-based baseline).
- **Ours**: SIBLING with `step-donor-first` ordering, then with the full scheduler.
- **Metrics**: end-to-end wall clock, GPU-seconds (wall × GPUs, and utilisation-weighted),
  peak GPU memory, accepted tokens per target forward, and the output check: with deterministic
  inference, every branch's output equals independent greedy decoding (`identical: true`);
  without it, mismatch rate and divergence depth must equal the plain-vs-plain noise floor
  measured in the same suite (`plain_seq_c4`).
- **Report the two populations separately** (identical-input agents vs changed-input agents).
  Exact caching already handles the first; "sub-linear in interventions" rests on the second.

## Risks, in order of likelihood

1. **Not enough token overlap** for changed-input agents. Track A gates everything. *Measured on
   the toy world: 0.08-0.34 accepted drafts per forward, i.e. the risk materialised; see above.*
2. **Nondeterministic greedy decoding** on SGLang `0.5.2rc1` (batch-composition-dependent
   numerics). Blocks exact-equality claims and erodes draft acceptance.
3. **Batching**: SGLang runs a whole decode batch in one forward mode; requests without drafts
   are padded into the verify batch (measured cost: 714 vs 842 tok/s) or must be split out.
4. **Engineering drag**: SGLang `0.5.2rc1` pins, LoRA-per-agent assumptions in ScaleSim's
   prefetch path, hardcoded ports, A100/H100 needed for the paper setup (a 1.5B Qwen on a 24 GB
   card is fine for development). Details in `engine_notes.md` §4.

## Open decisions

1. **Simulation platform and domain** (social-media regulation vs economic interventions);
   decides the third intervention and the real prompts.
2. Whether the engine should also serve the baseline/donor branch in SIBLING mode (simplest, one
   server, verify overhead on the donor) or run the donor on a plain server (two servers, cleaner
   accounting). The harness supports both via server configs.
3. Repo policy for engine changes: keep editing `engine/kvflow` in place (current), or split our
   additions into a patch series for upstream.
4. How to get deterministic inference: rebase the fork (41-file diff on `0.5.2rc1`) onto a
   release with `--enable-deterministic-inference`, or backport the batch-invariant ops and the
   fixed attention split sizes into the vendored tree.
