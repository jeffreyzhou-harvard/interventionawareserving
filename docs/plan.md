# Working plan

Last updated 2026-11-01 (first GPU results, both draft policies). The proposal is in [proposal.md](proposal.md); the
engine reading that this plan relies on is in [engine_notes.md](engine_notes.md).

## Where we are

Verdict from reading the ScaleSim/KVFlow fork: **viable; the engine risk is bounded, the
hypothesis risk is not.** EAGLE's draft and verify are cleanly separated, so a draft-model-free
"SIBLING" algorithm that verifies a sibling branch's committed tokens is a contained change. That
change exists (`engine/kvflow/.../speculative/sibling_*.py`) and **runs end to end on a GPU**
(Modal L4, `scripts/modal_run.py`): lineage is pushed, drafts are proposed and 91% of them are
accepted, nothing crashes. The first measurements, below, answer Track A's question for the toy
world and surface a second problem we had not planned for: greedy decoding is not reproducible on
this engine version, so "outputs must match" has to be judged against a noise floor. The pivot the
decision rule pointed to, n-gram drafts from the sibling branch, has also run live: 30% fewer
request-forwards and 12.5% less wall time than the same server without drafts, in line with the
oracle, so the gain is real but modest on this workload.

## The next-steps checklist, mapped to the repo

| Step | Status | Where |
| --- | --- | --- |
| Set up ScaleSim: clone the full repository and run its modified SGLang backend | vendored at `engine/kvflow` (`engine/UPSTREAM.md`); runs on Modal (`scripts/modal_run.py`, L4) after fixing two fork crashes (hardcoded log path, stale radix nodes after `flush_cache`) | engine/, scripts/, configs/server/ |
| Connect a simulator, including the agent timing metadata ScaleSim needs | tagged client (`agent_id`, `branch_id`, `sim_step`), `/v1/update` push (`--push-timesteps`), toy feed world as the stand-in simulator | `iaserve/sim/` |
| Run one baseline world and three intervention worlds, controlled model and initial conditions | runner supports N branches, seeds, greedy, three modes; 2 interventions implemented (`warning_label`, `remove_post`), add a third once the platform is chosen | `iaserve/sim/run_branches.py`, `iaserve/sim/world.py` |
| Record prompts, outputs, runtime, GPU memory for every branch | JSONL per branch + `summary.json` + nvidia-smi monitor | `iaserve/overlap/schema.py`, `iaserve/sim/gpu_monitor.py` |
| Measure reuse beyond exact caching: accepted draft tokens, how fast overlap disappears | measured twice on the toy world (§First GPU results): identical inputs exist only at step 0; changed-input agents share a 7-14 token prefix, then 25-28% of trigrams | `iaserve/overlap/metrics.py`, `analyze.py`, `runs/modal/*/track_a` |
| Implement cross-branch drafting and verification using only drafts already available | SIBLING worker + registry + `/v1/branches` lineage, exercised live with both policies: prefix 4.5k drafts, 91% accepted, 14% fewer request-forwards; n-gram 13.3k drafts, 63% accepted, 30% fewer request-forwards, 12.5% less wall time | `engine/kvflow/python/sglang/srt/speculative/sibling_*.py` |
| Add the scheduler deciding when branches generate, reuse drafts, or briefly wait | pure policy (`decide`, `schedule_tick`, `plan_order`) + `step-donor-first` mode in the runner; not yet driven by live server stats | `iaserve/sched/policy.py` |
| Compare batching, ScaleSim, ScaleSim + exact caching, and ours on identical workloads/hardware | tables below (plain, exact cache, SIBLING with/without lineage, two schedules, two draft policies); ScaleSim's hierarchical-cache config not yet run; timings comparable within one container only | `scripts/modal_run.py`, `iaserve/bench/compare.py`, `configs/server/` |
| Verify matching outputs and world states; report completion time, GPU-seconds, memory | implemented, but **greedy outputs are not reproducible on this engine version** (89-93% of 96-token outputs differ between two runs of the same workload); SIBLING sits inside that noise floor, which is the strongest statement possible until deterministic inference is available | `scripts/modal_run.py` (`suite.json`), `iaserve/bench/compare.py` |
| Ask ScaleSim's authors for the experiment scripts and configs | draft written, not sent | `docs/upstream_request.md` |


## First GPU results (Modal L4, 2026-11-01)

Setup: Qwen2.5-1.5B-Instruct in bf16 on one L4, the toy feed world with 30 agents, 4 steps,
three branches (`baseline`, `warning_label`, `remove_post`), 96 max tokens, greedy; 357
requests and about 29.5k generated tokens per run. `modal run scripts/modal_run.py`; raw data in
`runs/modal/suite4`, `suite5` (prefix policy) and `suite6_ngram` (n-gram policy), not committed;
the cross-run report is each suite's `suite.json`.

Timing caveat: the suites ran in different containers, and the same run differs by up to 19%
between L4 instances when the GPU is not saturated (plain step-donor-first 26.1 s in suite5 vs
21.2 s in suite6 at 80-89% utilisation; the GPU-bound concurrency-4 run reproduces to 1%). The
host, not the GPU, sets that spread, so rows are comparable within one suite only; every suite now
also runs identical replicates (`plain_seq_rep`, `*_lineage_seq_rep`) to put a number on it. The
first single-container run of both policies (`suite7`) was cancelled by Modal while its first
server was starting, as three earlier launches were ("cancelled by user or a failure", no reason in
the logs); it resumes with `modal run --detach scripts/modal_run.py --run-id suite7 --policy prefix,ngram`
once the cause of the stops is known.

**Prefix policy (suite5).**

| Configuration | wall (s) | tok/s | peak MiB | outputs differing from reference |
| --- | --- | --- | --- | --- |
| plain server, sequential, concurrency 32 (reference) | 34.7 | 842 | 5978 | 0 / 357 |
| plain server, sequential, concurrency 4 | 118.2 | 246 | 6050 | 331 / 357 |
| plain server, step-donor-first | 26.1 | 1122 | 6046 | 327 / 357 |
| plain server, step-donor-first + exact response cache | 20.7 | 908 | 6000 | 206 / 213 (144 cache hits) |
| SIBLING server, no lineage (verify path, no drafts) | 41.4 | 714 | 6032 | 316 / 357 |
| SIBLING server, lineage 1←0, 2←0, sequential | 39.8 | 737 | 6164 | 316 / 357 |
| SIBLING server, lineage, step-donor-first (resumed in a second container) | 38.9 | 764 | 6420 | 324 / 357 |

SIBLING counters, prefix policy: the sequential lineage run proposed 4.5k draft tokens, 91% were
accepted, 0.16 accepted drafts per request-forward averaged over all requests (the donor branch
gets none), 24.9k request-forwards for 29.0k tokens against 29.2k without lineage (14% fewer).
Under step-donor-first the receivers run in a bigger batch than the donor, their numerics shift
and the donor's tokens stop matching earlier: 3.3k drafted, 86% accepted, 0.11 per
request-forward, 10% fewer request-forwards. The SIBLING server without drafts ran 15% slower
than the plain server in this container (714 vs 842 tok/s; CUDA graphs are off for SIBLING and
every request rides a 6-token verify chain whether or not it has a draft) but level with it in
suite6 (830 vs 810 tok/s, different containers), so that overhead needs a same-container A/B
before it counts as a bottleneck.

**N-gram policy (suite6, `--sibling-draft-policy ngram`).** The reference row came from the
first, cancelled invocation's container; the other six rows share one container.

| Configuration | wall (s) | tok/s | peak MiB | outputs differing from reference |
| --- | --- | --- | --- | --- |
| plain server, sequential, concurrency 32 (reference; earlier container) | 36.3 | 810 | 6012 | 0 / 357 |
| plain server, sequential, concurrency 4 | 118.9 | 250 | 6080 | 324 / 357 |
| plain server, step-donor-first | 21.2 | 1376 | 6052 | 320 / 357 |
| plain server, step-donor-first + exact response cache | 17.1 | 1178 | 6000 | 213 / 227 (130 cache hits) |
| SIBLING server, no lineage (verify path, no drafts) | 35.9 | 830 | 6050 | 328 / 357 |
| SIBLING server, lineage 1←0, 2←0, sequential | 31.4 | 938 | 6122 | 325 / 357 |
| SIBLING server, lineage, step-donor-first | 30.8 | 947 | 6374 | 326 / 357 |

N-gram drafts are proposed three times as often as prefix drafts and accepted less often: the
sequential lineage run proposed 13.3k draft tokens, 63% accepted, 0.41 accepted per
request-forward, 20.7k request-forwards for 29.1k tokens, 30% fewer than the same server without
lineage, which is what Track A's oracle predicted for this proposer (27-34%). Batch forwards fell
only 9% (1038 vs 1140) because the donor branch gains nothing; the receiver branches ran 15-19%
faster (11.5 to 9.3 s and 11.8 to 10.1 s) while the donor did not, for 12.5% less wall time
overall (31.4 vs 35.9 s). Step-donor-first again loses acceptance to batch-dependent numerics
(10.5k drafted, 50% accepted, 0.22 per request-forward, 18% fewer request-forwards) and stays
45% slower than the plain server's step-donor-first run, whose 60-request batches it cannot match
with 6-token verify chains and no CUDA graphs.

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
3: it will not beat plain decoding, and the engine confirms it (14% fewer request-forwards, 3%
wall-clock gain). The `ngram` proposer is the one column worth pursuing: the oracle says 27-34%
fewer forwards and the live `--sibling-draft-policy ngram` run delivered 30% fewer
request-forwards and 12.5% less wall time on the same server. The gain is bounded by the overlap
the oracle measured, not by the engine, and three Track A replicates agree on it (suite4, suite5,
suite6: changed-input n-gram reduction 27-34% every time). Caveat: 96-token social posts are a
high-entropy workload; a structured simulation platform with longer, more templated outputs
could overlap more.

**What this changes.** Determinism first: either rebase the fork onto an SGLang release with
`--enable-deterministic-inference`, or backport its batch-invariant kernels, before any
"outputs match" claim or a clean acceptance measurement. Then evaluate the pivot options on the
real platform: retrieval-style (`ngram`) sibling drafts, and KV-sharing-only via ScaleSim's
hierarchical cache. Engine work that still pays: CUDA graphs for the verify path and not padding
draft-less requests into verify chains (serve the donor on a plain server, open decision 2); the
n-gram run shows the receivers' forwards can be cut by 30%, so making a verify forward cost what a
decode forward costs is what turns that into wall time. Measurement: one container per comparison
(`modal run --detach scripts/modal_run.py --run-id <id> --policy prefix,ngram` runs both policies
in one container with replicates).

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
3. Instrument accepted tokens per forward (counted) and confirm the numbers agree with Track A's
   oracle simulation on the same logs: done for the n-gram policy (live 30% fewer request-forwards
   against the oracle's 27-34%); the prefix policy's 14% sits below its oracle because
   nondeterminism breaks the donor's prefix earlier than the oracle's offline logs do.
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
  measured in the same suite (`plain_seq_rep` for identical settings, `plain_seq_c4` for a
  different batch composition). Timings: same container, with the replicate's spread as the
  error bar.
- **Report the two populations separately** (identical-input agents vs changed-input agents).
  Exact caching already handles the first; "sub-linear in interventions" rests on the second.

## Risks, in order of likelihood

1. **Not enough token overlap** for changed-input agents. Track A gates everything. *Measured on
   the toy world: 0.08-0.34 accepted drafts per forward, i.e. the risk materialised; see above.*
2. **Nondeterministic greedy decoding** on SGLang `0.5.2rc1` (batch-composition-dependent
   numerics). Blocks exact-equality claims and erodes draft acceptance.
3. **Batching**: SGLang runs a whole decode batch in one forward mode; requests without drafts
   are padded into the verify batch (measured cost 714 vs 842 tok/s in one container, nil in
   another; a same-container A/B is pending) or must be split out. The donor branch gains nothing
   from drafts, so the receivers' 15-19% speed-up dilutes to 12.5% end to end.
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
   Update 2026-11-06 (docs/oasis_rumour_and_determinism.md): on Michelle's stack (SGLang 0.5.10,
   deterministic triton) the remaining non-reproducibility was decoded KV reused as a radix-cache
   prefix; keeping generated tokens out of the cache (`MW_SGL_NO_OUTPUT_INSERT=1` via her
   sglang_hooks) gives exact sequential-vs-concurrent agreement at no cost, and 0.5.23 alone does
   not fix it. For our fork the choice stands, but the target is now 0.5.10+ with that hook, not
   a bare release.
