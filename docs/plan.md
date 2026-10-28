# Working plan

Last updated 2026-10-27 (initial commit). The proposal is in [proposal.md](proposal.md); the
engine reading that this plan relies on is in [engine_notes.md](engine_notes.md).

## Where we are

Verdict from reading the ScaleSim/KVFlow fork: **viable; the engine risk is bounded, the
hypothesis risk is not.** EAGLE's draft and verify are cleanly separated, so a draft-model-free
"SIBLING" algorithm that verifies a sibling branch's committed tokens is a contained change. That
change now exists as a skeleton (`engine/kvflow/.../speculative/sibling_*.py`), importable and
CPU-tested, but **not yet run on a GPU**. Whether sibling branches overlap enough for it to pay
off is the question only Track A can answer.

## The next-steps checklist, mapped to the repo

| Step | Status | Where |
| --- | --- | --- |
| Set up ScaleSim: clone the full repository and run its modified SGLang backend | vendored at `engine/kvflow` (`engine/UPSTREAM.md`); `scripts/setup_env.sh`, `scripts/launch_server.sh`; **not yet launched on a GPU** | engine/, scripts/, configs/server/ |
| Connect a simulator, including the agent timing metadata ScaleSim needs | tagged client (`agent_id`, `branch_id`, `sim_step`), `/v1/update` push (`--push-timesteps`), toy feed world as the stand-in simulator | `iaserve/sim/` |
| Run one baseline world and three intervention worlds, controlled model and initial conditions | runner supports N branches, seeds, greedy, three modes; 2 interventions implemented (`warning_label`, `remove_post`), add a third once the platform is chosen | `iaserve/sim/run_branches.py`, `iaserve/sim/world.py` |
| Record prompts, outputs, runtime, GPU memory for every branch | JSONL per branch + `summary.json` + nvidia-smi monitor | `iaserve/overlap/schema.py`, `iaserve/sim/gpu_monitor.py` |
| Measure reuse beyond exact caching: accepted draft tokens, how fast overlap disappears | overlap metrics + oracle chain simulation per `(agent, step)`, split by identical vs changed input, per step | `iaserve/overlap/metrics.py`, `analyze.py` |
| Implement cross-branch drafting and verification using only drafts already available | SIBLING worker + registry + `/v1/branches` lineage | `engine/kvflow/python/sglang/srt/speculative/sibling_*.py` |
| Add the scheduler deciding when branches generate, reuse drafts, or briefly wait | pure policy (`decide`, `schedule_tick`, `plan_order`) + `step-donor-first` mode in the runner; not yet driven by live server stats | `iaserve/sched/policy.py` |
| Compare batching, ScaleSim, ScaleSim + exact caching, and ours on identical workloads/hardware | harness skeleton with client-side baselines and output-equality check; server-side configs | `iaserve/bench/compare.py`, `configs/server/` |
| Verify matching outputs and world states; report completion time, GPU-seconds, memory | equality report + GPU summary in the harness; world-state equality = identical outputs since the world is deterministic | `iaserve/bench/compare.py` |
| Ask ScaleSim's authors for the experiment scripts and configs | draft written, not sent | `docs/upstream_request.md` |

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
2. **Greedy equivalence before anything else**: same prompts on the plain server and the SIBLING
   server, with and without lineage set, assert identical text and that `sibling_stats` shows
   accepted tokens only when lineage is set. Model the test on `test/srt/test_eagle_infer_a.py`.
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
  peak GPU memory, accepted tokens per target forward, and a hard check that every branch's
  output equals independent greedy decoding (`compare.json` → `identical: true`).
- **Report the two populations separately** (identical-input agents vs changed-input agents).
  Exact caching already handles the first; "sub-linear in interventions" rests on the second.

## Risks, in order of likelihood

1. **Not enough token overlap** for changed-input agents. Track A gates everything.
2. **Batching**: SGLang runs a whole decode batch in one forward mode; requests without drafts
   must be padded into the verify batch or split out. The fork gives no help here.
3. **Engineering drag**: SGLang `0.5.2rc1` pins, LoRA-per-agent assumptions in ScaleSim's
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
