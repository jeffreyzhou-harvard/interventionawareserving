# Intervention-aware serving for branched LLM agent simulations

CS2430 project (Michelle Liu, Jeffrey Zhou, Maher Harp). When an agent simulation is run once
per intervention, sibling worlds repeat most of each other's decoding. This repo builds a serving
runtime that uses one branch's committed tokens as **draft tokens** for its sibling, verifies
them with the target model so outputs stay identical to independent greedy decoding, and
schedules branches so that drafts exist when they help. It is built on the
[KVFlow/ScaleSim](https://github.com/PanZaifeng/KVFlow) fork of SGLang.

Read first: [docs/plan.md](docs/plan.md) (status, tracks, decision rule, evaluation protocol),
then [docs/engine_notes.md](docs/engine_notes.md) (how the engine is wired, what ScaleSim really
ships, caveats). The original proposal is [docs/proposal.md](docs/proposal.md).

## Layout

```
engine/kvflow/        vendored KVFlow/ScaleSim SGLang fork (+ our SIBLING speculative algorithm)
engine/UPSTREAM.md    provenance, list of local modifications, sync recipe
iaserve/              our Python package (pure Python; no GPU needed)
  ids.py              request tags: agent_id, branch_id, sim_step
  overlap/            Track A: JSONL schema, overlap metrics, oracle chain simulation, analysis CLI;
                      branch_overlap.py: per-step pairwise prompt/output overlap (toy world and OASIS)
  sim/                Track C: tagged OpenAI-compatible client, deterministic feed world, branch runner
  sched/              Track C: scheduling policy; re-export of the engine's draft registry
  bench/              identical-workload comparison harness with output-equality check
bench/oasis_steptime/ OASIS step-time harness (plans, orchestrate.py, proxy, analyze.py, crossover.py,
                      sglang_hooks); see its README
configs/server/       launch configs: plain, SIBLING, ScaleSim hierarchical cache, paper setup
scripts/              setup_env.sh, launch_server.sh, track_a_demo.sh, sync_upstream.sh;
                      modal_run.py (toy world) and modal_oasis.py (OASIS harness) on Modal
tests/                unit tests (CPU; torch only needed for the chain-builder tests)
docs/                 plan, engine notes, proposal, experiment write-ups, midterm report drafts
docs/figures/         report figures and the scripts that make them (from runs/modal/*)
```

## Quickstart

CPU only (laptop): run the unit tests.

```bash
scripts/setup_env.sh --cpu-only && source .venv/bin/activate
pytest
```

GPU box (24 GB is enough for Qwen2.5-1.5B): install the engine, launch a server, run two
branches, analyse overlap.

```bash
scripts/setup_env.sh && source .venv/bin/activate
scripts/launch_server.sh configs/server/dev_qwen2.5-1.5b.yaml          # terminal 1
scripts/track_a_demo.sh 30 4                                           # terminal 2
```

Sibling-branch speculative decoding (Track B bring-up):

```bash
scripts/launch_server.sh configs/server/dev_sibling_qwen2.5-1.5b.yaml  # terminal 1
python -m iaserve.sim.run_branches --model Qwen/Qwen2.5-1.5B-Instruct \
    --branches baseline,warning_label --mode step-donor-first --push-lineage --out runs/sibling
```

`--push-lineage` tells the engine that branch 1 drafts from branch 0 (`POST /v1/branches`).
`summary.json` then contains `sibling_stats_delta` with accepted drafts per verify forward for
that run, and `output_equality_vs_branch_0` for a first look at the hypothesis.

No GPU at hand: run the same thing on [Modal](https://modal.com) (`pip install modal && modal
setup` once). The image is the official SGLang release image for the fork's upstream version;
the vendored engine is mounted over it, so engine edits need no rebuild.

```bash
modal run scripts/modal_run.py --smoke        # pull the image, import the engine, parse the configs
modal run scripts/modal_run.py                # plain + SIBLING phases, Track A analysis, equality report
modal run scripts/modal_run.py --agents 10 --steps 2 --phases plain
modal run --detach scripts/modal_run.py --run-id suite7 --policy prefix,ngram   # both draft policies, one container
IASERVE_MODAL_GPU=A100-40GB modal run scripts/modal_run.py --num-steps 8 --policy ngram
```

Results are copied back to `runs/modal/<run_id>/` (`suite.json` is the cross-run report; see the
docstring of `scripts/modal_run.py` for the phases and runs). Use `--detach`: a killed local client
otherwise stops the remote app. Re-running with the same `--run-id` resumes a suite. Compare timings
within one suite only; the same run differs by up to 19% between L4 containers.

## How the pieces fit

1. Every agent call carries `agent_id`, `branch_id`, `sim_step` (`iaserve.ids.make_tags`). Stock
   servers ignore them; the fork uses `agent_id` for ScaleSim's KV priorities and all three for
   SIBLING.
2. In SIBLING mode the engine registers each finished request's tokens under
   `(branch, agent, step)`. A sibling branch's request for the same `(agent, step)` gets up to
   `speculative_num_steps` drafts from the donor's record, verified in one `TARGET_VERIFY`
   forward using EAGLE's unchanged verify kernel. No draft model is loaded.
3. The runner orders branches so drafts exist (`step-donor-first`), logs everything, and the
   analysis CLI replays the exact acceptance rule offline to predict savings before/without the
   engine.

## Status

- Engine: SIBLING runs end to end on a GPU (Modal L4, `scripts/modal_run.py`) with both draft
  policies. Prefix drafts: 91% accepted but only 14% fewer request-forwards. N-gram drafts: 63%
  accepted, 30% fewer request-forwards, 12.5% less wall time than the same server without drafts.
  CUDA graphs stay disabled for SIBLING until `CudaGraphRunner` learns to capture verify batches
  for it. Two fork crashes were fixed on the way (`engine/UPSTREAM.md`).
- Greedy decoding is **not reproducible** on this engine version: 89-93% of 96-token outputs
  differ between runs of the same workload (batch composition changes bf16 numerics). SIBLING
  sits inside that noise floor; exact-equality claims need deterministic inference first.
- Track A on the toy world (three replicates) triggers the pre-registered pivot: changed-input
  agents accept 0.08-0.34 prefix drafts per forward (threshold 3). The n-gram proposer's oracle
  (27-34% fewer forwards) is confirmed by the live run above. Details and the comparison tables:
  `docs/plan.md`.
- Scheduler policy exists as pure functions; the runner implements donor-first ordering only.
- ScaleSim's own experiment scripts are not in the public repo; see `docs/upstream_request.md`.
