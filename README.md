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
  overlap/            Track A: JSONL schema, overlap metrics, oracle chain simulation, analysis CLI
  sim/                Track C: tagged OpenAI-compatible client, deterministic feed world, branch runner
  sched/              Track C: scheduling policy; re-export of the engine's draft registry
  bench/              identical-workload comparison harness with output-equality check
configs/server/       launch configs: plain, SIBLING, ScaleSim hierarchical cache, paper setup
scripts/              setup_env.sh, launch_server.sh, track_a_demo.sh, sync_upstream.sh
tests/                unit tests (CPU; torch only needed for the chain-builder tests)
docs/                 plan, engine notes, proposal, draft email to the ScaleSim authors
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
`summary.json` then contains `sibling_stats_after` with accepted drafts per verify forward, and
`output_equality_vs_branch_0` for a first look at the hypothesis.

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

- Engine: SIBLING skeleton imports and is unit tested on CPU; **not yet run on a GPU**. CUDA
  graphs are disabled for SIBLING until `CudaGraphRunner` learns to capture verify batches for it.
- Track A tooling complete for the toy world; the real simulator is an open decision.
- Scheduler policy exists as pure functions; the runner implements donor-first ordering only.
- ScaleSim's own experiment scripts are not in the public repo; see `docs/upstream_request.md`.
