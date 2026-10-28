# Engine provenance: `engine/kvflow`

`engine/kvflow` is a vendored copy of **PanZaifeng/KVFlow**, the public code for
*KVFlow* (NeurIPS'25) and *ScaleSim* (arXiv 2601.21473), which is itself a fork of SGLang.

| Item | Value |
| --- | --- |
| Upstream repository | <https://github.com/PanZaifeng/KVFlow> |
| Upstream commit vendored | `7ef897eaedc16626a281ccfe0d453fae80251e8f` ("Update README", branch `main`) |
| SGLang base version | `0.5.2rc1` (`python/sglang/version.py`; the fork diff vs the `v0.5.2rc1` tag touches 41 files) |
| Vendored on | 2026-10-27, plain copy of all tracked files (upstream `.git` dropped) |
| License | Apache-2.0 (`engine/kvflow/LICENSE`, unchanged) |

We vendor instead of using a submodule because Track B edits the engine in place and the
upstream repository has two commits with no sign of frequent updates. `git subtree` was not
available on the machine that made the initial commit; the recipe below works without it.

## Local modifications (keep this list current)

All edits are marked with a `# [iaserve]` comment so they can be found with
`grep -rn "\[iaserve\]" engine/kvflow/python`.

New files (dependency-light, unit tested on CPU from `tests/`):

- `python/sglang/srt/speculative/sibling_chain.py`: linear-chain verify tensors + a pure-Python
  mirror of the greedy acceptance kernel.
- `python/sglang/srt/speculative/sibling_registry.py`: `(branch, agent, step)` draft registry,
  lineage, and the `prefix` / `position` / `ngram` proposal policies.
- `python/sglang/srt/speculative/sibling_worker.py`: `SiblingDraftWorker`, the SIBLING
  speculative worker (target-only verification, no draft model).

Edited files:

- `speculative/spec_info.py`: `SpeculativeAlgorithm.SIBLING`, `is_sibling()`, `from_string`.
- `server_args.py`: `--speculative-algorithm SIBLING`, `--sibling-draft-policy`, SIBLING
  normalisation (topk 1, `num_draft_tokens = num_steps + 1`, overlap scheduler off, CUDA graphs
  off for now, no draft model path).
- `managers/scheduler.py`: construct `SiblingDraftWorker`; guard the three
  `draft_worker.model_runner` dereferences to EAGLE only; `/v1/branches` control message
  (`handle_update_branch_lineage`); `sibling_stats` in `get_internal_state`; pass
  `branch_id` / `sim_step` into `Req`; make `HandleReq` (the `/v1/update` handler) tolerate
  servers without LoRA / hierarchical cache instead of raising inside its `try`.
- `managers/schedule_batch.py`: `prepare_for_decode` returns early for SIBLING like EAGLE;
  `Req.branch_id`, `Req.sim_step`.
- `managers/io_struct.py`: `branch_id` / `sim_step` on `GenerateReqInput` and
  `TokenizedGenerateReqInput`; `UpdateBranchLineageReq`.
- `managers/tokenizer_manager.py`: pass-through of the new fields; `update_branch_lineage`.
- `entrypoints/http_server.py`: `POST /v1/branches`.
- `entrypoints/openai/protocol.py`, `serving_chat.py`, `serving_completions.py`: the new fields
  on the OpenAI-compatible request bodies.

## Syncing with upstream later

```bash
scripts/sync_upstream.sh            # fetches upstream, shows the diff since the pinned commit
scripts/sync_upstream.sh --apply    # applies it to engine/kvflow with `git apply --3way`
```

After applying, update the commit hash in the table above and re-run `pytest`.
