# Engine notes: what the KVFlow/ScaleSim fork gives us and where SIBLING plugs in

Grounded in the vendored tree (`engine/kvflow`, upstream commit `7ef897e`, SGLang `0.5.2rc1`).
Paths below are relative to `engine/kvflow/python/sglang/srt/`. Line numbers move; search by
the quoted names. Everything we changed is tagged `# [iaserve]`:

```bash
grep -rn "\[iaserve\]" engine/kvflow/python | cut -c1-120
```

## 1. How speculative decoding is wired (and why SIBLING is a bounded change)

- The scheduler picks the algorithm once: `Scheduler.__init__` reads
  `SpeculativeAlgorithm.from_string(server_args.speculative_algorithm)` (`speculative/spec_info.py`)
  and constructs **one** worker object, `self.draft_worker`. For EAGLE that is `EAGLEWorker`;
  for SIBLING it is now `SiblingDraftWorker` (`speculative/sibling_worker.py`).
- `Scheduler.run_batch` has a single call into it:
  `self.draft_worker.forward_batch_speculative_generation(batch)` returning
  `(logits_output, next_token_ids, bid, num_accepted_tokens, can_run_cuda_graph)`.
- EAGLE's `draft()` and `verify()` are decoupled. `draft()` runs the draft model and returns an
  `EagleVerifyInput` (`speculative/eagle_utils.py`): plain tensors `draft_token`, `custom_mask`,
  `positions`, `retrive_index`, `retrive_next_token`, `retrive_next_sibling`, plus `spec_steps`,
  `topk`, `draft_token_num`. `verify()` consumes it: `prepare_for_verify` allocates
  `bs * draft_token_num` KV slots, one `TARGET_VERIFY` forward of the target with
  `skip_sample=True`, then `EagleVerifyInput.verify` runs `verify_tree_greedy` (sgl-kernel),
  appends the committed tokens to `req.output_ids`, calls `req.check_finished()`, frees the
  rejected slots and advances `batch.seq_lens`. Nothing in `verify()` needs the draft model.
- Other places that branch on the algorithm, all checked:
  - `ScheduleBatch.prepare_for_decode` returns early for EAGLE (now also SIBLING), because the
    verify path allocates its own slots.
  - `Scheduler.decode_mem_cache_buf_multiplier` = `num_draft_tokens + topk * num_steps` for any
    non-NONE algorithm (fine with `topk = 1`).
  - `ModelRunner` reserves `max_num_reqs * speculative_num_draft_tokens` extra KV slots and adds
    `speculative_num_draft_tokens` to the max context length.
  - Attention backends (`triton`, `flashinfer`, `fa3`) read `speculative_num_draft_tokens` /
    `speculative_num_steps` / `speculative_eagle_topk` from server args, unconditionally, and
    handle `is_target_verify()` using `spec_info.custom_mask` and `spec_info.positions`.
  - `CudaGraphRunner` captures `TARGET_VERIFY` graphs **only** when `spec_algorithm.is_eagle()`.
    That is why `ServerArgs` forces `disable_cuda_graph` for SIBLING for now (otherwise a
    DECODE graph could be replayed for a verify batch).
  - Three places dereference `draft_worker.model_runner` (two in PD disaggregation setup, one in
    `flush_cache`); they are now guarded with `is_eagle()`.
  - `process_batch_result_decode` appends `next_token_id` to `req.output_ids` only when the
    algorithm is NONE; with speculation the worker does it. Overlap scheduling is disabled for
    any speculative algorithm, so prefill tokens are in `req.output_ids` before the first decode.

### Verify tensor layout for a linear chain (`topk == 1`)

Confirmed against `sgl-kernel/csrc/speculative/eagle_utils.cu` (`build_tree_efficient`,
`VerifyTreeGreedy`) and `build_eagle_tree.py`'s test. For request `b` with context length `L_b`
and chain length `N = num_steps + 1`:

| tensor | value |
| --- | --- |
| `draft_token[b*N + i]` | `i == 0`: last committed token (root); `i >= 1`: draft `d_i`; pad after the last real draft |
| `positions[b*N + i]` | `L_b + i` |
| `retrive_index[b, i]` | `b*N + i` |
| `retrive_next_token[b, i]` | `i + 1` while `i < m_b` (number of real drafts), else `-1` |
| `retrive_next_sibling[b, i]` | `-1` |
| `custom_mask` | per request `N` rows of length `L_b + N`: `[True]*L_b + [j <= i]`, requests back to back |

`VerifyTreeGreedy` walks from the root: a draft at node `i` is accepted iff it equals
`target_predict` at the previously accepted node; the committed tokens are the target
predictions at every accepted node (accepted drafts, then one bonus token). The pure-Python
mirror `verify_linear_chain_greedy_reference` and the builder are unit tested on CPU
(`tests/test_sibling_chain.py`).

## 2. What SIBLING adds

- `SpeculativeAlgorithm.SIBLING`, `--speculative-algorithm SIBLING`,
  `--speculative-num-steps K` (default 5), `--sibling-draft-policy prefix|position|ngram`.
- `SiblingDraftWorker`: prefill = plain target forward; decode = build the chain from
  `req.output_ids[-1]` (root) and `BranchDraftRegistry.propose_for_req` (drafts), then
  `EagleVerifyInput.verify` unchanged. Requests without drafts verify a 1-token chain, i.e. plain
  decoding plus unused slots. `batch.spec_info` is `None` between steps.
- `BranchDraftRegistry` (`speculative/sibling_registry.py`): finished requests are registered
  under `(branch_id, agent_id, sim_step)` with their token ids; lineage `branch -> donor` is set
  with `POST /v1/branches {"lineage": {"1": "0"}, "reset": false}`. Policies: `prefix` (propose
  only while the receiver still matches the donor), `position`, `ngram` (re-sync on the last
  4/3/2 tokens).
- Request tags: `agent_id` (ScaleSim's field), plus new `branch_id` and `sim_step` on the OpenAI
  chat/completions bodies and the native `/generate` body. `iaserve.ids.make_tags` builds them.
- Instrumentation: `sibling_stats` and `sibling_registry` in `/get_server_info` →
  `internal_states` (accepted drafts per verify forward, draft acceptance rate, registry hits);
  periodic log line every `SIBLING_LOG_INTERVAL` forwards (default 200); per-request
  `req.sibling_drafted` / `req.sibling_accepted`.

Not done yet (Track B backlog, in order): greedy-equivalence test on a GPU; CUDA graph capture
for SIBLING; a smarter "draft-less requests" policy (today they ride in the verify batch);
non-greedy sampling story; DP attention / PD disaggregation.

## 3. The ScaleSim pieces and their actual state in the release

- **Per-request `agent_id`** flows OpenAI protocol → `GenerateReqInput` →
  `TokenizedGenerateReqInput` → `Req.agent_id`. The scheduler records
  `self.activate_agent` per timestep and, when `enable_lora`, maps an agent to adapter
  `f"lora{agent_id}"` (`get_num_allocatable_reqs`, `DispatchLoadTasks`).
- **`AgentManager`** (`managers/agent_manager.py`) holds the latest `/v1/update` payload:
  `agent_data = {agent_id: steps_until_next_invocation}` and
  `timestep_data = {step: [agent_ids]}`. Hold priority of a radix node = min over its agents.
- **Radix cache tagging**: `RadixCache._update_leaf_node_priority` is called from the output
  processor whenever a request is cached; it adds `req.agent_id` to the node's `agents` dict and
  tracks `agent_to_last_nodes`.
- **Hold-priority eviction lives only in `HiRadixCache`** (`mem_cache/hiradix_cache.py`,
  `evict` → `_evict_helper(..., ignore_holding=False)` when `enable_holding`). In the released
  `RadixCache`, `TreeNode.__lt__` returns the LRU comparison on its first line and the priority
  code below it is dead, so a plain radix cache is LRU. To exercise ScaleSim's KV behaviour use
  `enable_hierarchical_cache: true` (see `configs/server/dev_scalesim_hicache_qwen2.5-1.5b.yaml`).
- **Prefetch** (`DispatchLoadTasks`, `_prefetch_kvcache`, `load_back`) needs both the
  hierarchical cache and LoRA (`self.lora_manager.memory_pool.update_lora_priority()` is the
  first statement), and it calls `int(agent_id)`, so agent ids must be integer-like strings when
  prefetch is on.
- **Control channel**: `POST /v1/update` → `TokenizerManager.update_agent_timestep` → a second
  ZMQ socket (`scheduler_control_ipc_name`) → `Scheduler.HandleReq`, which refreshes leaf
  priorities and resets per-timestep counters. Our `/v1/branches` uses the same path.
- **SScheduler** (`engine/kvflow/SScheduler`): the frontend "PFEngine" layer. Timestep managers
  compute each agent's next invocation; `Scheduler.send_result` posts to a hardcoded
  `http://localhost:8001/v1/update`. `SScheduler/llm/llm.py` is an OpenAI-compatible client with
  Ray actors; it does **not** currently send `agent_id` (the kwarg is commented out).
- **Benchmarks**: nothing ScaleSim-specific ships in `benchmark/`; `benchmark/generative_agents`
  is upstream SGLang's trace replay. Hence `docs/upstream_request.md`.

## 4. Caveats found while reading (engineering drag)

1. Pinned to SGLang `0.5.2rc1`: `torch==2.8.0`, `sgl-kernel==0.3.8`, `flashinfer_python==0.3.0`.
2. With `enable_holding` on, a request **without** `agent_id` puts `None` into a node's agents
   and `AgentManager.get_agent_hold_priority(None)` raises during eviction. Always tag requests
   when holding is enabled (the runner does).
3. `HandleReq` and `DispatchLoadTasks` assumed LoRA and HiRadix; without them they raised inside
   a `try` and silently skipped the per-timestep bookkeeping. Guarded now.
4. `GenerateReqInput.__getitem__` forwards `agent_id` un-indexed for batched requests (upstream
   behaviour); we index `branch_id` / `sim_step` but send one request per call anyway.
5. Port 8001 is hardcoded in `SScheduler.Scheduler.send_result`; the engine's own default port
   is 30000 unless a config sets it.
6. The fork deleted `docs/` from upstream SGLang; the SGLang docs for `0.5.2` still apply.
7. The speculative test templates upstream are `test/srt/test_eagle_infer_a.py` / `_b.py`; the
   SIBLING greedy-equivalence test should follow their structure (launch server, compare with a
   non-speculative server on the same prompts, assert identical text).
