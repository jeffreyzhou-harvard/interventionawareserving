# Adversarial systems review (2026-11-27)

Scope: the branch scheduler, the SGLang hooks, eviction and prefetch, and the claims in `docs/adaptive_scheduler.md`.
I read the code in `~/ias-sched-evict` (uncommitted state), SGLang 0.5.10.post1 from `~/envs/mw-smallville` on
Cannon, `outputs/w250_full_seq/analysis_full`, and the pilot run directory (job 63714890). I changed nothing and
submitted no jobs. **V** means I checked it in data or code. **U** means it is inference.

## 1. Methodology

| Claim | Verdict |
|---|---|
| Pilot: agent dispatch takes 0.69× of seq's time, fcfs 0.83× | The arithmetic holds (V: 5,404 / 7,859 = 0.688; 6,508 / 7,859 = 0.828). The comparison does not carry over to the A100 target, for the reasons below. |
| all_agent matches the A100 reference exactly | V, and stronger than the doc says: all 2,640 messages and **all logprobs** equal seq's, including step 16, which prompt identity cannot cover. |
| "fcfs started on agent's leftover cache" | Probably wrong. The flush returned 200 at fcfs start (phases.jsonl), and `HiRadixCache.reset()` clears the host pool too (V, code). |
| Dispatch released only step 8 in two batches | V, understated. Steps 8, 14 and 16 were each split, the small batch being one branch's calls (38, 34 and 39). Server arrival order matched dispatch rank except 252, 78 and 208 inverted pairs in three batches. |
| 30% hit against 68% "already computed by another branch" | The 68% counts sharing with any of the 250 other branches, on any GPU, in either time order. The reachable ceiling (infinite cache) is **72.5–73.7% per GPU** and 74.5% with all four GPUs pooled (V, chains.pkl). The simulator's K=63 result (64.2%) is already within about 8 points of it. |
| "57% of request time is decode" | V as a latency split, but misleading as a GPU-time split. Median call: 3.4k-token prompt, 22 output tokens, 18.5 s of "decode". `decode_s` = finish − prefill_finished includes stalls behind other requests' prefill chunks (mixed chunk is off). The GPU-side signal is the **decode-only tail after a step's last prefill: 26% of branch-step time**, about 8 s per branch-step (V). |

**Confounds.**
1. **Wrong regime.** On the MIG slice the pool binds even for one branch: seq's per-step hit is 1–12%, against 30% on the A100. On the calibrated A100 cache the simulator predicts that agent-major arrival adds only **2.6 hit points and about 1.5% makespan** over branch-order arrival at K=63 (64.2% vs 61.6%; 4.35–4.42 h vs 4.42–4.49 h) (V, sched_sweep_v1.json). The pilot's headline mechanism is a small-cache effect.
2. **Strawman baseline.** Sequential-with-flush throws away reuse that costs nothing to keep: sequential without a flush already reaches 34.8% hit in simulation. The natural systems baseline is "submit every branch to stock SGLang at once" (all_fcfs). Neither is planned for the A100.
3. **The time model is extrapolated.** It is fit on K=1 steps. Its "held-out" checks are other shards of the same run, so they test nothing about concurrency. Its max-completion term charges about 0.48 s per step (2.3 ms × ~210 tokens) against the measured ~8 s tail, so the tail is loaded onto the token coefficients. That is why cached tokens appear to cost 54% as much as computed ones. Component attributions ("hit → time") are therefore unreliable, and the K=63 prediction is probably pessimistic, as the pilot suggests.
4. **"The GPU is saturated (SM active 89%)"** does not hold. Over the full run, tensor-pipe activity is 24% (median 28%), DRAM 17%, occupancy 16%, and the KV pool is 33% used on average (V, telemetry_5s.csv). There is batching headroom.
5. **Remaining confounds.** One repeat. A fixed item order on one long-lived server. 8 branches, not 63. The excluded start-up cost is paid 63 times serially by seq but once by a concurrent run (about 15 s per branch on A100), so excluding it slightly understates the concurrent gain.

## 2. Correctness bugs

1. **Staleness defeats schedule-aware eviction under lockstep** (V, code; magnitude U). `mw_prefetch.py:548-563`: `t_last` is refreshed only on hints and arrivals (`on_hint`, `on_enqueue`), not on finishes. `_direct` tests `_stale` *before* the queued-call check. With agent dispatch, every call of a step arrives in the first ~30 s, while a 63-branch A100 step should last about 15–30 min (U, estimate). Once 900 s pass with no new arrival, every sim looks stale and every node gets priority `(0, LRU)`. Queued requests' prefixes then lose their protection, which repeats the v1 failure mode. Fix: refresh `t_last` in `on_finish`, or check `waiting` first.
2. **The proxy keys expectations by step only** (`proxy.py:220-233`). This is fine for `groups: "all"`. Two groups at the same step would supersede each other. Low risk.
3. **`wait_at(bs, s+1)` has no timeout** (`orchestrate.py:722`). A hung, not dead, client stalls the item forever.
4. **A new code path in the full run.** `cuda-graph-max-bs 64`: every validated run decoded at ≤64 (pilot: 7–9 running). At 63 branches the decode batches will exceed 64 and run eagerly. Batch-invariant kernels should make that bit-exact, but it is untested (U).
5. **Data note.** 286 calls end with `finish_reason: "abort"` despite status 200. Agent 147 at step 7 aborts in 248 of 251 branches, with 7 tool calls (V). The cause is unverified and probably the tool parser. It is deterministic, but the paper should mention it.

## 3. Determinism: HiCache load-back

**Most likely mechanism (U, but every element below is V from code or data): a stream race between the stock
load-back and the overlap scheduler, widened by our own hook.**

- **The load waits only on the scheduler stream.** `HiCacheController.start_loading` (`cache_controller.py:740-760`) makes the load stream wait only on an event recorded on the *current* stream. In the scheduler thread that stream is `schedule_stream` (`scheduler.py:1299`). The forward stream waits on the schedule stream, never the reverse (`:2681`). So an H2D load can run while batch N is still executing.
- **Our hook frees a slot the in-flight batch still writes.** Under overlap, batch N is prepared before N−1's results are processed, and `kv_committed_len` already counts batch N's slot (`schedule_batch.py:2121`). With `MW_SGL_NO_OUTPUT_INSERT`, `cache_finished_req` frees every output slot (`radix_cache.py:499-505`), including the one batch N is writing for that request's extra overlap step. `load_back` can allocate that slot (`hiradix_cache.py:880-930`). If batch N's KV write lands after the H2D copy, one token's KV is corrupted in some layers. Every later device reuse then reads the same bad copy.
- **This fits the observations.**
  - The differences are small, and identical across the 4 reusers.
  - 3 of 7 load-backs differed, 4 were exact.
  - **seq had 118 host-hit calls (47 of them ≥1k tokens), all bit-exact against the A100.** One branch at a time rarely overlaps a load with other requests finishing.
  - all_agent had only 7 small host hits (738 tokens), so its exactness says nothing about HiCache.
- **Our own prefetcher already guards against this.** It makes its copy stream wait on `forward_stream` "because freed slots may still be read" (`mw_prefetch.py:721-764`). The stock path has no such wait.

**Cheap tests.**
1. Patch `start_loading` in the hook so the load stream waits on `scheduler.forward_stream`, the same 5 lines `_streams()` uses. Rerun all_fcfs for steps 7–8 on one MIG slice (~15 min) and compare against the 312 reference calls.
2. Add a detector at `loading_check` ack: `torch.equal` the device and host KV per layer for the loaded slots, and log any slot that was freed within the previous two batches.
3. As a fallback A/B, use `--disable-overlap-schedule`.

## 4. Optimizations not yet tried

Ranked by expected makespan gain on the 4×A100 run, measured against the planned K=63 agent-dispatch run.

| # | Change | Evidence | Gain | Effort | Bit-exact |
|---|---|---|---|---|---|
| 1 | **Memoize identical calls** in the proxy: single-flight cache keyed on the request body minus `rid`; record `memo_of` | 36.6% of calls on the same GPU have a byte-identical prompt (92.7% at step 7, 1.3% at step 16). Seeds are keyed on `[7,"crn"]`, so in the pilot 100 of 100 identical-prompt groups had the same seed and output (V). Per GPU this is 24–26% of prompt tokens and **34–37% of decode tokens** (V). The time model prices the prompt part alone at 0.8–0.9 h/GPU | **~15–25%** (U) | Small | Yes, given determinism; it also removes those calls' load-backs |
| 2 | Disable HiCache, or fix the race above | Simulator: GPU-only and pool+host give the same K=63 agent makespan (4.35–4.42 h) | ~0, with a small saving in write-through PCIe and CPU (U) | Trivial | Fixes a known break |
| 3 | `cuda-graph-max-bs` 160–256 | Decode is ≥26% of time. Batches above 64 run eagerly | 1–4% (U) | Trivial | Expected; replay test needed |
| 4 | `chunked-prefill-size` 8192 | Tensor-pipe activity 24%. The unified deterministic kernel tiles KV from position 0, so it is prefix-split invariant (V, code). 1 of the 200 "harmless" cases is unexplained | 0–5% (U) | Trivial | Expected; verify |
| 5 | Schedule-aware eviction + prefetch | Ceiling gap 64.2% → 72.5% is worth ≤0.24 h/GPU under the time model (~5%). The simulator says capacity hardly matters at K=63 under agent order. Carries the staleness bug and adds load-backs | ≤5% | Done, buggy | At risk until §3 is fixed |
| 6 | Route branches to GPUs by shared prefix, or share KV across GPUs | Pooled ceiling 74.5% vs 72.5–73.7% per GPU (V) | ≤1% | Medium | Yes |
| 7 | Pipelined release in place of lockstep; overlap client CPU; output caps | Measured idle time is 6% in seq, mostly start-up. Under concurrency a step costs about one shared tail. Max output is 411 tokens, so a cap would truncate nothing | <1–2% | Small–medium | Yes; a cap below 411 tokens would change outputs |
| — | **Do not** enable mixed chunked prefill | Our own finding: decode-written and prefill-written KV differ, so mixing would make outputs depend on the schedule | — | — | Breaks it |

**Faster, but the outputs would no longer match the A100 reference** (still deterministic run to run):
- **H100 with deterministic fa3.** On A100 only triton keeps the radix cache in deterministic mode (`server_args.py:159-161`). Probably the largest single gain, given 24% tensor utilisation.
- **fp8 KV.** Doubles the pool and halves decode KV reads (147 KB per token today).
- **Tuning `SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE`.**
- **Speculative decoding.** Sampling at T=0.7 consumes the RNG differently, and per memory it drops logprobs.
- **Prompt re-layout.** Prompts already diverge at the first differing memory entry, so the gain is unclear.

## 5. Short list

**Three changes before the full A100 run:**
1. Run without HiCache, or with the stream fix and test 1 from §3 passed. Leave `mw-evict`/`mw-prefetch` out of the headline run until the staleness fix is in and their load-backs are proven exact.
2. Add proxy memoization of identical calls (#1). It is the largest bit-exact lever, and it touches only the harness.
3. Set `cuda-graph-max-bs` to 256 and run a determinism replay at more than 64 concurrent decodes before the run. On the ablation node, add the two fair baselines: all-branches stock FCFS, and sequential without a flush.

**Three claims to keep out of the paper for now:**
1. "Agent-major dispatch with all branches together is 31% faster." This is MIG-only, against a flushed baseline, from one repeat. On the A100 the simulator gives agent order about 1.5% over plain concurrency.
2. "57% of time is decode" and the time model's cost split (cached tokens at 54% of computed). The first is a latency attribution; the second is a collinearity artefact.
3. "HiCache host load-back is not bit-exact." The evidence points to a race in how load-back and our hook interact with overlap scheduling, not to a property of host tiering: seq's 118 load-backs were exact. Also hold back "the simulator is validated": its calibration and hold-out are in-sample with respect to concurrency.
