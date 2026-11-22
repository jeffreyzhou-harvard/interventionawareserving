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

## Not done / next

- **Schedule-aware eviction.** LRU evicts the agents served earliest in a step. Those are the ones needed earliest in the next step, the worst case for a cyclic schedule. With the schedule known, evicting the agent whose next call is furthest away (Belady) is possible. The hints already carry the information. This is a change to `HiRadixCache.evict`'s priority, not to prefetch.
- **Collusion workload.** It runs on vLLM 0.8.5, where the same idea would go into vLLM's KV offloading connector. The harness side (activation known from the keyed RNG) carries over.
- **TP > 1.**
- **Newer SGLang.** On 0.5.21+, `disable_finished_insert` is gone, so same-work may break regardless of this module.
