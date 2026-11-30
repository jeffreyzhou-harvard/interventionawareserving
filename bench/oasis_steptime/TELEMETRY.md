# Telemetry for the systems figures (w250 full runs)

What each run records, and which record answers which figure. Paths are relative to the run directory
(`MW_RUN_DIR`, e.g. `w250_full_seq/`); `s<i>` is shard i (one GPU, one server), `<blk>` the plan block (`lru`).
Clocks: `m` = CLOCK_MONOTONIC (shared by every process on the node), `wall` = Unix time; `anchors/` and
`proxy_anchor.json` pair the two. Server-side request records use wall time.

## Sources

| Level | File | Rate | Contents |
|---|---|---|---|
| Hardware | `hardware.<job>.txt`, `setup/<job>/` | once | node, CPU, NUMA layout, GPUs, topology, clocks, driver, shard→GPU/NUMA/cores map; frozen code, plans, git rev |
| GPU (coarse) | `gpu_clocks.<job>.csv` | 10 s | SM/mem clocks, power, temperature, utilisation, memory, throttle reasons |
| GPU | `telemetry/<job>/gpu_dmon.txt` | 1 s | `nvidia-smi dmon -s pucvmet`: power, temps, SM %, mem-controller %, clocks, power/thermal violation, FB, **PCIe rx/tx MB/s** |
| GPU (hardware counters) | `telemetry/<job>/dcgm.jsonl` | ~5 s | node DCGM exporter: **SM active, SM occupancy, tensor active, DRAM active, PCIe tx/rx bytes/s**, power, total energy, XID, PCIe replays |
| Server, aggregate | `telemetry/<job>/server_metrics.jsonl` | 1 s | every server's `/metrics`: KV token usage, **HiCache host tokens used**, **cached tokens by source (device/host)**, evicted tokens, **loaded-back tokens and time**, queue lengths, TTFT/ITL/queue-time sums and counts, tokenizer CPU |
| Server, aggregate (old) | `s<i>/<blk>/metrics.csv` | ~0.3 s | proxy's poll of 11 series (running/queued reqs, token usage, cache hit rate, token totals) |
| Server, per iteration | `s<i>/<blk>/sglang.log` | every forward | `Prefill batch` / `Decode batch` lines with ms timestamps: new/cached tokens, running/queued reqs, token usage, CUDA graph |
| Server, per request | `s<i>/<blk>/server_requests/*.log` | per call | rid, prompt/completion/cached tokens (**device vs host**), queue time, forward entry, prefill finished, prefill waiting/launch latency, inference time, e2e, decode throughput, logprobs |
| Server, KV events | `s<i>/<blk>/policy_hook/kv_<pid>.jsonl` | 1 s | admission results (no-room refusals), retractions, pool state; **from 2026-11-25 on, `hicache` lines: device→host backups, demotions, drops, host evictions, load-backs (tokens, time), host pool** |
| Server, scheduling | `policy_hook/policy_<pid>.jsonl`, `prefetch_<pid>.jsonl` | 1 s / per event | active scheduling policy (lpm vs FCFS fallback); per-request host tokens loaded synchronously at admission (`admit.sync_load_tokens`), device pool state |
| Proxy, per call | `s<i>/<blk>/calls/<sim>.jsonl` | per call | rid (sim, step, agent), arrival, upstream send/receive, in-flight at arrival, usage incl. cached tokens, full request and response with top-5 logprobs |
| Client, per agent step | `agent_steps/<sim>.jsonl` | per agent and step | render, platform round trips, HTTP send/headers, tools, gate wait, apply index |
| Client, per step | `steps/<sim>.jsonl` | per step | step boundaries, recsys time, table sizes, apply order, RNG draws, client CPU |
| Client loop | `loop_lag/<sim>.jsonl` | 1 s | asyncio loop lateness |
| Harness | `phases.jsonl`, `run_meta.json` | per item | branch start/end, flush results, exit codes, server start-up |
| Processes | `s<i>/cpu.jsonl` | 1 s | CPU time and RSS of every process of the shard, by role (server, proxy, client) |
| Node | `telemetry/<job>/node.jsonl` | 1 s / 10 s / 30 s | busy fraction of every core; memory; per-NUMA-node allocation counters (hit/miss/foreign); **other users' processes using CPU and the core they ran on** |

## Figures → records

- **Throughput / wall time per branch, sequential vs concurrent:** `phases.jsonl` (branch spans), `steps/` (step spans).
- **Where a step's time goes** (client render, recsys, queueing, prefill, decode, apply): `agent_steps/` + `calls/` +
  `server_requests/` joined on rid; `steps/` for recsys; `sglang.log` for forward-level timing.
- **Cache reuse** (hit rate by tier, by step and by branch): `server_requests/` `cached_tokens_details` {device, host};
  `server_metrics.jsonl` `cached_tokens_total{cache_source=…}` over time.
- **KV memory over time** (device pool, host pool, evictions, load-backs): `server_metrics.jsonl` (token_usage,
  hicache_host_used_tokens, evicted_tokens_total, load_back_tokens_total); `policy_hook/kv_*` (pool, refusals; `hicache` lines in later runs).
- **PCIe / HiCache traffic:** `dcgm.jsonl` PCIe tx (device→host: write-through backups) and rx (host→device: load-backs,
  plus inputs), `gpu_dmon.txt` at 1 s; token counts from `server_metrics.jsonl` and, in later runs, `hicache` lines.
- **GPU busy vs idle** (bubbles between steps, during client CPU work): `dcgm.jsonl` SM active / tensor active (hardware
  counters), `gpu_dmon.txt` SM % (only "a kernel was running"), `sglang.log` iteration gaps.
- **Energy per branch:** integrate `gpu_dmon.txt` power at 1 s over `phases.jsonl` spans (DCGM's
  `TOTAL_ENERGY_CONSUMPTION` is also recorded, but its first samples looked inconsistent; check it before using it).
- **Latency distributions** (TTFT, queue time, e2e): `server_requests/`, `calls/`.
- **Interference and placement evidence** (for the methods section): `hardware.<job>.txt`, `node.jsonl` (other processes,
  per-core load, NUMA misses), `gpu_clocks.<job>.csv` / `gpu_dmon.txt` (no throttling).

## Known limits

- The node runs FASRC's `dcgm-exporter` (~17% of one core, unpinned), CrowdStrike `falcon-sensor` (~7%) and
  `slurmstepd`. An exclusive node removes other users' jobs, not these; `node.jsonl` records them.
- DCGM profiling counters are read from FASRC's exporter (it holds the profiling module, so `dcgmi dmon` cannot
  watch them itself); its update interval is a few seconds, so they suit trends, not single iterations.
- Job 63508559 (sequential run) started without the 1 s sampler. It was attached about 2 h 06 min into the run
  with `srun --overlap`; files are in `telemetry/63508559/`, the first 3 minutes (longer series names) in
  `part0/`. The `hicache` hook lines are not in this run: its servers loaded the hook before the change.
  Server metrics cover the same counts in aggregate.
- No kernel-level profile (Nsight Systems). If a figure needs one, take it in a short separate run, not in timed runs.
