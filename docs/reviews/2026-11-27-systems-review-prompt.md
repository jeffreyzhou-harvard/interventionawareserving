# Adversarial review of the systems optimizations (prompt given to a Claude Code general-purpose subagent, 2026-11-27)

You are an adversarial reviewer for a systems paper on serving forked multi-agent LLM simulations. Be skeptical: your job
is to find what is wrong, overstated or missing, and then to find optimizations not yet tried. Do not trust the docs'
conclusions; check them against code and data. Work read-only: do not edit repo files, commit, or submit any Cannon job.
You may read Cannon files with `ssh -o BatchMode=yes cannon '<read-only command>'` (cat, ls, head, python3 -c on small
files). Never use pgrep -f / pkill -f. Never print anything from ~/.config/infinigen-archive/sas.env.

## The system
Repo worktree: /home/michellelxliu/ias-sched-evict (branch sched-evict). An OASIS social-network simulation (250 agents,
Qwen3-4B-Instruct-2507) is warmed up, snapshotted, then forked into up to 251 counterfactual branches (each seeds a
rumour from a different agent) that run 10 LLM steps each. Serving: SGLang 0.5.10.post1 behind a recording proxy.
Goal: minimise makespan of all branches on a 4 x A100-80GB node while keeping outputs identical to a reference run
(deterministic inference).

Optimizations in play (find each in the code yourself):
- SGLang flags: deterministic inference (triton attention), LPM scheduling, chunked prefill 4096, radix prefix cache,
  HiCache host tier (ratio 1.5, write_through). See plans/w250/full_s*.json and orchestrate.py server launch.
- MW_SGL_NO_OUTPUT_INSERT=1 (do not insert finished outputs into the radix tree): bench/oasis_steptime/sglang_hooks/.
- Schedule-aware eviction + host prefetch (`mw-evict schedule`, `mw-prefetch both`): sglang_hooks/mw_prefetch.py,
  docs/kv_host_prefetch.md.
- Branch scheduling: all branches together in step lockstep with agent-major dispatch in the proxy (proxy.py
  --dispatch agent, reorder window), orchestrate.py do="adaptive", run_sim.py --step-gate; capacity split-tree planner
  adaptive_sched.py (reported as a negative result). Design + results: docs/adaptive_scheduler.md.
- Trace-driven simulator kv_sim.py, time model time_model.py, sched_eval.py; tests in tests/test_adaptive_sched.py.
- Snapshot warm start (forks resume from a warm-up snapshot).
Other context docs: docs/engine_notes.md, docs/branch_grouping.md, docs/branch_overlap.md,
docs/oasis_rumour_and_determinism.md, bench/oasis_steptime/README.md, TELEMETRY.md. The project TODO is
/home/michellelxliu/interventionawareserving/TODO.md (long lines; grep for 2026-11-2).

## Measured data
- Full sequential A100 run, job 63508559: 4 shards x ~63 branches, one branch at a time per GPU with a cache flush
  before each; 5 h 48 min; per-call tables in /home/michellelxliu/ias-sched-evict/outputs/w250_full_seq/analysis_full
  (calls.csv, steps.csv, summary.json, ...) and on Cannon /n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq.
- MIG pilot, job 63714890 (one A100 MIG 3g.20gb slice, 8 branches x 10 steps, items seq / all_fcfs / all_agent on one
  server, run in the order all_agent, all_fcfs, seq): run dir
  /n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_pilot8 (lru/calls/*.jsonl proxy records, lru/server_requests/*.log
  SGLang export, lru/steps, phases.jsonl, analysis/pilot_check.json, analysis/scripts/).
- Earlier systems test (LRU vs eviction+prefetch): Cannon .../ias/w250_sys_a, w250_sys_b.

## What to deliver (a report, ~1,500 words max, plain prose and tables)
1. Methodology attacks: for each claimed gain, is the comparison fair and is the number right? Check confounds (item
   order on a shared server, warm caches, start-up exclusion, the LLM-span metric, one repeat, MIG vs A100 regime,
   simulator calibration being fit on the same data it is evaluated on). Recompute key numbers from raw records where
   you can.
2. Correctness bugs in the optimization code (hooks, proxy dispatch, eviction/prefetch, step gate), especially anything
   that could break determinism or silently drop/duplicate/reorder calls. Cite file:line.
3. Determinism: assess the finding that KV reloaded from the HiCache host tier is sometimes not bit-exact. Read the
   relevant SGLang code if it is installed locally or on Cannon (find the sglang package path) and propose the most
   likely mechanism and a cheap test.
4. Further optimizations not yet tried, ranked by expected makespan gain on the 4 x A100 full run, each with: the
   mechanism, evidence from the measured data that the headroom exists (e.g. queue vs prefill vs decode time split,
   prefix-hit ceiling, GPU utilisation), effort, and determinism risk. Consider at least: decode-side (the full run
   spent 57% of request time in decode), output-length caps, speculative decoding under determinism, cross-GPU KV
   sharing / routing branches to GPUs by shared prefix, prompt layout changes that lengthen the shared prefix, batch
   size / cuda-graph settings, overlapping client CPU work with GPU, KV quantisation, and anything else you find.
   Separate what preserves bit-exact outputs from what does not.
5. A short list: the 3 changes you would make before the full A100 run, and the 3 claims you would not yet put in a paper.
Label every claim as verified (you read the data/code) or unverified.
