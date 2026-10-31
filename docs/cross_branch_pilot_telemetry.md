# What the real-model OASIS pilot must record to evaluate cross-branch scheduling (2026-10-31)

**Status: revised after one adversarial review (code-checked against OASIS `ca8caa5` and CAMEL 0.2.90; SGLang
claims unverified until checked on Cannon).** Companion: [speculation_pilot_telemetry.md](speculation_pilot_telemetry.md).
Requirements shared with it are cited by its ids (R1–R6), not repeated.

## The optimisation being evaluated

K intervention branches of one OASIS world are forked from a snapshot at t* (fork layer:
[oasis_fork_spike.md](oasis_fork_spike.md)) and run as K processes against one SGLang server. Branches do not depend
on each other. Each keeps its own step barrier, so while one branch waits on its slowest call the server can serve
another branch's next step. Three gains to separate:

1. **Free interleaving.** K concurrent branches under the server's default scheduling versus the same branches run
   one after another.
2. **Barrier-aware priority.** Favour the requests a branch's barrier is waiting on.
3. **Prefix-aware co-scheduling (the KVFlow idea).** Branches share long prefixes for the same agent and step; run
   those calls close together so the prefix is computed once and stays resident.

The pilot must let us measure gain 1 directly, measure or credibly simulate gains 2 and 3, and know which resource
binds at each K.

### Regime the pilot will be in

Qwen3-4B KV is about 147 KB/token, so a 20 GB MIG slice holds roughly 55–65k tokens. One branch-step is 111 prompts
of about 3–5k tokens, about 400k tokens: **the KV pool is already about 7× oversubscribed at K = 1**, and only about
15 requests run at once. The pilot therefore measures a KV-starved regime. Results must be reported against the
working-set ratio (K × agents × mean prompt tokens / KV tokens) so they can be extrapolated to an 80 GB GPU, where a
whole branch-step fits.

## Requirements

### X0. Make the arms compare the same work

- **X0.1 Fixed apply order and per-agent RNG for every cross-branch arm.** In stock OASIS, actions apply as they
  complete (env.py:193), and refresh and the RANDOM recsys draw from the global `random` (platform.py:277,
  recsys.py:163). Completion order differs between isolated and concurrent arms, so feeds, prompts and output lengths
  would differ, and gain 1 would compare different workloads. Collect each step's responses, apply them in agent
  order, and key every random draw on (run, branch, agent, step). Log the order actually applied.
  The speculation study needs the stock apply order, so it gets its own run (R5.1). Do not share arms between the
  two studies.
- **X0.2 No client timeouts or retries.** CAMEL defaults to a 180 s timeout and 3 retries
  (openai_compatible_model.py:104,111). At K = 8 a request queued behind about 900 others will wait longer than that,
  be re-sent (the server may keep computing the original), and, if every attempt fails, be swallowed
  (agent.py:153-155), so the step finishes early with less work and looks faster. Set `MODEL_TIMEOUT=3600` and
  `max_retries=0`. Count failed and empty calls per step and arm, and reject any arm that has them.
- **X0.3 Normalise anyway.** Report every comparison per token processed (prompt, cached, output) as well as wall
  time, in case anything still differs.
- **X0.4 Context length.** History grows every step with no truncation (CAMEL's 999,999,999-token default). Size the
  server context length from the measured growth per step (`sglang_env.sh` defaults to 16,384), and record prompt
  length per step.

### X1. Arms

- **X1.1 Real forks.** Warm up one world to t*, snapshot, restore K branches. Intervention per branch: agent k posts a
  seed message at t*. Include one replicate branch with no intervention and a different sampling seed. Run at least
  8 steps after t*.
- **X1.2 Baselines.** (a) Each branch alone, with the cache flushed first: no reuse at all. (b) Branches one after
  another **without** flushing: the practical baseline, which can reuse prefixes from earlier siblings. The gap
  between (a) and (b) is cross-branch reuse without concurrency. Check that every `/flush_cache` returned success
  (it may refuse while requests are running).
- **X1.3 Concurrent arms** at K in {2, 4, 8}. Flush between arms.
- **X1.4 Capacity axis**, since K alone does not cross from "fits" to "binds": one arm with `--max-total-tokens` cut
  to about half, and one with a 30-agent world at the same K.
- **X1.5 Scheduler arms.** `--schedule-policy fcfs` versus `lpm`. SGLang may fall back from `lpm` to FCFS when the
  waiting queue is long (about 128 requests; check the threshold in the installed `schedule_policy.py`). At K ≥ 2 the
  queue exceeds that, so record the policy actually in effect from the server log, not from the flag. Priority arm only
  if 0.5.10 supports per-request priority with preemption: the proxy keeps a live count of outstanding calls per
  branch and sets `priority` from it.
- **X1.6 Fidelity pair**, deterministic mode, fixed apply order (X0.1): one branch isolated versus inside a concurrent
  arm. Same attention backend (triton) and flags as the timing arms, toggling only
  `--enable-deterministic-inference`.
- **X1.7 Order and repeats.** Interleave arm order (ABBA) to control for drift, and repeat the K = 1 baseline and the
  main concurrent arm at least twice.
- **X1.8 Optional: staggered start.** Starting all K at once is the favourable case for sharing. One arm with branches
  started a step apart, if the budget allows.

### X2. Per-call records and join keys

- Everything in R2 and R3, plus arm, repeat, branch, step, agent and attempt on every call.
- **A request id** set by the proxy that encodes those fields and is passed to SGLang (`rid`), so client, proxy and
  server records join.
- **Server per request**: arrival, queue wait, prefill start and end, first token, finish, prompt, cached and output
  tokens (per-request time-stats logging; flag name unverified). Confirm on Cannon that it appears.
- **Per-iteration batch log**: `--decode-log-interval 1`, giving new tokens, cached tokens, running and queued requests
  and token usage per scheduler iteration. Real batch logs are a better cost model than a synthetic sweep.
- **Retractions and preemptions** ("KV cache pool is full, retract"), which will be frequent in this regime.
- **Output length per call**, to test whether stragglers are predictable (for example from the same agent's previous
  output length).
- **Proxy latency**: proxy in and out timestamps per call.

### X3. Client side and the barrier timeline

- Per branch and step: start, `update_rec_table` start and end, first call sent, last call returned, apply phase,
  clock tick.
- Per call, the non-GPU gaps the simulator needs: `to_text_prompt` start and end (3–4 platform round trips, each
  polled every 100 ms in `channel.py`), request sent, response received, tool executed.
- **CPU**: per-process CPU time (each client, the proxy, and SGLang's tokenizer, scheduler and detokenizer). K clients
  plus SGLang on fewer than 8 cores will oversubscribe; a starved scheduler lowers GPU throughput and biases against
  high K. Pin SGLang to its own cores and record the pinning.
- Event-loop lag per client (R3).
- **Step-index skew** between branches over time: gain 3 needs branches in lockstep, and FCFS lets them drift.

### X4. Cross-branch prefix sharing

- Full prompts and token offsets (R2.1, R2.5) to compute, per call, the longest prefix shared with any earlier prompt:
  split into same-branch and cross-branch sources. This is the upper bound on reuse.
- **Shared-prefix fraction per step after the fork**: sharing decays (the spike measured 85% to 56% against the
  original in 3 steps).
- Realised reuse: cached tokens per call (requires the server to report them; R2.2). The gap between bound and
  realised is the room for gain 3.
- Radix cache settings: page size, eviction policy, `max_total_num_tokens` (R4.2).

### X5. Server cost model

- Primary source: the per-iteration batch logs (X2).
- A **small** calibration sweep in the same job fills gaps: prefill throughput versus prompt length and cached-prefix
  length, decode time per token versus batch size and context. Record `--cuda-graph-max-bs`; decode batches above it
  run without CUDA graphs and cost differently.
- MIG gives no per-instance GPU utilisation, so infer the binding resource from scheduler logs, not `nvidia-smi`.

### X6. Overheads held constant

Top-5 logprobs on in every arm (standing rule), same backend and flags, telemetry identical across arms; measure the
logprob overhead once in a short side arm (R5.5).

### X7. Metadata

R6, plus per arm: K, world size, branch list and interventions, scheduler flags and the policy actually in effect,
deterministic mode, apply-order mode, cache flush time and result, start and end time, node and MIG instance.

## Budget and job split

Rough cost: about 1–1.5 min per branch-step (about 400k mostly uncached prefill tokens at 6–10k tokens/s, plus
decode at a batch of about 15), growing with history. The arm list above is about 400–450 branch-steps (7–11 h)
before warm-up, server start-up, calibration and the fidelity pair: **it does not fit one 12 h `gpu_test` job.**

1. First a short timing pilot (1–2 steps) to measure seconds per branch-step, and check the unverified SGLang flags
   (time stats, cache report, priority, `lpm` fallback threshold, `flush_cache`).
2. Then split across the two `gpu_test` jobs so that every compared pair sits inside one job (the two jobs may land
   on different nodes or slices). Drop optional arms first (X1.8, the priority arm if unsupported), not repeats.
