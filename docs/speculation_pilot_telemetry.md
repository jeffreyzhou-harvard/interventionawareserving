# What the real-model OASIS pilot must record to evaluate feed speculation (2026-10-31, revised 2026-11-01)

**Status: final (signed off by Michelle, 2026-11-01).** Revised after one adversarial review of the
requirements (2026-10-31) and one of the harness (2026-11-01). Code-checked against OASIS `ca8caa5`, CAMEL 0.2.90,
the openai SDK in `~/.venvs/oasis`, and SGLang 0.5.10.post1 (source on Cannon). Changes on 2026-11-01 are marked
**[changed 2026-11-01]**. Implementation: [bench/oasis_steptime](../bench/oasis_steptime/README.md) (`speculation`
plan). Companion: [cross_branch_pilot_telemetry.md](cross_branch_pilot_telemetry.md).

## The optimisation being evaluated

OASIS runs a global barrier each step: `update_rec_table()`, then every agent's LLM call at once (`asyncio.gather`),
then the clock ticks. Two ideas use the idle GPU time while a step waits on its slowest calls:

1. **Prefix pre-prefill (always valid).** Once agent i's step-t `astep` returns, everything in its step-t+1 prompt
   up to the feed is known. Prefill it during the barrier tail so the real call prefills only the rest. It is valid
   because OASIS never summarises or truncates memory here (see R2.4), so memory does not change between `astep`
   return and the next call.
2. **Feed speculation (validated).** At the same moment, compute agent i's step-t+1 feed with OASIS's own recsys
   and `refresh` code on a **copy** of the DB as it stands, render the prompt, and start the call. After the barrier,
   compare with the real prompt byte for byte; keep on match, rerun on miss. Variants scored offline: per-(run,
   agent, step) RNG, and bottom-k hash sampling.

The pilot must let us compute, per step and variant: (a) hit rate and misses by cause; (b) each agent's speculation
window; (c) the GPU cost and benefit of extra requests in that window; (d) tokens saved; (e) tokens wasted on misses.

### What is in the prompt (from the code)

- One model call per agent step: OASIS sets `max_iteration = 1` (agent.py:112). The HTTP response is followed by
  each tool call executed as a platform round trip, and only then does `astep` return. The **tool result**, which
  carries apply-order-dependent values such as the new `post_id`, goes into memory and so into the next prefix.
- The final user message is fixed text, then `$groups_env` (a `listen_from_group` round trip), then `$posts_env`
  (a `refresh` round trip) (agent_environment.py:49-53, 118-135). The follower and following counts are computed but
  **not in the template**, so they are dead inputs.
- Feed = `refresh_rec_post_count` posts sampled from the agent's rec row, plus the top `following_post_count`
  followee posts by `num_likes` (no tiebreak), via `list(set(...))` and `WHERE post_id IN (...)` with no ORDER BY.
  Each post carries counts and comments. RANDOM recsys resamples every row from all posts each step
  (recsys.py:136-165), so any new post changes every row: the stock hit rate will be near zero, and the variants
  are what make speculation viable.
- History grows every step (feed message, tool call, tool result). CAMEL's token limit for an unknown model name is
  999,999,999 (unified_model_type.py:75), so it never truncates; the real limit is the server's context length.

## Requirements

### R1. State reconstruction (hit rate)

- **R1.1 DB snapshot at every step boundary**, before and after `update_rec_table` (sqlite backup API). Record the
  wall time each snapshot takes and keep it outside the step timings.
- **R1.2 Ordered platform action log.** Every message `Platform.running` dequeues, including `refresh` and
  `listen_from_group`: sequence number, dequeue and finish time, agent, action, args, full result. The queue is the
  writer for agent actions, but not the only writer: `update_rec_table` writes directly from `env.step`
  (platform.py:381-397, covered by R1.1) and `refresh` itself writes a trace row with the full feed (platform.py:320).
  Log likes, dislikes and comments on **all** posts, since likes on unshown followee posts change the top-3.
- **R1.3 Replay check.** Replaying R1.2 onto snapshot t must reproduce snapshot t+1 (non-volatile columns). Run it
  before any analysis.
- **R1.4 RNG.** `random.getstate()` at step start and before each refresh. Consumers to count: RANDOM recsys,
  refresh sampling, CAMEL `random_model` (`random.choice` per call, even with one model; model_manager.py:190-196),
  the openai SDK's retry jitter (`_base_client.py:881`) and CAMEL's rate-limit backoff (`random.uniform`). Any retry
  therefore shifts the stream.
- **R1.5 Recsys globals** at each boundary when TWHIN is used; with RANDOM, record that they are unused.
- **R1.6 Platform parameters**: `refresh_rec_post_count`, `max_rec_post_len`, `following_post_count`, recsys type,
  available actions. When the rec row has at most `refresh_rec_post_count` posts, refresh sampling cannot cause a
  miss. Also record `OASIS_DB_PATH`.

### R2. Prompts and outputs

- **R2.1 Exact request per call** at the proxy: `messages`, `tools`, sampling parameters, seed, model, sim and branch
  id, and the `x-stainless-retry-count` header (SDK retries on 5xx or timeout are invisible to CAMEL).
- **R2.2 Full response**: content, tool calls, finish reason, usage with cached tokens, top-5 logprobs,
  `reasoning_content` (null if none). Check that the server reports cached tokens at all (SGLang may need
  `--enable-cache-report`; unverified) and that `--tool-call-parser` is set, otherwise agents do nothing.
- **R2.3 Slot mapping** (sim, agent, step, retry) for every call, including failed calls, with the exception type.
  `perform_action_by_llm` swallows exceptions (agent.py:153-155): a failed call leaves no action and an unanswered
  user message in memory. Explain the spike's 28-of-30 calls per step.
- **R2.4 Context limits and retries.** Server context length, prompt length per call versus it, and server-side
  aborts. CAMEL's default 180 s timeout with 3 retries re-sends queued requests (the original may keep running on the
  server) and adds RNG draws: set `MODEL_TIMEOUT=3600` and `max_retries=0` in the pilot, as the cross-branch doc
  requires (X0.2), and count failed calls.
- **R2.5 Rendering check and anatomy.** The offline renderer must reproduce every prompt byte for byte. Mark the
  longest common token prefix between the step-t+1 prompt and what is known at `astep` return (not the message
  boundary, since the user message starts with fixed text). Record tokenizer and chat-template revision.

### R3. Timing (the speculation window)

Per agent and step, on one monotonic clock shared by driver, proxy and server (same node) plus a wall-clock anchor:

- HTTP request sent and response received; dequeue and finish of each tool action; `astep` return. The window
  **opens at `astep` return**, not at the HTTP response (channel replies are polled every 100 ms,
  channel.py:70).
- Step boundary: gather end, clock tick, `update_rec_table` start and end, with table row counts.
- Start of `to_text_prompt` for t+1, the `listen_from_group` and `refresh` round trips, and the t+1 request send.
  The window **closes at that send**, which is later than the barrier.
- **Server-side per request**: arrival, queue wait, prefill start, first token, finish (SGLang request time stats;
  field names unverified). Derive concurrency from these, since `/metrics` gauges may only update at the scheduler
  log interval.
- **Event-loop lag**: a 10 ms ticker recording its lateness. Everything (all agents, 100 ms polling, synchronous
  sqlite, DEBUG logging of every observation) runs on one asyncio loop.
- **Server-side times [changed 2026-11-01, verified]**: `--export-metrics-to-file` gives received, queue,
  prefill-finished and finished times per request. Stock 0.5.10 loses the scheduler's queue, forward-entry and prefill times on the way to the export (they cross the detokenizer, whose copy re-pickles as empty; timing pilot 56900853 had queue_time 0.0 throughout), so `sglang_hooks/sitecustomize.py` restores them [corrected 2026-11-01, verified on Cannon]. Time to first token is not reported for non-streaming calls.

### R4. Server capacity and the cost of extra requests

- **R4.1 `/metrics` series** at 250 ms (running, queued, token usage, throughput, cache hit), as a cross-check.
- **R4.2 Server config as launched**: version, flags, `max_total_num_tokens`, `max_running_requests`, chunked
  prefill, attention backend, CUDA graphs, context length, model revision, GPU.
- **R4.3 Eviction evidence**: per call, cached tokens versus the prefix shared with the same agent's previous call.
  **[changed 2026-11-01: full A100 80 GB]** The KV pool is about 420k tokens (Qwen3-4B, about 144 KiB/token, at
  `--mem-fraction-static 0.88`). That holds a 30-agent world's histories easily and about one 111-agent step, so
  eviction before use matters mainly at 111 agents and in late steps.
- **R4.4 Live pre-prefill arm.** Idea 1 changes no outputs, so measure it instead of estimating it. On randomly
  chosen alternating steps, send a prefix-only request (`max_tokens=1`) for each agent as soon as its `astep`
  returns. Record t+1 cached tokens, step time, and the stragglers' time per output token with and without, since
  extra prefills slow concurrent decodes.
- **R4.5 Calibration sweep**: latency versus batch size and prompt length over the observed range, for the offline
  simulator of idea 2 (shared with the cross-branch doc's X5).
- **R4.6 Speculation's own CPU cost**: time a DB backup plus recsys plus refresh on the pilot DBs; speculation would
  run this once per agent per step.

### R5. Run design

- **R5.1 Stock apply order**, since speculation reads the in-step state; R1.2 lets us simulate a fixed order offline.
  The cross-branch arms need a fixed apply order (cross-branch X0.1), so this study needs its own run; do not share
  arms between the two.
- **R5.2 [changed 2026-11-01]** 10 LLM steps, all agents active each step, context length 32,768. World size by
  stage: 30 agents first (`plans/w30/speculation.json`), then 111 (`plans/w111/`). Worlds are nested cuts of the
  generated persona set described in the companion doc (X1.4).
- **R5.2a Server mode and wake-up [new 2026-11-01]**: a normal (non-deterministic) server and OASIS's own 100 ms
  reply polling. Stock order and the global RNG make content depend on timing anyway, so deterministic inference
  would add cost and no comparability; the speculation window depends on the polling, so the fixed-order arms'
  event wake-up is not used here.
- **R5.3 Interactions on**: like, repost, quote, comment, follow (the expected miss causes).
- **R5.4 RANDOM recsys** in the first pilot; TWHIN hit rates need their own run.
- **R5.5 Telemetry overhead**: top-5 logprobs add decode cost (the standing rule keeps them on). Afterwards, replay a
  fixed set of requests with and without logprobs to size the effect.

### R6. Metadata and storage

OASIS commit, CAMEL and openai versions, profile file hash and persona-set job id, seeds, driver commit, proxy and
server versions, in `run_meta.json`, `sim_meta/*.json` and `server_config.json`. Raw calls (logprobs, reasoning)
stored with the run and archived off the VM (Azure Blob).

## How to analyse it (limits of the offline estimate)

- Report the joint distribution of (window, hit) per agent: early finishers have the longest windows and the most
  DB changes after them.
- A hit shortens step t+1 only if that agent's call is on the critical path. Compute savings per step against the
  stock t+1 latency distribution, not as total tokens.
- Variant hit rates are scored on the stock trajectory. Under a variant, both the trajectory and the timing (apply
  order, windows) change. A short run with the variant switched on is needed before believing those numbers.
