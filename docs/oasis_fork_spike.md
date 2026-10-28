# Spike: forking an OASIS run at step t* (2026-10-28)

**Result: forking OASIS works, and a fork layer is small (about 60 lines in
[`spikes/oasis_fork/fork_spike.py`](../spikes/oasis_fork/fork_spike.py)).**
A branch restored from a snapshot reproduced the original run exactly over 3 more steps: every DB table, every agent's
memory (ignoring per-record uuids and timestamps) and all 84 model prompts were byte-identical. No OASIS fork on GitHub
had built this (see [oasis_forks_survey.md](oasis_forks_survey.md)).

## Setup

- OASIS `camel-ai/oasis@ba892e0` (2026-10-27), camel-ai 0.2.90, Python 3.11, CPU only.
- Twitter platform, `RecsysType.RANDOM`, 30 agents (the first 30 profiles of `anonymous_topic_200_1h/False_Business_0.csv`).
- **No LLM.** A scripted CAMEL model picks repost, like, create_post or do_nothing from the feed it is shown, using the
  global `random` stream, so the run consumes sampling state the way a real one would.
- Run: agent 0 makes a seed post, then 3 warm-up steps, a snapshot at t* = 3, then 3 more steps.
  - A is the original run.
  - B is restored from the snapshot.
  - Branches S1–S4 are each restored and get a new post from agent k at t*: the "different starting agent" intervention.

## What a snapshot has to hold

| State | Where it lives | How the spike captures it |
|---|---|---|
| Users, posts, follows, likes, trace, rec table | SQLite file (`platform.db`) | `sqlite3` backup API: 0.2 MB at 30 agents after 4 steps |
| Agent conversation history | CAMEL `ChatHistoryMemory` held in memory | Raw storage records (`_chat_history_block.storage.load()`). Not `memory.retrieve()`, which applies the window. 0.17 MB pickled with the rest |
| Simulated time | `platform.sandbox_clock.time_step` (Twitter) | Saved as an int |
| Sampling and recsys randomness | Python's global `random` (recsys `random.sample`, CAMEL `random_model`) | `random.getstate()` |
| Recsys embedding caches | **Module-level globals** in `oasis/social_platform/recsys.py` (`t_items`, `u_items`, `user_previous_post*`, ...) | Deep copy |

Restoring takes about 0.3 s. A restored branch copies the DB, builds a fresh env over it, starts the platform task, and
reattaches agents with `connect_platform_channel`. It must **not** call `env.reset()`, which would sign every agent up a
second time. It then clears each agent's memory and rewrites the saved records. `Platform.__init__` prints a harmless
"table already exists" error on the copied DB.

## Prefix overlap between branches (scripted model, so only indicative)

No branch prompt was byte-identical to the original's prompt for the same agent and step. The intervention post changes
the feed, and the change spreads to everyone. Shared prefixes are still long. Prompts average about 9.5k characters.

- **Each branch against the original, same agent and step:** the common prefix is 85% of the prompt one step after the
  fork, then 67%, then 56%. It shrinks as branch history builds up in memory.
- **Across the 4 branches, same agent and step:** 92% of the prompt is a prefix all four share.

So after the fork, branches are mostly shared prefix with diverging tails. Radix or prefix caching gets that only if the
copies are resident together and the divergence sits late in the prompt. That is the room for intervention-aware
scheduling and KV sharing. Real numbers need a real model, since output lengths and history growth set the decay rate.

## Problems a real benchmark must handle

1. **Ordering nondeterminism.** `env.step` gathers all agents' LLM calls at once, and each action is written to the DB as
   it completes. With a real server, completion order varies, so post ids, feed contents and RNG draws differ between
   runs that should be identical. A fidelity check needs either a fixed apply order (collect responses, then apply in
   agent order) or a comparison that ignores order. The scripted model completes in a fixed order, which hid this.
2. **Process-global recsys state.** The TWHIN caches are module globals, so two branches cannot run concurrently in one
   process. Use one process per branch, all hitting one server, which suits a serving benchmark anyway, or move the
   globals onto the `Platform` instance.
3. **Reddit uses wall-clock time** (`Clock.time_transfer(datetime.now(), ...)`), so Reddit branches are not
   reproducible unless the clock is virtualised. Twitter uses `time_step` and is fine.
4. **Sampling determinism on the server.** Matching branches to independent runs needs seeded sampling and
   batch-invariant kernels. Without them, batching differences look like intervention effects.

## Not tested

- The TWHIN-BERT recsys (the spike used RANDOM to avoid downloading the model), Reddit, a real LLM, and scale beyond 30
  agents.
- Why each step made 28 calls, not 30. Two agents per step did not reach the model; not investigated.
- Reasoning and logprob capture. That belongs in a recording proxy between OASIS and the server.

## Reproduce

```bash
uv venv -p 3.11 oasis-venv
VIRTUAL_ENV=oasis-venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=oasis-venv uv pip install -e <oasis checkout>
oasis-venv/bin/python -I spikes/oasis_fork/fork_spike.py <oasis checkout>/data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv <workdir>
```
