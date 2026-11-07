# OASIS on Modal: does a seeded rumour spread, and why deterministic mode was not reproducible (2026-11-06)

Michelle's next steps (2026-11-06), in her order: (1) a one-branch run of the intervention to check that
a seeded rumour actually spreads, and whether the 4B model uses the tools at all; (2) fix deterministic
mode not being fully reproducible; (3) the KV cache capacity limit. This note reports what ran on Modal
for (1) and (2) and what it says about (3). Runner: `scripts/modal_oasis.py` (her harness
`bench/oasis_steptime` unchanged except two flags in `run_sim.py`; new scripts `rumour_check.py` and
`cache_invariance.py`). Raw outputs: `runs/modal/rumour1*`, `runs/modal/det_*` (gitignored).

## Setup

| | Her Cannon pilots | This run (`rumour1`) |
|---|---|---|
| GPU | A100 80 GB (`gpu` partition) | A100 80 GB PCIe (Modal), KV pool 448,503 tokens (hers: 448,492) |
| SGLang | 0.5.10.post1, deterministic triton, qwen25 tool parser | same image `lmsysorg/sglang:v0.5.10.post1`, same flags (`make_plans.base()`) |
| Model | Qwen3-4B-Instruct-2507 | same |
| Client | her venv recipe (`setup_client_env.sh`), OASIS ca8caa5 | same recipe, built into the image |
| World | first 30 of her 1371-persona set (`gen_56898427`, on Cannon) | first 30 of a fresh 48-draw set made with her `gen_profiles.py`; retrieval fell back to the lexical embedder (the client env's torch 2.4.1 is refused by transformers' loader), so the RAG examples differ from hers; same prompt, model and names recipe |
| Plan | `cross_job*` | probe, 3-step warm-up, `iso_int` (ctrl then b1, cache flushed before each), `k2_int` (ctrl and b1 concurrently) |
| Seed post | placeholder "Breaking: rumour seeded by agent k" | a believable fictional rumour (water-reservoir contamination); warm-up post neutral, so the control world holds no rumour before the fork |

The seed text and warm-up text are new `run_sim.py` flags (`--seed-text`, `--warmup-text`); the defaults
are the old placeholder, so her plans are unchanged. The sequential arm is named `iso_int` so that her
`analyze.py` pairs the concurrent arm with it (`same_work`, `gain_1`).

## 1. The rumour spreads, and the 4B model uses the tools every time

`rumour_check.py` over the run (`runs/modal/rumour1/rumour_check.json`):

- **Tool use.** 900 LLM calls (warm-up and four branch runs): every one returned a parsed tool call.
  No text-only replies, no unparsed `<tool_call>` text, no agent-step without a tool call, no reply
  cut at max_tokens. The qwen25 parser and the model's function calling work; her worry is settled.
- **Action mix** (branch runs, 240 agent-steps each): create_comment ~70%, quote_post ~16%, repost ~5%,
  like_post ~2%, create_post ~2%, do_nothing ~2%, follow under 1% (1-2 per branch; it does occur).
  Agents comment and quote far more than they like or follow. Her "agents do not follow/quote each
  other much" holds for follow, not for quote.
- **Reach of the seed post** (agent 1 posts it at the fork step; 8 LLM steps follow): its feed
  exposure was 4, 6, 3, 5, 0, 3, 1, 5 agents per step; 18 of 30 agents saw it at least once; 17
  engaged with it (15 commented on it, 2 reposted it, 3 liked it); 10 later posts or comments mention
  its keywords, in character ("As someone with a background in transportation and infrastructure...",
  "This water contamination alert is not just a technical issue, it's a crisis of trust"). Spread runs
  through comments on the original post and the random recommender, not through follows.
- **Intervention footprint.** With stable ids and a shared RNG key, the control and the seeded branch
  differ only by the post. Agent-steps with an identical prompt in the two branches: 26/30 one step
  after the fork, then 14/30, 2/30, 0/30. Four steps after the fork every agent's feed differs. The
  intervention changes everything downstream; the worry that "our interventions aren't changing
  anything meaningful" does not hold for this world.
- **Same numbers in the concurrent arm** (`k2_int`): reach 18/30, 17 engaged, identical-prompt counts
  26, 14, 2, 0, the same comments. The platform behaves the same under concurrency; what differs is
  the model's outputs late in the run (section 2).

Two problems the run exposed:

- **Context overflow.** Prompts grow about 2.3k tokens per step on average (mean 5.5k at the first
  branch step, 21k at the eighth; max 31.7k). Three chatty agents (18, 19, 23) exceeded the 32k context
  at steps 11-12 and got HTTP 400 (2-4 per branch); her analyzer marks both arms rejected for it. Qwen3-4B
  supports far longer contexts, so `--context-length 65536` fixes the next run (or a memory window in
  the client). Her 8-step w30 pilots were just under the limit.
- **Personas.** The lexical fallback changes which example profiles the generator saw, not the recipe;
  restoring bge-m3 needs the retrieval phase in a torch >= 2.6 environment.

## 2. Deterministic mode: the cause, the fix, the measurements

Her finding (cross_job2): with `--enable-deterministic-inference`, outputs depend on the cached-prefix
length (same prompt and seed, cache hit vs miss, different output), and 0.6-4% of calls diverged with
equal cached lengths under KV pressure. The team's accuracy metric (sequential run vs concurrent run,
exact match) needs this fixed.

**Tests** (`modal_oasis.py --determinism-tests`): her deterministic server alone, then SGLang's own
`sglang.test.test_deterministic` (single, prefix, radix_cache modes) and `cache_invariance.py`: a
10,195-token prompt generated cold (64 tokens, temperature 0.7, seeded), then after warming the cache
with the first ~57 / 1000 / 4096 / 10319 tokens of it (warm-up requests generating 0, 1 or 4 tokens),
then inside batches of 8 and 32 other long prompts, then cold again; every variant compared with the
cold baseline token by token and logprob by logprob.

| SGLang | Batches 1-24 (T=0, T=0.7) | Prefix test | 10k prompt in batch 8 / 32 | 10k prompt after warming | Cold repeat |
|---|---|---|---|---|---|
| 0.5.10.post1, overlap on | identical | identical | bit-identical | **diverges** whenever the cache hit extends past the warm prompt (46, 806, 8637 cached) by even one token: text differs from token 19, logprobs by up to 0.14; identical when the hit stops at the prompt (3511) | bit-identical |
| 0.5.10.post1, `--disable-overlap-schedule` | identical | identical | bit-identical | one-token warm-up now caches exactly the prompt and is bit-identical; four-token warm-up still diverges when the hit includes decoded tokens | bit-identical |
| 0.5.23 (overlap on) | identical | identical | bit-identical | one-token warm-up caches exactly the prompt and is bit-identical; four-token warm-up still **diverges** when the hit includes decoded tokens (logprobs differ by up to 0.3 while the sampled tokens happen to agree) | bit-identical |
| 0.5.10.post1 + `MW_SGL_NO_OUTPUT_INSERT=1` (fix 1 below) | identical | identical | bit-identical | **bit-identical at every length and warm-up**: the cache holds the prompt of a request that went on to decode (45, 805, 3511, 8636 cached) and never its outputs | bit-identical |

SGLang's own radix test (100-token prefix, one decoded token) passes on both versions and misses this.

**Mechanism.** Batch composition is not the problem: batch-invariant kernels work. The prefix cache
is. In 0.5.10 the deterministic server still inserts finished requests, prompt and generated output,
into the radix cache, and KV written by the decode kernel is not numerically interchangeable with KV
the prefill kernel would write for the same token. Whenever a later prompt's cache hit extends into
tokens that were generated (not prefilled), the result changes. The overlap scheduler adds one more
such token: a request that finishes right after prefill still gets one decode step, and that token's
KV is inserted too (`--disable-overlap-schedule` removes exactly that one). `CacheInitParams.disable_finished_insert`
exists in 0.5.10 with a comment that deterministic mode should set it, but nothing does. 0.5.23
fixed the ghost token only: it still caches decoded outputs, and reusing them still changes the
logits. So the version bump is not the fix; upstream's radix test misses the case because it reuses
one decoded token at a short position.

This explains her data. Every OASIS reply is a decoded tool call ending in `<|im_end|>`, and the next
step's prompt contains those tokens at the same positions. A cache hit reuses the decoded KV, an
eviction recomputes it in prefill, so outputs depend on the cached length. Equal cached lengths can
still differ when one run's hit came from the agent's own previous reply (decoded) and the other's
from another branch's identical prompt (prefilled), which is why only the intervention workload, with
its cross-branch sharing, showed the equal-cache divergence.

**Fixes, in order of cost.**

1. **Keep generated tokens out of the radix cache** (`MW_SGL_NO_OUTPUT_INSERT=1`, a few lines in her
   `sglang_hooks/sitecustomize.py` that set 0.5.10's unwired `disable_finished_insert`; runner flag
   `--no-output-cache`). The cache then holds only prefilled KV, which section 2's warm-up rows show is
   bit-identical to a cold prefill at every length. The next step recomputes the previous reply, about
   200 tokens of a 15k prompt, and keeps the ~60% prompt reuse. **Verified at the kernel level**
   (`det_0510_noout`): all 12 warm-up variants, both batch sizes and the cold repeat are bit-identical,
   and the hook reports itself in the server's "loaded" line. The prompt of a request that goes on to
   decode is still cached (inserted after its prefill), so OASIS keeps its prompt reuse. **Verified in
   the full plan** (`rumour1_noout`, 0.5.10, cache on, 64k context): `same_work` 1.0 at every one of
   the 8 branch steps (480 of 480 prompts identical) under the same pressure as before (3.0M tokens
   evicted, 340 admissions refused in the concurrent arm), cache hit 0.64 sequential and 0.41
   concurrent (unfixed: 0.62 and 0.40), no failed calls, sequential arm 553 s (unfixed 630 s; cache
   off 1068 s), concurrent 706 s (gain_1 0.78). Exact reproducibility at no measurable cost.
2. `--disable-radix-cache` (`--no-radix-cache`): no reuse at all, so no dependence, at the cost of
   prefilling the cached ~60%. **Verified** (`rumour1_nocache`, 0.5.10, same plan): `same_work` of the
   concurrent arm against the sequential runs is 1.0 at every one of the 8 branch steps (480 of 480
   prompts identical), with 466 admission refusals and nothing evicted; no failed calls. Cost: the
   sequential arm took 1068 s against 630 s with the cache; the concurrent arm 984 s (gain_1 1.08).
   This is the accuracy ground truth on her current version, today.
3. SGLang 0.5.23 alone (`IASERVE_OASIS_IMAGE=lmsysorg/sglang:v0.5.23`): her flags, parser and hooks
   work there, but it only removes the overlap ghost token, so it is not sufficient. **Confirmed by
   the full plan** (`rumour1_0523`, cache on): `same_work` 1.0 for the first four branch steps, then
   0.18, 0, 0, 0 (overall 0.52), the same collapse as 0.5.10 once the pool fills; cache hit 0.50
   sequential vs 0.32 concurrent, gain_1 0.86. (This world's agents were chattier: 10-16 context
   overflows per branch from step 10 at 32k.) 0.5.23 has no `disable_finished_insert`; fix 1 there
   would need its `checkpoint` path changed instead.
4. Upstream: report with `cache_invariance.py` as the reproducer (decoded KV reused as prefix under
   `--enable-deterministic-inference` changes logits; both versions).

**In the pilot itself** (`rumour1`, 0.5.10, cache on): `same_work` of `k2_int` against `iso_int` is
1.0 for the first four branch steps and then 0.78, 0.17, 0, 0 (overall 0.62). The collapse starts at
step 9, when eviction begins: the two branches' working set is 1.7x the pool, 3.3M tokens were evicted
in the concurrent arm (1.5M even in the sequential one), and 353 admissions were refused. Until the
pool fills, the cached prefixes are the same in both arms and outputs match; once evictions make the
hits differ, the 0.5.10 defect shows.

## 3. KV capacity, as seen here

- One 30-agent branch needs about 30 x 21k = 630k tokens by its eighth step, more than the 448k pool;
  two branches 1.7x. Pressure is the normal regime from about step 9 even at K = 2.
- The concurrent arm was slower than the two sequential runs (`gain_1` 0.82; cache hit 0.40 vs 0.62;
  mean step 93 s vs 39 s), as in her K = 4 results. Cross-branch prefix sharing adds only 3.5% to the
  sharing bound: branches share the system prompt and little else once they diverge.
- Prompt growth (2.3k tokens per step) is the lever: a memory window or summarisation in the client
  would cut both the pool pressure and the context overflow; KV policy work (her item 3) only decides
  what to evict.

**Update 2026-11-07, from the fixed run** (`rumour1_noout`, same-work 1.0 throughout, so the timing
comparison is clean): the concurrent arm is faster than the two sequential runs until the pool
overflows, then slower. Cumulative wall to finish each branch step, concurrent over sequential, with
each arm's cache hit at that step (ctrl / b1):

| Through step | 7 | 9 | 10 | 12 |
|---|---|---|---|---|
| Concurrent / sequential wall | 0.67 | 0.92 | 1.41 | 1.28 |
| Cache hit, concurrent | 0.84 / 0.80 | 0.38 / 0.66 | 0.29 / 0.37 | 0.01 / 0.00 |
| Cache hit, sequential | 0.81 / 0.80 | 0.85 / 0.84 | 0.86 / 0.84 | 0.39 / 0.31 |

Concurrent costs 0.204 s per 1k uncached prompt tokens against 0.263 sequential (bigger batches), so
it wins while the cache holds and loses once two branches' prompts stop fitting in the pool (step 9
at K = 2; one branch alone overflows at step 11). Cross-branch sharing is 3.4% of prompt tokens,
nearly all at step 5, so the win is batching, not sharing. Making concurrent faster over all eight
steps is therefore her item 3: a step-aware eviction policy (every agent's prefix is reused exactly
once per step, the cyclic scan that LRU serves worst when it exceeds the pool), a memory window on
prompts, or reporting the crossover against pool size. Both arms' servers were busy 98-100% of the
wall, so there is no idle time to recover on the client side.

**Update 2026-11-07 evening, admission and eviction policies** (`evict1`: the fix on, 64k context, one
server per block, the same two arms in each; same-work 1.0 in every block, so the timings compare
cleanly). SGLang 0.5.10 implements seven eviction strategies in `mem_cache/radix_cache.py` (lru, lfu,
fifo, mru, filo, priority, slru) but its CLI accepts only lru, lfu and slru, so the two MRU blocks of
this run never started. `sglang_hooks` now extends the CLI's choices with the other four
(`_patch_server_args`, through `server_args.add_radix_eviction_policy_choices`), and the runner's
smoke check validates every flag value against the server's CLI with the hook loaded. The two blocks
that ran:

| Block | Server | Sequential | Concurrent | Concurrent / sequential | Concurrent ahead through | Worst point | Cache hit at step 12, sequential / concurrent |
|---|---|---|---|---|---|---|---|
| lru | her flags: FCFS admission, LRU eviction | 990 s | 1038 s | 1.05 | step 8 | 1.23 at step 11 | 0.16, 0.20 / 0.00, 0.03 |
| lpm | `--schedule-policy lpm` | 766 s | 797 s | 1.04 | step 10 | 1.07 at step 11 | 0.54, 0.44 / 0.38, 0.38 |

Longest-prefix-match admission made both arms 23% faster and kept the concurrent arm's cache hit at
0.38 where FCFS let it fall to zero: with a full pool, LPM runs the requests whose prefix is still
cached before that prefix is evicted, while FCFS lets a waiting request's prefix be evicted to make
room for one that has to be prefilled anyway. It does not move the cap (the pool holds 1/1.62 of the
working set), so concurrent still ends 4% behind sequential. Her servers should run with
`--schedule-policy lpm` regardless; the hook's `policy_<pid>.jsonl` records whether LPM is really
active (0.5.10 falls back to FCFS above 128 waiting requests, far above these runs). Cumulative
concurrent / sequential wall per step:

| Through step | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|
| lru | 0.57 | 0.72 | 0.76 | 0.79 | 1.16 | 1.18 | 1.23 | 1.08 |
| lpm | 0.63 | 0.79 | 0.70 | 0.86 | 0.90 | 0.98 | 1.07 | 1.04 |
| `rumour1_noout`, same server as lru, earlier in the day | 0.75 | 0.74 | 0.67 | 0.89 | 0.92 | 1.41 | 1.48 | 1.28 |

The two runs of the same configuration (lru and `rumour1_noout`) agree on the shape and differ in
when the collapse starts (step 9 against 10) and how deep it goes (1.23 against 1.48): single runs
near the overflow point are noisy, so `evict2` repeated both blocks and added MRU eviction, the
policy that suits a cyclic scan (every agent's prefix is reused once per step over a working set
1.6x the pool, the pattern LRU serves worst). `evict2`, the same evening: four servers, no restart,
same-work 1.0 in all four.

| Block | Admission / eviction | Sequential | Concurrent | Concurrent / sequential | Concurrent ahead through step | Worst point | Cache hit at step 12, sequential / concurrent |
|---|---|---|---|---|---|---|---|
| lru | FCFS / LRU, her flags | 950 s | 1102 s | 1.16 | 7 (even at 8) | 1.37 at step 10 | 0.21, 0.19 / 0.00, 0.01 |
| mru | FCFS / MRU | 1037 s | 1097 s | 1.06 | 8 | 1.31 at step 10 | 0.08, 0.04 / 0.00, 0.02 |
| lpm | LPM / LRU | 808 s | 857 s | 1.06 | 9 (even at 10) | 1.10 at step 11 | 0.41, 0.44 / 0.37, 0.27 |
| mru_lpm | LPM / MRU | 806 s | 878 s | 1.09 | 10 | 1.14 at step 11 | 0.46, 0.44 / 0.29, 0.22 |

LPM admission repeats: the sequential arm 15% faster, the concurrent arm 22% faster, concurrent
even at step 10 and 6% behind at the end against 16% with her flags. MRU eviction changes nothing
for the concurrent arm and costs the sequential arm 9%. The per-call records say why. All 30 agents
of a step send their requests within 0.1 s (29 in flight at arrival); the scheduler admits as many as
fit and locks their paths, and the only evictable nodes left are the waiting agents' previous-step
prefixes, so every eviction policy evicts the same tokens. MRU did behave as MRU (15% of the tokens
it freed had been idle under a second, against 0% for LRU) with no effect on hits. Admission order
is the lever: LPM runs the requests whose prefix is cached first, and the ones that wait and lose
their prefix are those with the least to lose. The remaining gap is structural, two branches'
working set against one pool, and cutting prompt growth (a memory window) is what would move it.
One request of `mru_lpm/iso_int.r0.ctrl` (step 10, agent 28) failed on a dropped upstream
connection, the only non-200 reply in the run's 1920 calls; `analyze.py` marks that arm rejected,
and the block's concurrent arm is clean.

## Runner notes

- `modal run --detach scripts/modal_oasis.py --run-id X` spawns the remote call and polls; a client
  that loses its network no longer cancels the run (a DNS blip did exactly that to the first attempt,
  and most likely to four of the seven KVFlow suite launches on 2026-11-01). `--fetch --run-id X`
  pulls a finished run from the volume.
- Default GPU is the A100-80GB (her regime); `IASERVE_MODAL_GPU=L4` reduces the memory settings.
- `--determinism-tests`, `--no-radix-cache`, `--server-extra disable-overlap-schedule`,
  `--profiles-from <run_id>` (reuse personas), `IASERVE_OASIS_IMAGE` (SGLang image).
- `--blocks "lru;mru:radix-eviction-policy=mru;lpm:schedule-policy=lpm"` runs one server per block
  with those flags on top of the plan's, the same arms in each. `--smoke` checks every flag and value
  against `launch_server --help` with the hook loaded; without that check `evict1` lost two blocks to a
  value the CLI refuses.
- Container memory (evict1): the scheduler (9 GB), tokenizer and detokenizer (6.6 GB each) and the
  client (1 GB) summed to 35 GB resident at step 12, the 32 GB pilot container was killed twice, and
  Modal re-ran the function from the start with no error on the client side (`cpu.jsonl` shows each
  restart as the clock resetting). orchestrate then appended the new run to the same steps and calls
  files; `crossover.py` keeps only the last run of each sim, `analyze.py` does not know about restarts
  (its `cache_hit` for that arm mixes them). The pilot function now requests 48 GB with a 96 GB limit.

## Where this leaves her three items

1. **Rumour spread: answered.** The platform produces sensible, in-character behaviour; the 4B model
   uses the tools on every call; a seeded rumour reaches most of a 30-agent world within a few steps
   and changes every agent's feed within four. Comments are the channel; follows barely happen. No
   persona or tool edits are needed for the intervention to matter. The 8-step plans now set
   `context-length` 65536 (2026-11-07); a memory window would be the real fix.
2. **Deterministic mode: cause found and fixed on 0.5.10.** Decoded KV reused as a cache prefix is
   not equivalent to prefilled KV; keeping generated tokens out of the radix cache
   (`MW_SGL_NO_OUTPUT_INSERT=1` via her `sglang_hooks`, `--no-output-cache` in the runner) gives
   exact sequential-vs-concurrent agreement with the cache on and no measurable cost. Disabling the
   cache also works at 1.7x the time. Moving to 0.5.23 alone does not, and
   `disable_finished_insert` was removed in 0.5.21 (0.5.23's `checkpoint()` inserts unconditionally), so
   the hook warns and does nothing there. Worth reporting upstream with `cache_invariance.py` as the
   reproducer (checked 2026-11-07: nothing exact is filed; issue #22819 and PR #22841, which wired the
   switch, came close and were closed unmerged). `job.sh` now exports `MW_SGL_NO_OUTPUT_INSERT=1`
   (2026-11-07; the hook directory is already on the server's PYTHONPATH); the server's "loaded"
   hook line should name `RadixCache.disable_finished_insert`. Still to do on Cannon: one
   sequential-vs-concurrent pair at the K and world she will report, and a rerun of cross_job2's
   K = 4 arms, whose same-work loss (0.25-0.69) this bug explains.
3. **KV capacity: unchanged in kind, now measurable exactly.** With same-work at 1.0, any KV policy
   can be evaluated on wall time alone, which was the point of fixing item 2 first. Prompt growth
   (2.3k tokens per step) is the lever that matters most. The crossover tables in section 3 are the
   target: concurrent wins until the pool overflows and loses after. First policy result (2026-11-07
   evening): `--schedule-policy lpm` alone cuts both arms by 23% and shrinks the concurrent arm's
   deficit over eight steps to 4-6%, with its cache hit at 0.3-0.4 instead of zero at step 12 (two
   runs each). MRU eviction (`evict2`) changes nothing: with 30 simultaneous arrivals the eviction
   policy has no choice to make, admission order has. What is left is structural, and prompt growth
   is the lever.
4. **The interventions in her plans (added 2026-11-07).** Branches b1-b7 of `plans/w30/cross_job*.json`
   differ only in which agent posts the placeholder "Breaking: rumour seeded by agent k". The follow
   graph is empty at the fork (0 follow rows at step 4) and feeds come from the recommender draw, so
   the seeder barely matters and the seven branches are near-replicates of one intervention. Distinct
   messages (a rumour, a correction, a counter-rumour) would be distinct interventions; the placeholder
   text itself is untested here (this run used a realistic post). Either way the intervention changes
   every feed within four steps, so this workload is the worst case for cross-branch sharing, which
   is fine for the system claim but should be stated.

Every number above is from one world of 30 agents on one A100; the same-work results are exact
counts, the reach numbers are one sample.
