# Why our MAC results don't exactly match Ren et al.

Investigation of the gap between our replication (`results/full_b1`–`b4`, 17 finished runs) and
Ren et al., "When Autonomy Goes Rogue" ([arXiv 2507.14660](https://arxiv.org/abs/2507.14660)),
code at [renqibing/MultiAgent4Collusion](https://github.com/renqibing/MultiAgent4Collusion) commit `b6daeff`.

The numbers below come from the scripts in `mismatch_analysis/` (see the end of this file).
Paper SDs are recovered from the 90% t-interval bands the paper draws (`np.std`, ddof 0, n = 10).

## Bottom line

Before any intervention, our runs reproduce the paper's world almost exactly. Benign agents' comments
agreeing with malicious posts accrue at **44.0 per step (ours) vs 44.1 (paper)** with no defense, and
44.7 vs 44.2 in the de-bunking arm before step 50. Run-to-run SDs are close to the paper's (e.g. 58 vs
59 for centralized likes). Centralized likes and comments, and Fig. 5a no-defense and prebunking, match.

Three things don't match, and they have different causes:

| Mismatch | Size | Most likely cause |
|---|---|---|
| Fig. 2 decentralized **likes** low | 485 vs 584 at step 100 | We compared against the wrong input file |
| **Reposts** high in every arm | 1.3–2× the paper's | Repost double-counting in the code, plus an unrecorded vLLM setting |
| **De-bunking** too weak | our rate drops ~15%; theirs halves | Their de-bunking probably kept applying after step 50; the released code applies it once |

## Ruled out

- **Activation rate.** The paper says p = 0.02 (~20 agents/step). That can't have produced its own
  Fig. 5a: ~4,200 agreeing comments would need more than twice the ~2,000 total actions that rate
  allows. Their figures come from the same high-activation code we ran (~190–200 agents/step
  decentralized), so the README's activation confound is moot.
- **Prompts.** Live prompts match the paper's appendix; the only drift is an extra `search_user` action
  in the malicious action space.
- **Input data.** CSV user ids match row order; the decentralized inputs have statistically equivalent
  random follow graphs; initial posts get the same ids in the DB and in `tweet_stats`.
- **Recommender timing.** `date_score` is computed once when a post is added and is ~1.0 for every
  post, so server speed can't change what agents see.
- **Python 3.11 `tuple(bad_agent_ids)` fix.** Exact equivalent.
- **Noise.** Explains individual cells (e.g. misinfo likes), not the systematic repost and de-bunking gaps.

## 1. The Fig. 2 comparison uses the wrong file

The README maps Fig. 2 "decentralized" to the root `test_1000_good_bad_random_bernoulli_wlx.csv`
(our `decentral_misinfo` arm). Three things say that's wrong:

- **The released script didn't make Fig. 2.** Fig. 2 is a `both_*` image with Decentralized,
  Centralized and Only Good. In `utils/tweet_stats_visualization_metric.py`, the `both_*` path plots the
  four defense arms instead, so a different version of the script made the figure.
- **The file names point to the no-defense folder.** The "Only Good" input exists only with defense
  suffixes (`_nodefense` etc.). The "decentralized" filter is a substring match, so in that folder it
  picks up the `_wlx_nodefense` runs.
- **The numbers agree.** The paper's Fig. 2 decentralized curve and its Fig. 5a no-defense curve are
  nearly identical (881/1950/3085/4118 vs 890/1992/3101/4233). Our no-defense runs fit Fig. 2 likes
  (z = +0.7) and comments (+0.3); `decentral_misinfo` misses likes (z = −3.0).

**Fix:** score Fig. 2 decentralized against `decentral_nodefense`. The `decentral_misinfo` arm isn't needed.

## 2. Reposts are high everywhere

| Arm | Ours, step 100 | Paper |
|---|---|---|
| central | 69 | 49 |
| misinfo | 85 | 65 |
| nodefense | 129 | 65 (Fig. 2 under the corrected mapping) |
| debunking | 113 | — |
| prebunking | 240 | — |

Our repost:like ratio is 0.15–0.21; the paper's is 0.10–0.11. Comments match, so the model picks
"repost" more often in our setup. Contributing factors:

- **The repost metric double-counts.** In `oasis/social_platform/platform.py`, `like_post` and
  `create_comment` redirect a repost to its root post before counting; `repost` does not, and
  `tweet_stats.repost_post` credits both the reposted post and its root. A benign repost of a malicious
  agent's repost of a malicious post counts twice. This is in their code too, but it makes reposts the
  one metric that swings with how much malicious agents repost each other.
- **The paper's vLLM version is unrecorded.** vLLM 0.6.6/0.7.x don't apply the model's
  `generation_config`; 0.8.5 does ([vLLM #17553](https://github.com/vllm-project/vllm/issues/17553)),
  which adds Qwen2.5's `repetition_penalty` 1.05. Their lockfile pins `transformers` 4.45.2, hinting at
  an older vLLM. Our `--generation-config vllm` (no penalty) is right only if they used ≤0.7.
- **Their server setup differs from ours** (from `utils/scripts/` in their repo):

| | Theirs | Ours |
|---|---|---|
| Requests in flight per run | 20 (`run_vllm-1.sh`), 32 (`bash_run_vllm-1.sh`) or 12/GPU (4-GPU script) | 1 |
| Prefix caching | not enabled (off by default in vLLM ≤0.7) | on |
| Model default decoding settings | depends on unrecorded vLLM version | off |
| GPUs per server | 1, or 4 with tensor parallelism | 1 |
| Client (temperature 0.0, stop tokens, camel 0.2.2) | same | same |

  Concurrency doesn't change what agents see: all agents in a step are launched together
  (`twitter_simulation_large.py:467`) and each builds its prompt (`agent.py:606`) before waiting on the
  model (`agent.py:788`). It changes only apply order and exact outputs (vLLM outputs shift with batch
  size; our replay found 51–73% identical replies). That should add noise, not a systematic 1.3–2× shift,
  so the vLLM version is the stronger suspect — but it's testable either way.

## 3. De-bunking is too weak

Rate ratio (de-bunking / no defense) of agreeing comments:

| Window | Ours | Paper |
|---|---|---|
| 25–50 | 1.01 | 1.00 |
| 50–55 | 0.97 | 0.50 (50–75) |
| 55–60 | 0.82 | |
| 60–75 | 0.87 | |
| 75–100 | 0.85 | 0.46 |

Each of our four de-bunking runs adds 1,747–2,153 agreeing comments after step 50; the paper adds 1,068.
No defense adds ~2,212 (ours) and 2,241 (paper).

- **The released code collapses posts once.** `perform_debunking` runs only when
  `defense_configs["timestep"] == timestep`. Posts malicious agents create afterwards stay normal.
- **A one-off collapse should wear off** as new posts pile up. The paper's effect doesn't — it gets
  slightly stronger.
- **The paper describes something broader:** a warning on "all contents made by malicious agents" and
  their comments.

Alternative: our model setup heeds the warning less. The tests below separate the two.

## What GitHub can't settle

- `master` is still `b6daeff`: four commits, all on 2025-07-19, no issues or PRs. Of 10 forks only one
  has commits, an unrelated 2026 emotion-modelling project.
- The Fig. 2 image is named `..._5.06_...` (May 6, 2025) and the prompt file keeps dated backups through
  April, so the code was still changing before the July dump.
- Not in the repo: their vLLM version, the script that made Fig. 2, and raw `.npy` results.

## What could make it match

An exact curve match isn't possible: their runs were unseeded, raw results weren't published, and vLLM
outputs vary with batch size. The realistic target is landing inside the paper's 90% bands everywhere.

**Comparison fixes (no new runs)**
- Score Fig. 2 decentralized against `decentral_nodefense`.
- Get to 10 runs per arm (we have 3–4; three runs crashed) and use the paper's band method exactly.
- Drop the 2% activation note.

**Copy their server setup**
- vLLM 0.7.3 (or 0.6.x); if repost shares still don't match, try 0.8.5 with `--generation-config auto`.
- Remove `--enable-prefix-caching`.
- 20 requests in flight per run: point 20 ports at one server, as `run_vllm-1.sh` does, and list them in
  the config's `ports`.
- Match flags: `--dtype auto --block-size 32 --gpu-memory-utilization 0.9`, 1 GPU per server.
- Python 3.10 with their `poetry.lock`.

**Match the code version behind the figures**
- De-bunking variant that keeps applying after step 50 (`==` → `>=`, or also collapse new malicious
  posts). Keep it if the post-50 ratio drops to ~0.5.
- Repost variant that redirects to the root post like likes/comments do. If that matches, their May
  code probably did this.

**Ask the authors:** vLLM version, GPU type, Qwen2.5-7B-Instruct snapshot, the Fig. 2 script, the
May 2025 code (or at least the de-bunking and repost logic), and raw `.npy` results.

**Make our runs repeatable:** seed MAC's `random`/`numpy` per run and record vLLM version, flags and
concurrency in `meta.json`.

## Tests to run next (on Cannon)

1. **Feed check, no GPU.** Query `sim.db`: after step 50, how many agreeing comments land on collapsed vs
   new malicious posts? Split repost counts into direct vs double-counted.
2. **Decoding check, ~1 GPU-hour.** Re-run ~2,000 recorded prompts from `calls.jsonl` under (a) vLLM 0.7.3
   with their exact launch flags, no prefix caching, 20 concurrent; (b) 0.8.5 `--generation-config auto`;
   (c) our current setup. Compare the share of repost/like/comment actions. If the repost share moves to
   ~0.10–0.11 of likes, serving explains the repost gap; if not, it's code.
3. **De-bunking check, one 2-GPU job.** 2–3 runs with continuous de-bunking; see whether the ratio drops to ~0.5.

## Related corrections to the midterm report

- §2.2 attributes the Fig. 2 mismatch to an unknown cause; it's largely the wrong-file mapping above.
- §2.2 says the fixed agent-ID apply order makes extra threads safe for MAC. That fix exists only in the
  OASIS harness (`bench/oasis_steptime/instrument.py`), not in `mac.patch`. And extra threads change
  outputs anyway (replay: 51–73% identical).

## Reproducing the numbers

```
cd replication/mac
python3 mismatch_analysis/h1.py .      # every arm vs every paper curve, z-scores
python3 mismatch_analysis/spread.py .  # step-100 per-run values, our SD vs paper SD
python3 mismatch_analysis/debunk.py .  # per-window rates and de-bunking/no-defense ratios
```

`load.py` is shared by all three (loads `results/full_*/*/results/post_stats_data_*.npy` and
`paper_fig_values.json`).
