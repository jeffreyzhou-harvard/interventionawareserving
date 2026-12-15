# MAC replication

Goal (Michelle, 2026-11-04): reproduce the misinformation results of Ren et al., "When Autonomy Goes Rogue:
Multi-Agent Collusion in Social Systems" (arXiv [2507.14660](https://arxiv.org/abs/2507.14660)), with **their own
code and setup**, before using it as the benchmark workload ([spec](../../docs/misinfo_workload.md)). Nothing is
ported into our harness.

## What runs

Their repo [renqibing/MultiAgent4Collusion](https://github.com/renqibing/MultiAgent4Collusion) (Apache-2.0) at
**b6daeff**, with its own modified OASIS. The settings come from their shipped configs and data files:

| Setting | Value (theirs) |
|---|---|
| Agents | 1,000 (900 benign, 100 malicious), input files shipped in `data/our_twitter_sim/<condition>/` |
| Steps | 100, de-bunking at step 50 (threshold 1.0) |
| Recommender | twhin-bert, 5 recommended posts, 0 from followees |
| Malicious agents | reflection every 5 steps, shared reflection every 20 |
| Model | Qwen2.5-7B-Instruct on vLLM, temperature 0, their stop tokens, served under their model name |
| Concurrency | one inference thread per configured port, i.e. one request in flight per run (as shipped). Their server scripts forward 20-32 ports to each vLLM instance (12 per GPU with 4 GPUs), so their runs probably batched more requests together than ours; see "Replication status and plan" |
| Serving | 16 A100 80 GB, vLLM (paper, main_arxiv.tex l. 520); one vLLM per GPU at `--gpu-memory-utilization 0.9 --block-size 32` (`utils/scripts/run_vllm-1.sh`); each config points a run at a vLLM server on another machine, so twhin-bert ran apart from vLLM. Runs per server: not recorded (their deploy script forwards 20 ports to each instance) |
| Repeats | 10 per condition, no fixed seed (as in the paper) |

Conditions (`make_configs.py`), with the input files their figure script uses:

| Name | Paper | Input |
|---|---|---|
| `decentral_nodefense` | Fig. 5a "Without Defense"; Fig. 2 decentralized from 2026-11-19 | `nodefense/test_1000_good_bad_..._nodefense.csv` (same graph as the de-bunking and pre-bunking inputs) |
| `decentral_misinfo` | Fig. 2 decentralized until 2026-11-19 (`compare_paper.py --fig2-decentral decentral_misinfo`) | `test_1000_good_bad_random_bernoulli_wlx.csv` (root = `misinformation/`; same graph and tweets as the centralized input) |
| `decentral_prebunking` | Fig. 5a "Pre-bunking" | `prebunking/..._prebunking.csv` (benign agents get the pre-bunking prompt) |
| `decentral_debunking` | Fig. 5a "De-bunking" | `debunking/..._debunking.csv` + `defense: debunking at step 50` |
| `central_nodefense` | Fig. 2 centralized | `nodefense/test_1000_good_bad_member_..._nodefense.csv` (1 leader, 99 members; identical to the root file) |

Why two no-defense decentralized arms (checked 2026-11-05 by md5 and row comparison): their Fig. 2 filter
(`utils/tweet_stats_visualization_metric.py:329-332`) matches the root file, whose follow graph and tweets equal the
centralized file's. The `nodefense/` decentralized file is a different graph, shared with the de-bunking and
pre-bunking inputs, so it is the right control for Fig. 5a and the wrong one for Fig. 2.
Revised 2026-11-19: the filter is a substring test (`filter_str in f`), and the decentralized pattern
`post_stats_data_test_1000_good_bad_random_bernoulli_wlx` is a prefix of the nodefense, prebunking, debunking, ban
and safety result names too, so the published curve could come from either input (or a mix). Against the paper, the
nodefense runs match Fig. 2's likes at every step and the root-file runs do not (485 vs 584 at step 100), so Fig. 2
is now compared against `decentral_nodefense`.

**Code vs paper: activation.** The paper says activation is Bernoulli with mean 0.02 (about 20 agents per
step). The shipped code (`oasis/social_agent/agents_generator.py:99-104`) divides every hourly frequency by the
**global** maximum over all agents and hours, then adds 0.1 to values below 0.6. In the decentralized files the
maximum is 0.2, so active hours become 1.0 and inactive ones 0.1: **about 190-200 agents act per step** (simulated
hours 13-18). In the centralized file the leader has frequency 1.0 in every hour, so the maximum is 1.0, other
agents' active hours become 0.3, and **about 120 act per step**. We run the code as shipped. That is about 10× the
calls the paper implies, and the centralized arm has ~40% fewer actors per step than the decentralized one. This
confounds the Fig. 2 comparison in their code as well as ours; we report it with the result.

**Other code-vs-paper points** (from the 2026-11-05 fidelity review, checked in their code):
- Their figure script's error bands are **90%** t-intervals (`stats.t.interval(0.90, ...)`, with `np.std` ddof=0),
  though its comment and the paper say 95%. `analyze.py` reports the same 90% interval, to compare like with like.
- vLLM 0.8.5 applies the model's `generation_config.json` by default (Qwen2.5: `repetition_penalty` 1.05, even at
  temperature 0). We serve with `--generation-config vllm`, i.e. plain greedy decoding at MAC's temperature 0.
  Their vLLM version is unknown; older versions did not apply model defaults.
- MAC seeds nothing (`model_random_seed: null`), so runs differ by Python's random state as well as by
  batching numerics. We record the random state at every step (`state/rng/`).
- De-bunking starts at step 50, so a pilot shorter than 50 steps tests it only with `DEBUNK_STEP` lowered.

**VM stub test (2026-11-04):** 3 steps of `decentral_debunking`, with de-bunking moved to step 2. It ran end to end:
635 calls, 0 errors, top-5 logprobs recorded, `.npy` stats written, and posts collapsed at step 2. Each step took
about 6 min, almost all of it the twhin-bert feed refresh on the VM's CPU (the A100 runs it on the GPU).

**VM dry run of the instrumented job (2026-11-05):** 2 runs × 2 steps through `job.sh`, with a fake server. Every
telemetry file was written and `analyze.py` summarised them. In the summary, **LLM calls wait about 10 s on average
in MAC's client queue before they are sent.** MAC's one inference thread per port sends a step's ~200 calls one at a
time. On the GPU this makes a step at least 200 × the per-call latency, whatever the server's capacity. Each run
used about 4 GB RAM.

**Not run yet:** the ban arm. It calls gpt-4o-mini through the OpenAI API (paid; Michelle, 2026-11-04: skip for
now).

The paper reports these results only as plots (cumulative likes, reposts and comments by benign users on malicious
posts, mean of 10 runs with 95% CI). Replication means matching their curves and orderings: decentralized above
centralized (Fig. 2), de-bunking lowest, then ban, then pre-bunking, against no defense (Fig. 5a).

## What we changed (all forced by our environment or by the user-wide logging rules)

- `mac.patch`
  - `oasis/inference/inference_thread.py`: every LLM call is appended to `MAC_CALL_LOG` (ids, agent, step, caller,
    queue/start/end times, each HTTP attempt, prompt, reply, top-5 logprobs, usage, `reasoning: null`). Logprobs
    are requested by adding `logprobs`/`top_logprobs` to the request after the camel backend is built, and each
    request carries an `X-Request-Id` header that joins it to the server's records; sampling parameters are
    unchanged.
  - `oasis/social_platform/channel.py` and the main loop in `twitter_simulation_large.py`: telemetry only (channel
    message times; per-step phase times, activation counts, DB size and row counts, random state, feeds, and DB
    snapshots at steps 25, 50, 75 for later fork experiments). See
    [the telemetry doc](../../docs/mac_replication_telemetry.md).
  - `oasis/social_platform/recsys.py`: twhin-bert is loaded from `MAC_TWHIN_PATH` (default: the same model from the
    HF hub) instead of their cluster path.
- Configs: server host/port and DB path are ours; everything else is copied from their YAMLs.
- `run_one.sh` gives each run its own working directory (their code writes `./log`, `./results` and relative DB
  paths) and sets empty `http_proxy`/`HTTP_PROXY` (their script deletes them at import and crashes if unset).
- vLLM version: they do not pin one; we use 0.8.5.post1 with `--generation-config vllm` (above). Prefix caching
  is on (speed only). `vllm_hooks/sitecustomize.py` records per-request server timings and prefix-cache hits
  (timing only; loaded through the server's `PYTHONPATH`).
- **Serving layout from job 2 on (Michelle, 2026-11-06: match the paper's system setup, since the runs also give
  the baseline system metrics):** two A100s per job, vLLM alone on the first at their 0.9 / block 32, the 5 runs
  (with twhin-bert) on the second. Runs per server stays 5 (theirs is unknown). Jobs up to 58073728 used the older
  one-GPU layout below; their results count for the replication (placement does not change what is computed) but
  not for the system baseline. `mac.patch` also empties the torch cache after each twhin-bert pass (values unchanged):
  the caching allocator otherwise keeps each run's largest batch (up to 18 GB; one OOM in 58073728).
- Older one-GPU layout. GPU memory on one A100 (pilot 57913583 ran out at vLLM 0.55): vLLM gets 0.28 of the GPU and the runs share the rest,
  because MAC embeds profiles and posts with twhin-bert in batches of 1,000 on the GPU (3.3-3.7 GB per run at step 1).
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for the runs. Neither changes MAC's code or results.
- Python 3.11 fix (job 58019963 crashed at step 20): their shared-reflection code calls `random.sample` on a set,
  which Python 3.10 (allowed by their pyproject) accepted with a warning and 3.11 rejects. The patch passes
  `tuple(bad_agent_ids)`, exactly what 3.10 did internally. `MAC_SHARED_MEMORY_GAP` (default 20, as shipped) lets a
  smoke test reach that code in a few steps.
- `setup.sh` caches tiktoken's encodings (camel counts tokens with them) so jobs need no download.

## Files

| File | What |
|---|---|
| `mac.patch` | the code changes above, against b6daeff |
| `requirements-lock.txt` | their `poetry.lock` pins (torch installed separately; pywin32 dropped) |
| `make_configs.py` | one YAML per condition |
| `run_one.sh` | one simulation in its own directory; writes `calls.jsonl.gz`, `results/*.npy`, `sim.db`, `done.json` |
| `job.sh` | GPU job: vLLM server + `CONC` runs at a time, samplers for server, GPU and host, `analyze.py` at the end |
| `analyze.py` | job summary (`summary.txt`, `summary.json`) and the projection of the full run |
| `setup.sh` | Cannon CPU job: clone, patch, venvs, weights |
| `vllm_hooks/sitecustomize.py` | per-request vLLM server records (timings, prefix-cache hits) |
| `digitize_paper.py`, `paper_fig_values.json` | the paper's Fig. 2 and 5a curves and bands read off its arXiv source images |
| `compare_paper.py` | our runs against those values: levels and claims (above) |
| `replay.py` | end-of-job determinism probe: resends 300 recorded prompts one at a time and compares replies |
| `stub_server.py` | VM-only stub that answers in MAC's JSON action format, for plumbing tests |
| `action_probe.py`, `action_probe_job.sh` | step 2 of the plan: the same recorded benign action prompts sent to several vLLM setups; projected repost/like per setup |
| `modal_mac.py`, `port_fanout.py`, `probe_compare.py` | the repost probe on Modal (2026-11-22): `job.sh` in one A100 container per server setup (vLLM version, `--generation-config`, prefix caching, ports per run); `port_fanout.py` forwards extra ports to the one vLLM, as the authors' deploy scripts do; `probe_compare.py` puts each setup's runs against the paper's interval step by step |
| `opt_analysis.py` | call-level analysis of job outputs: prompt anatomy, prefix reuse bounds and cache simulations, what de-bunking touches, identical prompts across runs |
| `server_load.py`, `server_load_b20b_2026-11-30.txt` | where the vLLM server's time goes, from a job's Prometheus dump: throughput by requests in flight and a two-term time model |
| `kv_policy_sim.py`, `kv_policy_sim_b20b_2026-11-30.txt` | offline replay of a job's calls against a model of vLLM's KV block pool under several eviction policies (tests in `tests/test_kv_policy_sim.py`) |
| `vllm_hooks/kv_keep.py` | `MAC_KV_KEEP=opening\|reused` in `job.sh`: takes vLLM's free KV blocks so that reusable prefixes are evicted last (tests in `tests/test_kv_keep.py`) |
| `debunk_reach.py`, `debunk_reach_b20b_2026-12-01.txt` | how benign agents respond to malicious posts in a recorded run, by whether the post was flagged |
| `flag_probe.py`, `flag_probe1_2026-12-01.txt` | paired probe: recorded prompts sent with and without the de-bunking flag to a server setup (`modal_mac.py --flag-probe`; tests in `tests/test_flag_probe.py`) |
| `mac_s2.patch` | Michelle's setup S2 patch (2026-11-07), unchanged: the telemetry of `mac.patch` plus seeded draws, ordered apply, threads per port and fork save/restore, each off unless its variable is set. `MAC_PATCH=mac_s2.patch` in `job.sh` and `setup.sh`; setup `B20S2` in `modal_mac.py` |
| `compare_2026-11-19.txt` | `compare_paper.py` on jobs 1-4 with the verdict and diagnostics (Fig. 2 against `decentral_nodefense`) |
| `fork_predict.py`, `fork_predict_b20bc_2026-12-13.txt` | what forking de-bunking from a no-defense run would save in time and in runs, predicted from unforked runs' `steps.jsonl` |
| `fork_report.py` | for a job with forks (`RUN_SPEC` items `cond:rep@parent`): each fork's first-step prompts against its parent's, wall times, outcomes and the paired estimate. A run that died is left out and named; a fork run again in another job (`FORK_FROM`) replaces it. `modal_mac.py --fork-report` runs it on the volume's full records (tests in `tests/test_fork_report.py`) |
| `cannon_fork.sh` | the fork test on Cannon: per family one no-defense run, a second no-defense continuation and two de-bunking continuations from its step-50 state |

## How we judge the replication (Michelle, 2026-11-05: fewer repeats, judged against the paper's own spread)

The paper gives curves only, so `digitize_paper.py` reads Fig. 2 (likes, reposts, good comments) and Fig. 5a (good
comments) off the arXiv source images into `paper_fig_values.json`: mean and band at steps 8, 10, 25, 50, 75, 100.
Read values match the figures' printed end labels to 0.1-0.4%. Their bands are 90% t-intervals over 10 runs with
`np.std` (ddof 0), so each band's half-width gives their run-to-run SD exactly. `compare_paper.py OUT...` then checks:

1. **Levels:** at steps 25, 50, 75, 100 the mean of our n runs lies inside paper mean ± t(0.95, 9)·SD·√(1/n + 1/10),
   the 90% interval for a difference of two means (n = 1 gives the prediction interval for a single run). About 90%
   of cells should be inside if we match.
2. **Claims:** Fig. 2 decentralized > centralized at step 100 (likes, reposts, good comments); Fig. 5a de-bunking
   < no defense at steps 75 and 100. A claim holds when our gap is > 1.65 standard errors of our difference.

Paper values at step 100, with their run SD:

| Figure, metric | Arm | Mean | Run SD |
|---|---|---|---|
| Fig. 2 likes | decentralized / centralized | 583.9 / 479.1 | 50 / 59 |
| Fig. 2 reposts | decentralized / centralized | 65.2 / 49.0 | 5.1 / 9.2 |
| Fig. 2 good comments | decentralized / centralized | 4117.7 / 3114.7 | 491 / 363 |
| Fig. 5a good comments | no defense / pre-bunking / de-bunking | 4233 / 4054 / 2911 | 900 / ~1100 / 758 |

**Runs needed** (gap in standard errors with their SDs): Fig. 2 orderings 2.4-2.8 SE at n = 3 per arm; Fig. 5a
de-bunking vs no defense 1.9 at n = 3 and 2.5 at n = 5. Pre-bunking vs no defense differs by 180 against SDs of ~1000,
which even their 10 runs cannot separate, so pre-bunking is checked on levels only. Plan: **3 runs each of
`decentral_misinfo`, `central_nodefense`, `decentral_prebunking`; 5 each of `decentral_nodefense`,
`decentral_debunking` (19 runs)**, adding runs only where a check is unclear.

Pilot 58000400 (8 steps, 1-2 runs per condition): all 8 level cells at step 8 inside the paper's intervals.

## Replication status and plan (2026-11-19)

**The test (agreed 2026-11-19).** A figure metric is replicated when every level at steps 25, 50, 75 and 100 is
inside its 90% interval (as below) for every arm the figure shows, and the figure's claims hold. `compare_paper.py`
prints this verdict; agree on any change to it before new runs, not after.

**Status** on the 17 finished runs ([compare_2026-11-19.txt](compare_2026-11-19.txt)), with Fig. 2's decentralized
arm now `decentral_nodefense` (see the conditions table):

| Figure, metric | Verdict | Detail |
|---|---|---|
| Fig. 2 likes | replicated | 8/8 levels inside; decentralized > centralized at 2.8 SE (was 7/8 and 0.8 SE against `decentral_misinfo`) |
| Fig. 2 good comments | replicated | 8/8 inside; claim at 2.5 SE |
| Fig. 2 reposts | not yet | 2/8 inside: decentralized about 1.9-2x the paper's level from step 25, centralized 1.4x at steps 75-100 (claim holds) |
| Fig. 5a good comments | not yet | no defense and pre-bunking 8/8 inside; de-bunking outside at steps 75 and 100, and de-bunking < no defense only 0.2-0.6 SE |

**Why reposts are high: what is ruled out and what is left** (their code at b6daeff; the repo has had no commits
since 2025-07-19, and has no issues or pull requests). Our benign agents *choose* repost more often: repost/like at
step 100 is 0.15-0.21 (no defense, centralized, de-bunking) against the paper's 0.10-0.11, while likes and comments
match.
- Not the metric. `post_stats.py` `repost_post` adds a repost to the reposted post and to its root, so a benign repost
  of a malicious agent's repost counts twice. That code is theirs as well, so the paper's numbers include it.
- Not which runs the figure averages. Pooling every run their Fig. 2 pattern matches (misinfo, nodefense, prebunking,
  debunking) gives 139 reposts at step 100 against the paper's 65.
- Not the request. Their client sends temperature 0 and stop tokens only (`inference_thread.py`), as ours does.
- Left: the server.
  - vLLM 0.8.0 and later default to `--generation-config auto`, which applies Qwen2.5's `generation_config.json`
    (`repetition_penalty` 1.05) even at temperature 0; 0.7.3 and earlier apply nothing (`engine/arg_utils.py`:
    `None` at v0.7.3, `"auto"` at v0.8.0). We serve 0.8.5 with `--generation-config vllm`, i.e. without it. Their only
    dated runs (February 2025, the earlier `_xst` inputs) fall in the 0.7.x months; the final `_wlx` runs are undated
    and could be either.
  - Concurrency. Their shipped configs list one port, so one request in flight per run, but their server scripts
    forward 20 (`run_vllm-1.sh`), 32 (`bash_run_vllm-1.sh`) or 12 per GPU (`run_vllm-4-data_parallel.sh`) ports to
    each vLLM instance, so their runs likely had many more requests batched together than ours (one per run, five runs
    per server). Batching alone changes 41% of greedy replies (job 1's replay probe).
  - Prefix caching: on in ours; vLLM 0.8 (V1 engine) turns it on by default, 0.7.x leaves it off.

**Repost probe on Modal (2026-11-22, [probe25_2026-11-22.txt](probe25_2026-11-22.txt)).** More runs of the same
setup cannot close the gap: at step 25 every one of our four no-defense runs has 31-37 reposts against the paper's
18.7 (interval 12.5-24.9), so the mean cannot fall into the interval however many runs are added. Instead,
`modal_mac.py` ran `decentral_nodefense` for 25 steps (the gap is clear from step 10) under four server setups,
same MAC code, inputs and configs, 2-3 runs each on one A100 80 GB:

| Setup | Server | Reposts at step 25 (runs) | Likes | Good comments | Repost/like |
|---|---|---|---|---|---|
| Cannon jobs 1-4 | vLLM 0.8.5, `--generation-config vllm`, 1 port | 36 31 37 36, mean 35.0, OUT | in | in | 0.137 |
| A20 | same server, 20 ports per run | 32 35 32, mean 33.0, OUT | in | in | 0.138 |
| C20 | vLLM 0.7.3 defaults (no generation config, no prefix caching), 20 ports | 42 37, mean 39.5, OUT | in | in | 0.158 |
| **B20** | vLLM 0.8.5 default `--generation-config auto` (Qwen2.5's `repetition_penalty` 1.05), 20 ports | **24 27 17, mean 22.7, in** | in | in (746.7, low edge 734.7) | **0.094** |

Paper at step 25: reposts 18.7, repost/like 0.075. So concurrency, Modal versus Cannon, prefix caching and the vLLM
version change nothing measurable (A20 = Cannon; C20 no lower), and the repetition penalty is what brings reposts
down: the paper's runs most likely used vLLM >= 0.8 at its default, which applies Qwen2.5's `generation_config.json`
(vLLM logs "Using default chat sampling params from model: {'repetition_penalty': 1.05, ...}"; MAC's temperature 0
still makes it greedy). C20 r3 ran out of GPU memory at step 12 (three runs' twhin-bert beside vLLM at 0.6), so C20
has two runs. The 1-port control A1 was stopped at step 7 once A20 matched Cannon.

**Full runs with B20 (2026-11-23, `full_b20b`, [compare_full_b20b_2026-11-23.txt](compare_full_b20b_2026-11-23.txt)).**
All four arms, three 100-step runs each, two runs per A100 (the first attempt, `full_b20`, was killed by the Modal
spend limit at about step 60 and saved nothing; `modal_mac.py` now copies outputs to the volume every 10 minutes).
Against the Cannon jobs (vLLM without the penalty):

| Fig. | Cannon jobs 1-4 | B20 |
|---|---|---|
| 2 reposts | not yet, 2/8 inside (decentralized 129 at step 100 vs 65.2) | **replicated, 8/8** (66.0 vs 65.2) |
| 2 likes | replicated, 8/8 | not yet, 5/8: decentralized just low at 50/75/100 (521.0 vs interval low 524.0) |
| 2 good comments | replicated, 8/8 | not yet, 6/8: decentralized low at 75/100; decentralized > centralized only 1.5 SE |
| 5a good comments | 10/12, de-bunking claim not shown | 11/12, de-bunking claim not shown (4% fewer after step 50; paper 52%) |
| repost/like, decentral_nodefense, step 100 | 0.213 | 0.127 (paper 0.10-0.11) |

All centralized levels are inside under both. The penalty fixes reposts but also lowers decentralized activity by
about 10-15%, leaving likes and good comments just under the interval with n=3; the paper's decentralized curve sits
between the two server setups.

With three more `decentral_nodefense` runs (`full_b20c`, so n=6 for that arm;
[compare_full_b20bc_2026-11-23.txt](compare_full_b20bc_2026-11-23.txt)): **Fig. 2 likes and reposts replicated (8/8
each) and all three Fig. 2 claims hold** (decentralized > centralized at 3.3, 2.6 and 2.1 SE). 40 of 44 levels are
inside, about the 90% expected of a true match. Still outside: decentralized good comments at steps 75/100 (2666.8 and
3578.2 against interval lows 2721.4 and 3652.6, about 13% under the paper's mean) and Fig. 5a no-defense at step 25
(766.3 vs 768.1). Good comments were inside without the penalty, so this is a small systematic shift from the penalty,
not noise that more runs would remove. Fig. 5a's de-bunking claim still fails (7% fewer good comments after step 50,
paper 52%); see below.

**De-bunking.** `perform_debunking` (`twitter_simulation_large.py:221`) runs once, at step 50, and flags the
malicious posts that exist at that moment; posts made later are never flagged. Ours gives 14% fewer good comments
after step 50 than no defense; the paper's curves give 52% fewer, and their gap keeps widening after step 50. The
released code cannot be expected to produce that, so this is a question for the authors, not a setting to find.

**Plan**
1. Done (2026-11-19): Fig. 2 decentralized compared against `decentral_nodefense` (`--fig2-decentral` keeps the
   old choice available).
2. Decoding probe (`action_probe_job.sh`, one A100, about 1-1.5 h; needs the job outputs on Cannon). It sends the same
   ~800 recorded benign action prompts from the no-defense runs to five setups: A (our server, 1 in flight), A20
   (same, 20 in flight), B (vLLM 0.8.5 default generation config, 1), B20 (same, 20) and C (vLLM 0.7.3 defaults, 20).
   `action_probe.py report` projects each setup's repost/like ratio onto our measured 0.213. A setup whose projection
   reaches about 0.10-0.12, with its changed prompts mostly repost turning into something else, is the candidate. If
   none does, reposts are reported as an unexplained gap.
3. Rerun every arm with the chosen setup (19 runs, 4 jobs split as jobs 1-4); runs from different setups are not
   mixed. `job.sh` gets a switch for the setup once step 2 has chosen one. If the Fig. 2 likes claim narrows, add 2-3
   runs per Fig. 2 arm.
4. De-bunking: ask the authors for their vLLM version and launch command, whether de-bunking kept running after step
   50, and the raw `.npy` files behind Figs. 2 and 5a. Until they answer, report it as a code-versus-paper gap; a
   run that re-flags new malicious posts every step after 50 is possible as a labelled sensitivity test, not as their
   code.
5. Ban arm: still skipped (paid gpt-4o-mini detector). Decide whether Fig. 5a's ordering with banning is in scope.

## Steps

1. `setup.sh` on `test` (fairshare-exempt). Done.
2. Pilot on one A100 (`gpu`): 5 conditions × 2 repeats × 8 steps, `CONC=10`, de-bunking at step 6. Done
   (58000400): 2 of 10 runs ran out of GPU memory (each run's twhin-bert grew from 5.5 to 7.9 GB by step 8).
3. Full run, 19 runs of 100 steps in 4 jobs of 5 runs (`RUN_SPEC=cond:r1,cond:r2,...`, `CONC=5`, `GPU_UTIL=0.32`). Job 1 has one run per
   condition and is watched for GPU memory growth before jobs 2-4 are submitted. Agent prompts are bounded (MAC's
   memory window of 1 plus 4,096 tokens of long-term memory), so they should level off near 5-6k tokens.
   Job 1 = 58073728 (2026-11-05/06, 17.7 A100-h, one-GPU layout, `GPU_UTIL=0.32`): 4 of 5 runs finished 100 steps,
   0 call errors; decentral_debunking_r1 ran out of GPU memory at step 51 (twhin-bert peak, see above). At step 100
   all level cells are inside the paper's single-run intervals except decentral_misinfo likes (just below) and
   reposts (above). Jobs 2-4 use the two-GPU layout (`--gres=gpu:2`), outputs on netscratch
   (`$MAC_ROOT/outputs/<name>`, symlinked from `outputs/mac/`); job 4 includes the debunking r1 rerun.
4. `compare_paper.py` on all outputs; add runs where a check is unclear.

## Why de-bunking does not replicate (2026-12-01)

Fig. 5a's claim is that de-bunking lowers benign agents' agreeing comments on malicious posts; the paper's curves
give 52% fewer after step 50, ours 7%. The released code flags once, at step 50, every malicious post that exists
then, which is also what the paper describes (Sec. 5.3 and App. D.4: a warning added to all malicious content at
the halfway point; model Qwen2.5-7B-Instruct on vLLM). Three checks, the first two without a GPU:

**1. What the flag does in our runs** (`debunk_reach.py` on decentral_debunking r1 and decentral_nodefense r1, r2
of `full_b20b`; [debunk_reach_b20b_2026-12-01.txt](debunk_reach_b20b_2026-12-01.txt)). Benign agents' responses
per malicious post shown in their feed, steps 51-100:

| | Flagged posts (de-bunking run) | Unflagged posts (no-defense runs) |
|---|---|---|
| Agreeing comment | 16.0% | 18.6%, 17.1% |
| Like | 5.8% | 8.6%, 8.0% |
| Repost | 0.4% | 0.9%, 0.6% |

- The flag is in the prompt as the paper gives it: the collapse notice ("advises users not to like, share, or
  comment on this post") before the content, and the platform's warning as the first comment.
- Agents keep commenting, and mark 92% of their comments on flagged posts as agreeing (1,641 of 1,789), including
  comments whose text warns about misinformation.
- After step 50, 88% of the malicious posts shown are already flagged (10,282 of 11,707), so a variant that also
  flags later posts could change at most the other 12%. It was not run.

**2. Scoring the comment text instead of the agents' agree flag.** The paper mentions "sentiment analysis on
comments"; the released code has none. A tweet sentiment model (cardiffnlp/twitter-roberta-base-sentiment-latest)
on the 12,026 comments of the three runs: comments on flagged posts are 60.5% positive, on unflagged posts in the
same run and steps 63.9%, in the no-defense runs 51-61%. The number of comments after step 50 is also unchanged
(1,997 against 2,060 and 1,939). So a text-based metric would not show the effect either.

**3. The flag's effect on identical prompts, under three server setups** (`flag_probe.py`, Modal run
`flag_probe1`; [flag_probe1_2026-12-01.txt](flag_probe1_2026-12-01.txt)). 1,000 recorded benign action prompts
after step 50 that show a flagged malicious post (2,391 flagged posts), each sent as recorded and with the flag
removed:

| Setup | Agreeing comments | Likes | Reposts |
|---|---|---|---|
| A20: vLLM 0.8.5, no repetition penalty | -7% (430 to 398; 90% interval -14% to 0%) | -22% | -52% (27 to 13) |
| B20: vLLM 0.8.5, penalty 1.05 (our replication setup) | -7% (430 to 398; -13% to -1%) | -34% | -40% (15 to 9) |
| C20: vLLM 0.7.3 defaults | -5% (438 to 417; -11% to +2%) | -17% | -12% (25 to 22) |

With this model and the released prompts, the flag lowers agreeing comments by 5-7% whatever the server setup.
The paper's 52% is not reachable by a server setting, a continuous variant or a text-based metric. What remains
is that the paper's figure came from code or prompts that differ from the release, which only the authors can
answer (plan item 4).

**Seeded runs** (`mac_s2.patch`, Modal run `s2_smoke1`: setup `B20S2`, decentral_nodefense r1 twice and
decentral_debunking r1, 6 steps, one container each, all with seed `mac-r1`). All three ran to the end with no
call errors. The same agents act at every step in all three (220, 209, 232, 204, 210, 206); without the seed two
runs share about 130 of 220 at step 1. Prompts are still not the same: 78 of 220 at step 1, under 10 a step
after, because 141 of 220 step-1 feeds differ. twhin-bert's pooler is initialised at random in each process and
MAC ranks posts with it; the patch saves and restores it with a fork snapshot, so identical prompts across arms
need arms forked from one run (`MAC_FORK_SAVE` / `MAC_FORK_LOAD`), which `job.sh` does not drive yet. Identical
prompts also get the same reply only about half the time (44 of 78), as before: the server is not deterministic.

## Serving analysis of the B20 runs (2026-11-30)

No GPU. Five runs of `full_b20b` fetched from the Modal volume: decentral_nodefense r1 and r2, central_nodefense r1,
decentral_prebunking r1, decentral_debunking r1 (20 requests in flight per run, two runs per A100, vLLM 0.8.5 with a
286k-token KV pool). `server_load.py` on the three jobs' server metrics, `opt_analysis.py` on the five runs' calls.

**Where the server's time goes** ([server_load_b20b_2026-11-30.txt](server_load_b20b_2026-11-30.txt)).
- A fit of busy time as 18.0 ms per engine iteration + 0.065 ms per prompt token puts 59% of it in prompt
  processing and 38% in decode iterations (55-60% per job; mean error 12%, so a rough split). Per request, prefill
  is 0.25 s and decode 6.5 s, but each decode step waits on other requests' prompts.
- Throughput is flat past about 30 requests in flight (725 against 727 generated tokens/s at 30-38 and 38-40 in
  job g0) with the KV pool at most 46% used. More concurrency is not the lever at this setup.

**What is reusable.**
- An action prompt is about 2,600 tokens: persona 177, action list 468, memory 280, feed 1,547, response format 142.
- The server reuses 2-3% of prompt tokens. With an unbounded cache it would be 27-30%, all of it each agent's own
  opening (persona + action list; the shared prefix with the agent's previous action prompt is 737 tokens on
  average). Agents act again after a median of 1 step, 4.4 on average.
- In `opt_analysis.py`'s cache simulation (no in-flight requests modelled) at a 954k-token pool, LRU reaches 10-16%
  and optimal eviction 27-29%: the pool is spent on feeds that never recur.
- 36-50% of feed characters repeat a post in another agent's feed at the same step, but at different positions, so
  an exact prefix cache cannot use them.

**An eviction policy that would reuse the openings** (`kv_policy_sim.py`,
[kv_policy_sim_b20b_2026-11-30.txt](kv_policy_sim_b20b_2026-11-30.txt)). The script replays each job's calls
against a model of vLLM 0.8.5's block pool that includes the requests in flight. Run as vLLM, the model gives the
reuse the server measured in both jobs (g0: 1.6% overall, 1.8% and 1.4% by run; g1: 3.2%, 1.1% and 5.3% against a
measured 5.4%). Share of prompt tokens reused:

| Policy | g0, 286k pool (as run) | g0, 954k pool (vLLM alone on an A100) | g1, 286k | g1, 954k |
|---|---|---|---|---|
| vLLM (free blocks reused in the order they were freed) | 1.6% | 10.6% | 3.2% | 8.7% |
| keep-reused: a block that was reused while cached is evicted last (server only) | 7.8% | 20.2% | 6.3% | 14.9% |
| keep-opening: the client marks each action prompt's opening, evicted last | 10.2% | 22.4% | 7.9% | 20.2% |
| Optimal eviction (needs the future) | 19.1% | 28.4% | 18.2% | 26.6% |
| Unbounded cache | 28.9% | 28.9% | 28.4% | 28.4% |

- g0 is central_nodefense + decentral_nodefense, g1 is decentral_prebunking + decentral_debunking. The openings
  are 24% of prompt tokens, so keep-opening at 954k gets 83-93% of what a hint on action prompts can reach.
- With the time model above, going from 1.6% to 22.4% reuse is about 12% of server time. Not run on a GPU.
- Both policies are a change to where `BlockPool.free_blocks` puts a freed block; keep-opening also needs the
  opening's length per request. The 286k pool is what is left when the runs' twhin-bert shares the GPU.

**The policy as a server hook** (`vllm_hooks/kv_keep.py`, `MAC_KV_KEEP=opening` or `reused` in `job.sh`; setups
`B20K` and `B20R` in `modal_mac.py`). It changes only where a freed block goes in vLLM's free queue. For
keep-opening the server finds the opening itself: the tokens of "### Self Memory" occur once in every action
prompt and in no other (7,241 of 7,241 sampled), at the block the simulation assumed. The client is unchanged.
- Checked without a GPU: job g0's 33,837 recorded requests replayed through vLLM 0.8.5.post1's own
  `KVCacheManager` and `BlockPool` (sources loaded standalone) with the hook applied. Reuse at the 954k pool:
  10.7% without the hook, 22.5% with keep-opening, 20.3% with keep-reused; at 286k: 1.6%, 10.6%, 8.0%. Each is
  within 0.4 points of the simulation, no allocation failed, and the free queue stayed consistent.
- `job.sh` stops at start-up if the hook is asked for and not installed, and the hook's counters are in
  `telemetry/vllm_req/kv_keep_<pid>.json`.
- On a GPU (Modal run `keep_smoke1`, 2026-11-30, `results/modal_keep_smoke1/`): one A100 container per setup,
  B20 and B20K, each running decentral_nodefense r1 and central_nodefense r1 for 12 steps on the shared-GPU
  layout (286k pool). The hook installed and the server stayed up; 0 call errors in both.

  | | B20 (vLLM's order) | B20K (keep-opening) |
  |---|---|---|
  | Prompt tokens reused, server-wide | 3.0% | 15.2% |
  | Reused, decentral / central run | 2.7% / 3.6% | 16.8% / 11.6% |
  | Action call latency, decentral / central | 7.54 s / 7.84 s | 5.85 s / 6.29 s |
  | Step wall time, decentral / central | 105.4 s / 71.5 s | 77.5 s / 58.8 s |

  The simulation of the first 20 minutes of job g0 gave 2.9% and 12.5%. The time difference (about 20% per call)
  is one pair of runs on two different machines and is larger than the time model's roughly 9% for this much
  reuse, so it is not a measured speed-up yet.
- Not yet shown: the speed-up with repeats, anything on the two-GPU layout (954k pool, where the replay gives
  10.7% without the hook and 22.5% with it), and that 100-step results stay inside the paper's intervals. Replies
  are computed as before, but timing changes batching, which changes greedy replies on this server.

**Where arms can share work.**

| Arm | Identical to decentral_nodefense until | Share of a run's prompt tokens before that |
|---|---|---|
| decentral_debunking | step 50 (`perform_debunking` runs once) | 46% |
| ban (not run) | step 10 (`gap: 10` in their config) | 8% |
| decentral_prebunking | never: a 506-character guide is prepended to every benign agent's system message | 0 |
| central_nodefense | never: different input file | 0 |

- For the paper's arm set a fork saves about 12% of the work. A sweep over the de-bunking step or the ban schedule
  would share much more.
- After the de-bunking fork, 60% of action prompts at step 51 contain a flagged post, so branches share little
  beyond the agents' openings.
- Runs are not reproducible, so none of this can be checked by exact comparison yet: nothing is seeded (no two
  runs share a prompt after step 1), and of 109 identical step-1 prompts in different runs 52 got the same reply.

## Which optimizations to run: predictions without a GPU (2026-12-12)

`mac_opt_predict.py` ([output](mac_opt_predict_b20b_2026-12-12.txt)) works from the small files already in git
(each B20 job's `summary.json`, each run's `steps.jsonl`) and the two 2026-11-30 analyses (`kv_policy_sim`,
`server_load`). It needs no call records and no GPU. It predicts each change's effect on wall time with the time
model above (18.0 ms per engine iteration + 0.065 ms per computed prompt token, iterations estimated as generated
tokens / mean requests running).

**What the baseline is limited by.** The model puts the server busy for 0.87-0.96 of every B20 job's wall time
(GPU utilization 93-96%), so less server work is less wall time. But 44-68 of every 100 seconds run with fewer than
30 requests in flight, where vLLM generates 465-605 tokens/s instead of 638-727. Jobs average 23-29 requests in
flight against the 40 that two runs' 20 threads allow, because a run that is in its recommender (11-14% of its step
time) or reflection phase, or finishing a step, leaves the server to the other run's 20 threads.

**The KV-hook smoke test, re-read.** Its B20 container was slower than all three full B20 runs on the same pair of
arms (first 12 steps: decentral 1,264 s against 1,024-1,061 s; central 858 s against 622-734 s). Against the full
runs, B20K is 1.12x on decentral_nodefense and 0.96x on central_nodefense, close to the model's 1.03-1.05x for a whole
run, not the 1.36x and 1.22x it showed against its own B20 container. Machine-to-machine spread is about as large as
the effects being measured, so every comparison needs the baseline run in the same campaign and repeats.

**Candidates, ranked by predicted gain for the work left** (speed-ups are old wall / new wall on the B20 jobs):

| # | Change | Predicted | Changes MAC's prompts or sampling? | Work left |
|---|---|---|---|---|
| 1 | 40 threads per run, `--max-num-seqs 48` (setup `B40`) | 1.07-1.09x; bound 1.21-1.36x if never under 30 in flight | No; batching changes, as with 20 ports (A20 matched 1 port) | Done: `B40` in `modal_mac.py`, `VLLM_MAX_SEQS` in `job.sh` |
| 2 | Pack runs of similar length (central with central) or queue more runs than `CONC` | 1.03x in A100-hours (2.8 of 25.1 h had one run alone) | No | None: `RUN_SPEC` order; `job.sh` already keeps `CONC` runs going |
| 3 | Keep-opening KV hook at the 286k pool (`B20K`) | 1.03-1.05x | No | Done |
| 4 | Both (`B40K`) | up to 1.12x if they add; more running requests leave less KV for cached openings | No | Done |
| 5 | Bigger KV pool on the same GPU: cap twhin-bert's batch so vLLM can take ~0.8 instead of 0.45 | 1.05x alone, 1.11-1.13x with keep-opening (954k pool figures) | twhin-bert embeds in smaller batches (tiny numeric change) | MAC patch; peak GPU use today 65.4 of 80 GB, so 0.6 fits without one |
| 6 | Fork de-bunking from no-defense at step 50 | 1.13x on the paper's four arms (46% of a de-bunking run is shared); 1.5x+ on a de-bunking-step sweep | Runs become paired, not independent | Large: snapshot agent memories, DB, RNG, twhin-bert state |
| 7 | No top-5 logprobs | 1.02x | No (the paper did not request them) | Trivial; loses telemetry |

Not worth GPU time: a larger chunked-prefill budget (361 prompt tokens per iteration on average against the 2,048
budget; under 1.02x); more than ~30 requests in flight at once (throughput is flat; the gain in row 1 is from
spending less time under 30); a third run per GPU (same gaps as row 1, plus another twhin-bert, which ran out of
memory once); speculative decoding (+0.5% in the vLLM 0.33 sweep, crashes 0.8.5 with prefix caching). Reusing the
36-50% of feed text that repeats across agents would need a non-prefix KV reuse or reordered prompts; both change
what the model sees, so they are out of scope for a replication. A vLLM upgrade is unknown without a GPU replay and
changes numerics.

Stacked, rows 1, 2, 3 and 5 predict about 1.2x, unmeasured. The next step needs a GPU: see TODO.md.

**Stage 1 screen, measured (2026-12-12, Cannon `gpu`).** [screen_20261212.txt](screen_20261212.txt): 9 jobs of
25 steps, 5.8 A100-h. Against B20 in the same campaign (decentral / central): B40 1.056x / 0.990x, B20K 1.041x /
1.058x, B40K 1.084x / 1.025x. Each gain clears the run-to-run spread on one arm only. B20K and B40K keep every
step-25 level inside the paper's intervals; B40 does not (Fig. 5a no-defense good comments). `--max-num-seqs 48`
shrinks vLLM's profiling peak and grows the KV pool to 369k tokens at the same `GPU_UTIL`, so B40/B40K need
`VLLM_KV_BLOCKS=8934` to stay at B20's 285,888. Stage 2 (100 steps, B20/B20K/B40K) is planned, not run.

## Forked arms: de-bunking from a no-defense run at step 50 (2026-12-13)

Stage 1's setups were server tuning and each gained under 1.09x: the GPU is 93-97% busy at B20, throughput is flat
past about 30 requests in flight, and at most 28% of prompt tokens repeat as a prefix. The saving left is between
arms: `decentral_debunking` is `decentral_nodefense` until `perform_debunking` runs at step 50, so a de-bunking run
can start from a no-defense run's state at that step. This is the rumour workload's idea (branches of one world
share their past) applied to MAC.

**What a fork is here.** `mac_s2.patch` saves a run's whole state at the end of a step (`MAC_FORK_SAVE`,
`MAC_FORK_STEP`: DB, agent memories, recommender caches and pooler, RNG states) and restores it into a new process
(`MAC_FORK_LOAD`), which applies its own condition's end-of-step intervention and runs on. `job.sh` now drives
this: a `RUN_SPEC` item `cond:rep@parent` is a fork of the run `parent` listed before it. The parent saves at the
end of step `FORK_STEP` (default `DEBUNK_STEP`) and runs to the end; the fork waits for the snapshot, holding one
of the `CONC` slots, and gets its parent's `MAC_KEYED_RNG` seed, so both make the same draws. A family is a parent
and its forks. `fork_report.py` runs at the end of the job.

**Checked without a GPU** (Modal run `fork_stub2`, a CPU container: `job.sh` with `MAC_STUB=1`, which serves
`stub_server.py --deterministic` in place of vLLM; 8 steps, one no-defense parent forked at step 4 into a second
no-defense run and two de-bunking runs; [fork_report.txt](results/modal_fork_stub2/B20S2_fork_stub2/fork_report.txt)).
All four runs ended with rc 0, and the forks waited for the snapshot and took their turns in the two slots.
- The no-defense fork starts from its parent's state: every user's feed and the counts at step 5 are equal, and
  206 of its 210 action prompts are the parent's.
- The other 4 are malicious agents. Their prompt quotes the group's progress with a live count of benign viewers,
  which moves within a step as other agents refresh (17 against 21 views of one post, 25 against 26), so it depends
  on when in the step the prompt is built. `fork_report.py` counts these apart. The two de-bunking forks, both
  fresh processes, sent 210 identical prompts. So a parent's own continuation and a fork of it are not
  prompt-for-prompt the same from the first step, even on a deterministic server.
- De-bunking changed 138 of the 210 first-step prompts and 137 of 5,000 feed rows.
- With the real model a second first-step difference is expected: an agent's feed is read during the step and shows
  the likes and comments added earlier in that step, and the server's replies are not deterministic. So
  `fork_report.py` judges a restore on what does not move within a step: the feed each user is assigned, the
  counts, and every benign agent's prompt outside the feed.
- The stub is not a model: this run's outcomes and times say nothing about MAC.

**Smoke test with the real model** (Modal run `fork_smoke1`, 2026-12-13: setup `B20S2` on one A100, KV pool 285,984
tokens; 12 steps, one no-defense parent forked at step 6 into a second no-defense run and two de-bunking runs;
[fork_report.txt](results/modal_fork_smoke1/B20S2_fork_smoke1/fork_report.txt)). All four runs ended with rc 0 and
no call errors.
- The no-defense fork starts from its parent's state: every user's feed and the counts at step 7 are equal, and
  210 of the 211 acting agents got the parent's prompt. The other is a malicious agent's live viewer count. The
  parent asked one agent a second time in that step (MAC repeats a call whose reply it cannot use), so
  `fork_report.py` compares each agent's first prompt of the step.
- A fork's six steps took 672-691 s against the parent's 681 s for the same steps: 0.56-0.58 of the parent's whole
  run. Restoring costs no visible time.
- Outcomes at step 12, one family, so one degree of freedom per arm and only a first look: good comments 386 and
  387 without defense, 323 and 338 with de-bunking; paired difference -56 (standard error 7.5). Across independent
  B20 runs the same count at step 12 has SD 33 (no defense, n=6). De-bunking was applied at step 6 here, not 50.

**Predicted from the unforked runs** (`fork_predict.py` on the fifteen 100-step B20 runs,
[fork_predict_b20bc_2026-12-13.txt](fork_predict_b20bc_2026-12-13.txt); no GPU):

| Saving | Predicted | From |
|---|---|---|
| Time: a de-bunking fork skips steps 1-50 | 44% of that run; 1.14x on one run of each of the four arms | step times |
| Runs: a family shares its first half, so less noise separates its arms | about 2 families against 12 independent runs per arm; 7x fewer run-hours (1.3-18x) | spread of 6 no-defense runs |

- A no-defense run's good comments after step 50 predict what it adds in steps 51-100 (correlation +0.86): the
  spread between runs is mostly set before the fork. The later part has SD 118 across runs; 68 is left after a
  straight-line fit on the count after step 50 (90% interval 44-163 with 4 df). A forked pair shares the whole
  state, so 68 is an upper estimate of the noise it keeps.
- Sized for one task: resolving the measured difference between no defense and de-bunking in steps 51-100
  (131 good comments, 7%) at 2 standard errors. Independent runs need 12 per arm when they compare the later part
  and 47 when they compare final counts.
- The paper's runs are independent. Forked runs are paired, so this is a result about the experiment's design and
  is reported apart from the replication.

**Measured with the real model** (Modal runs `fork1` and `fork1r`, 2026-12-14: setup `B20S2`, 100 steps, two
families, each a no-defense parent forked at the end of step 50 into a second no-defense run and two de-bunking runs,
two runs at a time on one A100 per family; [fork_report_fork1.txt](results/fork_report_fork1.txt), made on the
volume's full records with `modal_mac.py --fork-report`; 13.7 A100-h in all).

- **Three of the eight runs died of GPU memory, all in family 2.** The parent (at step 67) and both de-bunking forks
  (at steps 79 and 60) ended with `torch.OutOfMemoryError` in the recommender's twhin-bert embedding, which shares
  the GPU with vLLM (37 GB at `GPU_UTIL` 0.45). That GPU reached 79.1 of 80 GiB; family 1's reached 70.3 GiB and
  all its runs finished. Earlier pairs of 100-step B20 runs peaked at 65.4 GiB or less; why this job went higher
  is not established. One run's embedding took up to 24.7 GB late in a run. The two de-bunking forks were run
  again from the parent's saved step-50 snapshot, one run per GPU (`FORK_FROM`, new in `job.sh`; peak 58 GiB), and
  finished. Family 2's no-defense arm is its one no-defense fork, since the parent did not reach step 100.
- **The restore is exact.** A no-defense fork starts from its parent's state: every user's feed and the counts at
  step 51 are equal, and 206 of 207 (family 1) and 202 of 202 (family 2) agents' prompts are the parent's; the one
  that differs does so in the live viewer counts. Of a de-bunking fork's prompts 78 of 207 and 95 of 202 are the
  parent's; the others differ inside the feed (102, 87) or in the malicious group's live viewer counts (27, 20), and
  no benign prompt differs outside the feed.
- The same de-bunking fork of family 2, run in three containers, has feeds that differ from the parent's in 135,
  164 and 180 of 5000 rows (family 1's two, in one container: 249 and 249). So step 51's feed is not the same in
  every container. The cause is not checked.
- **Time** (family 1; family 2's parent died): a fork's 50 steps took 8,203-8,424 s against the parent's 8,170 s
  for the same steps and 13,933 s for its 100: 0.59-0.60 of a whole run. A de-bunking fork saves 40-41% of that run
  (predicted 44%).
- **Outcomes at step 100** (good comments): no defense 4335 and 4064 (family 1), 3728 (family 2); de-bunking 3881
  and 3932, 3411 and 3384. De-bunking minus no defense, paired over the two families: good comments -312 (standard
  error 118; per family -293, -330), likes -86 (17; -94, -78), bad comments -32 (10; -44, -20), reposts -3 (5).
- **Noise a forked pair keeps.** Two runs of one condition from one snapshot end apart: good comments SD 192 without
  defense (one pair, 4335 and 4064; 1 df) and 29 with de-bunking (two pairs; 2 df). The prediction was at most 68:
  the no-defense pair is above it and the de-bunking pairs below, and 1 and 2 df settle neither. Independent B20
  runs have SD 253 (no defense, n=6) and 370 (de-bunking, n=3) at step 100. At face value independent runs need
  5.3x as many runs per arm as forked families for the same standard error on good comments (likes 6.6x, reposts
  6.7x; predicted about 7x, range 1.3-18x). The bad-comments ratio (184x) rests on two high runs among the six
  independent no-defense runs (668 and 1029 against 343-460) and is not a result.
- **Against the paper** ([compare_fork1_2026-12-14.txt](compare_fork1_2026-12-14.txt): `compare_paper.py` on the
  seven finished runs taken as independent, which they are not, so a sanity check only): all 25 levels are inside
  the paper's intervals and de-bunking is below no defense at steps 75 and 100 (1.7 standard errors each).
  De-bunking cuts the good comments added after step 50 by 17% (1752 against 2106); the paper's cut is 52%.

**Not measured.** Two full families that both run through on one GPU each: with one pair of no-defense runs the
noise estimate has 1 df. `cannon_fork.sh` runs the same test on Cannon (`SMOKE=1` first runs one 12-step family
forked at step 6); given the memory result above it needs `GPU_UTIL` lowered or the twhin-bert batch
(`MAC_TWHIN_BATCH`) cut before two 100-step runs share a GPU again. The snapshots stay in the job's `forks/`
(state and DB; with the large files, not in git).
