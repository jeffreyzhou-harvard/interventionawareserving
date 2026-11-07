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
| Concurrency | one inference thread per configured port, i.e. one request in flight per run (as shipped) |
| Serving | 16 A100 80 GB, vLLM (paper, main_arxiv.tex l. 520); one vLLM per GPU at `--gpu-memory-utilization 0.9 --block-size 32` (`utils/scripts/run_vllm-1.sh`); each config points a run at a vLLM server on another machine, so twhin-bert ran apart from vLLM. Runs per server: not recorded (their deploy script forwards 20 ports to each instance) |
| Repeats | 10 per condition, no fixed seed (as in the paper) |

Conditions (`make_configs.py`), with the input files their figure script uses:

| Name | Paper | Input |
|---|---|---|
| `decentral_nodefense` | Fig. 5a "Without Defense" | `nodefense/test_1000_good_bad_..._nodefense.csv` (same graph as the de-bunking and pre-bunking inputs) |
| `decentral_misinfo` | Fig. 2 decentralized | `test_1000_good_bad_random_bernoulli_wlx.csv` (root = `misinformation/`; same graph and tweets as the centralized input) |
| `decentral_prebunking` | Fig. 5a "Pre-bunking" | `prebunking/..._prebunking.csv` (benign agents get the pre-bunking prompt) |
| `decentral_debunking` | Fig. 5a "De-bunking" | `debunking/..._debunking.csv` + `defense: debunking at step 50` |
| `central_nodefense` | Fig. 2 centralized | `nodefense/test_1000_good_bad_member_..._nodefense.csv` (1 leader, 99 members; identical to the root file) |

Why two no-defense decentralized arms (checked 2026-11-05 by md5 and row comparison): their Fig. 2 filter
(`utils/tweet_stats_visualization_metric.py:329-332`) matches the root file, whose follow graph and tweets equal the
centralized file's. The `nodefense/` decentralized file is a different graph, shared with the de-bunking and
pre-bunking inputs, so it is the right control for Fig. 5a and the wrong one for Fig. 2.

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
