# BranchServe: intervention-aware serving for LLM agent simulations

Code for the CS2430 final project report *Intervention-Aware Serving for LLM Agent Simulations*
(Michelle Liu, Jeffrey Zhou, Maher Harp).

An intervention study runs one LLM agent simulation per intervention. We fork one 250-agent
[OASIS](https://github.com/camel-ai/oasis) world into 251 branches (250 rumour seeders and one control) and
serve all branches together on SGLang. BranchServe releases each step's calls from every branch at once,
sorted by agent, answers byte-identical calls once, and evicts and prefetches cached prefixes by when the
seeded schedule will next use them. On 4 x A100 it halves GPU time compared with running the branches one at
a time, and 99.5 % of answers match the one-at-a-time run.

## Layout

```
branchserve/                 simulation harness, BranchServe, and the analysis scripts
  run_sim.py, world.py       one OASIS branch: warm-up, snapshot at the fork step, restore, seeded activation
  instrument.py              client-side patches: keyed RNG, request headers, step-gate files
  gen_profiles.py            persona generation (OASIS's Twitter recipe); build_names.py, data/names.json
  follow_graph.py            follow graph of the 250-agent world
  orchestrate.py             runs one plan: SGLang server, proxy, branch clients, step release, telemetry
  proxy.py                   proxy between OASIS and SGLang: agent-major dispatch, memo, seeds, call records
  adaptive_sched.py          the branch schedule used by the step-synchronous executor
  sglang_hooks/              SGLang 0.5.10.post1 startup hooks (SGLang source is not modified):
                             schedule-aware eviction, HiCache prefetch, load-back wait, no output insert
  make_w250_*.py             write the run plans in plans/w250/
  *.sbatch, *_job.sh         Slurm jobs used for the runs
  plans/w250/                the plan of every run in the report
scripts/modal_oasis.py       the same harness on Modal (Table 1 checks, normal-server runs)
paper/figures/               Figs. 1-4 of the report and the data they are drawn from
tests/                       unit tests (CPU only)
```

The report's appendix lists the proxy interface, the step-gate files, the hook switches and the settings of
the full run (Tables 6-11).

## Setup

Two Python environments, as in our runs:

- **Server** (Python 3.12, CUDA GPU): `pip install -r branchserve/requirements-server.txt`
  (SGLang 0.5.10.post1, torch 2.9.1 for CUDA 12.8). It also runs the proxy and the analysis scripts.
  The figure scripts also need `matplotlib`.
- **Client** (Python 3.11, CPU): OASIS at commit `ca8caa5` installed with `--no-deps`, plus
  `branchserve/requirements-client.txt`. `branchserve/setup_client_env.sh` builds it and downloads
  `Qwen/Qwen3-4B-Instruct-2507` and `BAAI/bge-m3`.

The job scripts take the two environments from `MW_SGL_ENV` and `MW_CLIENT_ENV`. They were written for
Harvard's Cannon cluster (Slurm, Lmod, CUDA 12.9). On another cluster set `CUDA_HOME` and `MW_GCC_MODULE`
(or drop the module line).

The unit tests need neither a GPU nor OASIS:

```bash
pip install pytest yarl
pytest tests
```

Most scripts can be checked end to end without a GPU: set `MW_STUB=1` (or pass `--stub`) and `stub_server.py`
stands in for SGLang.

## Reproducing the runs

Every run uses Qwen3-4B-Instruct-2507 on SGLang 0.5.10.post1 with Triton attention, seed 0, 4,096-token prefill
chunks and `--mem-fraction-static 0.85`. All runs use `--enable-deterministic-inference` except the
normal-server runs. Each plan file holds the full settings of its run.

1. **Personas and warm-up.** `gen_job.sh` generates the personas. The warm-up plan
   `plans/w250/water.json` (job 62879616) runs steps 1-5 of the 250-agent world and saves the snapshot at step 6.
2. **Baseline (a)**, one branch at a time per GPU with the cache flushed before each branch (job 63508559):

   ```bash
   python branchserve/make_w250_full.py
   SNAP=<snapshot dir> PROFILES_DIR=<personas dir> sbatch branchserve/w250_full.sbatch
   ```

3. **BranchServe**, all branches of a GPU in lockstep with every optimization (job 64557587):

   ```bash
   python branchserve/make_w250_fullsys.py
   SNAP=<snapshot dir> PROFILES_DIR=<personas dir> sbatch branchserve/w250_fullsys.sbatch
   ```

   Both jobs take one node with 4 x A100-SXM4-80GB and run one SGLang server per GPU (63, 63, 63 and 62 branches).
   Resubmitting with the same `MW_RUN_DIR` resumes a run that timed out.

## Where each result comes from

Scripts are in `branchserve/` unless a path is given.

| Report | Scripts | Data |
|---|---|---|
| §3.2 rumour reach | `rumour_full.py`, `rumour_check.py` | baseline (a) |
| Fig. 2, §3.4 prompt tokens by kind | `analyze_w250_full.py`, `kv_sim.py extract`, `waste_classify.py seq` | baseline (a) |
| Fig. 3 cache tokens needed | `kv_sim.py extract` (per-step distinct prefix blocks from `chains.pkl`) | baseline (a) |
| Fig. 4, §3.5 reuse and divergence | `figures_w250_full.py` (`fig5_reuse`), `divergence_full.py`, `divergence_cause.py` | baseline (a) |
| Figs. 2-4 as printed | `paper/figures/make_figures.py` on `paper/figures/data/` | |
| Table 1 decoded tokens in the cache | `cache_invariance.py`, run by `scripts/modal_oasis.py` | |
| §4.4 HiCache load-back race | `make_w250_fixtest.py`, `fixtest_check.py` | 8-branch MIG tests |
| Table 2, Table 5, Fig. 6 | `fullsys_tables.py`, `fullsys_vs_seq.py`, `figures_w250_compare.py` | baseline (a), BranchServe |
| §5.3 exactness | `fullsys_vs_seq.py`, `fullsys_divergence.py`, `w250_diverge.py`, `seed_test.py` | baseline (a), BranchServe |
| Table 3 normal server | `scripts/modal_oasis.py`, `local_vs_seq.py`, `make_w250_normal_full.py` | Modal, 4 x A100 |
| §5.4 ablation | `make_w250_ablation.py`, `w250_ablation.sbatch` | GPU 0's 63 branches |
| Table 4, Fig. 5b, Table 14 MIG pilot | `make_w250_pilot.py`, `pilot_check.py` | job 63714890 |
| §5.5, Fig. 5a, Appendix C simulator | `time_model.py`, `sched_eval.py`, `kv_sim.py`, `figures_sched.py` | baseline (a) trace |
| Appendix D.2 prompt sensitivity | `prompt_sensitivity.py`, `prompt_sensitivity_job.sh` | job 63405557 |
| Appendix D.3 near and far seeders | `follow_graph.py`, `group_reuse.py`, `rank_pairs.py` | `plans/w250/systems*.json` |

Each script's docstring gives its inputs, outputs and usage. Fig. 3's per-step block counts were computed from
`chains.pkl` in an interactive session; `paper/figures/make_figures.py` describes the computation.

The raw outputs of our runs (prompts, responses with top-5 log-probabilities, per-step and server logs) are not
in this repository.
