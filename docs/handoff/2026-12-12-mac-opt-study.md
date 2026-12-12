# Hand-off: MAC serving-optimization study (paused 2026-12-12)

## Goal

Make the MAC replication (MultiAgent4Collusion: 1,000 agents on OASIS, Qwen2.5-7B-Instruct on vLLM 0.8.5, one
A100 80 GB) run faster without changing its results. A change counts only if it saves wall time beyond the
run-to-run spread and keeps the paper's Fig. 2 and Fig. 5a levels inside their intervals. The study has three
stages: a 25-step screen (done), 100-step full runs of the best setups (planned, not run), and a twhin-bert batch
cap that lets vLLM take more GPU memory (only if Stage 2 shows a real speed-up and Michelle approves).

## Where everything is

- **Code and small results:** GitHub `jeffreyzhou-harvard/interventionawareserving`, branch `mac-opt-study`
  (worktree `~/ias-mac-opt` on Michelle's VM). Everything below is under `replication/mac/`.
- **Read first:**
  - `README.md`, sections "Which optimizations to run: predictions without a GPU (2026-12-12)" and the "Stage 1
    screen, measured" paragraph after it;
  - `mac_opt_predict_b20b_2026-12-12.txt` (the predictions);
  - `screen_20261212.txt` (Stage 1 results);
  - the 2026-12-12 lines at the top of `TODO.md` in the repo root.
- **Small files per job** (steps, configs, env, meta, summary, telemetry CSVs, `blob_index.tsv`):
  `results/cannon_screen_20261212/screen_20261212_<setup>_<slurm id>/`, 13 MB in git.
- **Full outputs** (calls with prompts, replies and top-5 logprobs, channel logs, DBs, per-request server records,
  vLLM metrics):
  - Azure Blob, container `stage4a` on account `infinigenexploration`, prefix
    `interventionawareserving/mac_screen_20261212/<setup>_<slurm id>/`. Each run is one `top.tar.zst` plus
    `MANIFEST.tsv` (sha256 of every file); size and MD5 were verified after upload.
  - The container is private. Ask Michelle for a read SAS; the write SAS is in her
    `~/.config/infinigen-archive/sas.env` and must not be shared or committed.
  - Working copies are on Cannon at `/n/netscratch/hoffman_lab/Lab/michelleliu/mac/outputs/screen_20261212_*`.
    Netscratch is purged, so Blob is the record.

## Setups

All setups run vLLM 0.8.5.post1 with `--generation-config auto`, prefix caching, block 32 and `GPU_UTIL=0.45`. The
KV pool is 285,888 tokens. twhin-bert shares the GPU with vLLM, and two runs share each job.

| Setup | What changes from B20 | Extra env for `job.sh` |
|---|---|---|
| B20 (baseline) | none: 20 ports per run, the authors' layout | `PORTS_PER_RUN=20` |
| B40 | 40 ports per run, `--max-num-seqs 48` | `PORTS_PER_RUN=40 VLLM_MAX_SEQS=48 VLLM_KV_BLOCKS=8934` |
| B20K | vLLM evicts reusable prompt openings last (`vllm_hooks/kv_keep.py`) | `PORTS_PER_RUN=20 MAC_KV_KEEP=opening` |
| B40K | B40 and B20K together | `PORTS_PER_RUN=40 VLLM_MAX_SEQS=48 VLLM_KV_BLOCKS=8934 MAC_KV_KEEP=opening` |

## Stage 1 results (25 steps, two jobs per setup, each job = decentral_nodefense + central_nodefense)

Wall time runs from step 1 to step 25. Ratio = mean B20 time / mean setup time.

| Setup | Predicted | decentral | central | Fidelity at step 25 |
|---|---|---|---|---|
| B40 | 1.07-1.09x | 1.056x (counts) | 0.990x | fails Fig. 5a no-defense good comments |
| B20K | 1.03-1.05x | 1.041x (within spread) | 1.058x (counts) | 14/14 inside |
| B40K | up to ~1.12x | 1.084x (counts) | 1.025x | 14/14 inside |

- No setup clears the spread on both arms; every gain is small and rests on one arm.
- The two B20 repeats agreed within 2.7% (decentral) and 1.9% (central).
- Cost: 9 jobs, 5.8 A100-h, 17.7 M TRES-s on Michelle's `rcai_lab` account. Every run exited with rc 0.

## Decisions so far (Michelle, 2026-12-12)

- Baseline B20 as above, with its own runs in the same campaign. Pass/fail is fixed before running:
  - a speed-up counts only if the mean ratio minus 1 is larger than the spread between repeats;
  - fidelity: `compare_paper.py` must keep every level at steps 25/50/75/100 inside the paper's intervals
    wherever B20 passes.
- Runs go on Cannon, not Modal. Michelle launches them or approves each launch.
- B40/B40K were rerun at the 286k pool. B40 job 1948017 at a 369k pool is kept as a side point.
- B40/B40K were compared with the morning B20 pair. No new B20 pair was run beside them.
- Budgets: Stage 1 about 8 A100-h (used 5.8). Stage 2 about 30 A100-h, and only after she approves the plan.
- Paused at 18:00 UTC: "Pause for now". Nothing is running.

## Next steps

1. **Get Michelle's choice of Stage 2 layout (open question).** Both plans run B20, B20K and B40K for 100 steps,
   with 3 jobs per setup. B40 is dropped because B40K beats it on speed and fidelity.
   - **Plan A (recommended):** 3 × [decentral rK, central rK] per setup, as in the screen. That gives 3 repeats
     per arm for the pass/fail rule. About 22-25 A100-h.
   - **Plan B:** packed [dec, dec], [dec, dec], [cen, cen]. It saves about 3% of A100-h, but central gets one job
     per setup, so there is no spread to test central against.
   - Use a 04:00:00 time limit. Estimates per run: decentral about 8,600 s, central about 6,300 s (Modal 100-step
     times × 0.83, the Cannon/Modal ratio measured at step 25).
2. **Submit.** `cannon_screen.sh` takes `SETUPS`, `REPS`, `STEPS`, `TLIM` and `CAMPAIGN`. For Plan A, from the repo
   root:

   ```bash
   SETUPS="B20 B20K B40K" REPS="r1 r2 r3" STEPS=100 TLIM=04:00:00 CAMPAIGN=full_20261213 DRY=1 bash replication/mac/cannon_screen.sh
   ```

   - Check the printed plan first. The cost lines are sized for 25 steps; scale them by about 3.7 for 100.
   - Drop `DRY=1` to submit. The script calls Michelle's `fas` wrapper. Without it, run the printed
     `env ... bash replication/mac/job.sh` lines through `sbatch -p gpu --gres=gpu:1 -c 8 --mem=56G -t 04:00:00`
     from the repo root.
   - The script sets `DEBUNK_STEP=50` when `STEPS` is over 50, as shipped, and 12 for short screens.
3. **Check every job's start.** Each log must show `GPU KV cache size: 285,888 tokens`, and K setups must show
   `KV eviction policy: opening`.
4. **Compare.**
   - Timing: `python replication/mac/screen_compare.py <dir> --steps 100 --out replication/mac/full_<date>.txt`
   - Fidelity: `python replication/mac/compare_paper.py <job dirs of one setup>`, once per setup.
5. **Fig. 5a.** If a setup moves the Fig. 5a levels relative to B20, propose decentral_debunking and
   decentral_prebunking runs (about 3 A100-h per pair) and get Michelle's OK first.
6. **Archive** each job to Blob from a Cannon `test` job with
   `~/projects/ias-sched-evict/bench/oasis_steptime/blob_archive.sh <OUT> mac_full_<date>/<setup>_<id>`, which
   verifies size and MD5.
7. **Stage 3**, only if Stage 2 shows a real speed-up and Michelle approves: cap twhin-bert's batch in `mac.patch`
   so vLLM can run at 0.8 GPU memory next to two runs. Unit-test it, then run a 25-step check of the memory peak.

## Pitfalls met

- `--max-num-seqs 48` shrinks vLLM's profiling peak, so the leftover KV pool grows: 369,248 tokens instead of
  285,888 at `GPU_UTIL=0.45`. Any setup that changes scheduling limits needs `VLLM_KV_BLOCKS` to hold the pool.
- `job.sh` with one GPU defaults to `GPU_UTIL=0.28` and block 16. The B20 baseline needs 0.45 and 32;
  `cannon_screen.sh` sets both.
- Cannon is about 1.2x faster than Modal on the same setup (B20 decentral to step 25: 2,011 s vs 2,431 s). Never
  compare across machines.
- A MAC run cannot resume after a kill, because agent memories are not saved. On `gpu_requeue` a preemption loses
  the whole run.
- `screen_compare.py` groups jobs by the `_<setup>_<id>` directory suffix. Rename side runs (as done for
  `B40pool369k_1948017`) so they are not counted.
- The `meta.json` of the 286k-pool B40/B40K jobs says `git_rev ...-dirty`, because `VLLM_KV_BLOCKS` was added to
  `job.sh` before it was committed. The exact vLLM command is in each job's `env/vllm_cmd.txt`.

## Rules (Michelle's)

- Every LLM run stores top-5 logprobs; `job.sh` already does.
- Reusable outputs go to Azure Blob, uploaded from Cannon and verified.
- Save prompts, settings and data needed to replicate the work.
- Charged Cannon partitions and spend over a stage budget need her OK.
- Never cancel a job that would lose in-progress work without asking her.
