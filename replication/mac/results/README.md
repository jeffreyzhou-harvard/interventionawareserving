# MAC replication results (small files only)

Copied from Cannon on 2026-11-07. One folder per job (`full_b<k>_<slurm id>`):

- Job level: `runs.txt`, `meta.json`, `summary.txt` / `summary.json` (from `analyze.py`), `configs/`, `env/`
  (pip freezes, vLLM command, hardware), `telemetry/run_events.txt`. Job 1 also has `replay_summary.txt`.
- Run level (`<condition>_r<k>/`): `done.json`, `steps.jsonl` (phase times, agents acting, DB rows per step),
  `config.yaml`, and `results/*.npy` (MAC's per-step likes, reposts, good and bad comments).

Not here (too large for git, 14-15 GB per job): `calls.jsonl.gz` (prompts, replies, top-5 logprobs), `channel.jsonl.gz`,
`sim.db`, `state/`, logs and the raw vLLM/GPU/host telemetry. They stay on Cannon at
`/n/netscratch/hoffman_lab/Lab/michelleliu/mac/outputs/<job>/` (job 1: `~/projects/interventionawareserving/outputs/mac/full_b1_58073728`).

Runs that crashed (no `.npy`): `full_b1/decentral_debunking_r1` (OOM, step 51), `full_b4/decentral_nodefense_r4`
(step 22) and `full_b4/decentral_debunking_r4` (step 86). See `TODO.md` and `../README.md`.
