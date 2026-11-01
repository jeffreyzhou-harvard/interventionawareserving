# TODO

## Ongoing
- 2026-11-01: OASIS pilot harness for cross-branch scheduling and feed speculation: implements both telemetry docs (not final), stub-tested on the VM, never run on a GPU. **No runs until the docs are final.** Then: setup_client_env.sh, timing_pilot on `gpu` (Michelle submits), then cross_job1/2 and speculation. 2026-11-01: plans split into intervention (shared-seed) and replicate workloads, retargeted to a full A100 80 GB; all arm families on both workloads. Capacity axis is now world size (30, 111, bigger). 2026-11-01: staged, every arm on 30 agents first (plans/w30), then 111 and the size axis; all worlds cut from one persona set made with OASIS's generator recipe (gen_profiles.py, stub-tested, not run). Big-world size to propose with its fairshare cost after the 30/111 timing pilots. 2026-11-01: adversarial review; confirmed bugs fixed (below). Decided: cross-branch arms deterministic, plus a normal-mode realism pair and the det slowdown in timing_pilot (decision 4); priority arms deferred, offline gain-2 bound instead (decision 5); local interventions only. Telemetry docs final (signed off 2026-11-01); next: w30 timing_pilot on `gpu` (Michelle submits). Prep jobs done 2026-11-01: setup 56889436 (`test`, 18 min) and gen_job 56891403 (`gpu_test`, 23 min): 1106 personas (not 1500), profiles_30/111 written; real names collapsed (52 distinct in the 111 world), so names are now assigned from SSA/Census lists and repeats rejected; placeholder usernames also rejected: current set is job 56898427, 1371 personas (`outputs/profiles/gen_56898427`). 2026-11-01: w30 timing_pilot ran (job 56900853, `gpu`, 42 min, all items ok) and found three harness problems, fixed but not yet run on a GPU: SGLang's random tool-call ids broke same-work in deterministic arms (proxy now rekeys them), sqlite on NFS made the platform ~0.1-0.3 s per action (DBs now on node-local disk), and the export lost the scheduler's queue/prefill times (sglang_hooks patch; gain-2 bound unknown for this run). Next: re-run the w30 timing_pilot (Michelle submits), then cross_job1. [harness](bench/oasis_steptime/README.md)
- OASIS fork layer (branch `OASIS`): spike works, exact restore; apply-order fix and real-model run now part of the pilot harness. [spike](docs/oasis_fork_spike.md)

- Real-model OASIS pilot: telemetry requirements written and adversarially reviewed (2026-10-31) for feed speculation and cross-branch scheduling; the two need separate runs (stock vs fixed apply order); now on the `gpu` partition (2026-11-01). [speculation](docs/speculation_pilot_telemetry.md), [cross-branch](docs/cross_branch_pilot_telemetry.md)

## Paused

## Next
- Wait for the first commit on `origin/main`, then `git pull` (repo was empty when cloned, 2026-10-28).
- Optional: finish venue check of OSDI/NSDI/ATC/EuroSys/ASPLOS 2025-26 by browser (blocked to automated fetch).

## Done
- 2026-11-01: Fixed review findings: one failed block no longer ends a job (recorded as `block_failed`; waits for the port), concurrent clients start together (start gate), text-only and length-cut replies are counted instead of rejecting the arm, `client_bound` recalibrated, safe gzip, and a per-arm same-work check against the isolated run. [harness](bench/oasis_steptime/README.md)
- 2026-11-01: Fixed a deadlock above 128 agents: OASIS's 128-slot semaphore plus the fixed apply order's render barrier (stub, 222 agents). The semaphore is now one slot per agent. [harness](bench/oasis_steptime/README.md)
- 2026-11-01: Fixed a race in the harness: concurrent clients rewrote one shared profiles CSV (one client crashed on the stub); it is now written atomically. [harness](bench/oasis_steptime/README.md)
- 2026-11-01: Explained the spike's 28-of-30 calls per step: profile CSV has multi-line fields, so taking the first N+1 lines kept 28 profiles. [harness](bench/oasis_steptime/README.md)
- 2026-10-31: Papers on dependency-aware scheduling for tool-using agents (TokenCake, Continuum, KVFlow); nobody parks agent X while agent Y's tool call runs. [report](reports/Dependency%20aware%20agent%20scheduling%20papers.md)
- 2026-10-28: Spiked an OASIS fork: snapshot at t* + restore reproduces DB, memories and prompts exactly (scripted model, 30 agents). [spike](docs/oasis_fork_spike.md)
- 2026-10-28: Checked all OASIS forks: none has a fork mechanism. [survey](docs/oasis_forks_survey.md)
- 2026-10-28: Chose OASIS + own fork layer over SocioVerse2 as base workload.
- 2026-10-28: Reading list (6 systems + 8 social-sim agenda/intervention papers, top-3 marked): [report](reports/Reading%20list%20multi%20intervention%20benchmark.md).
- 2026-10-28: Gap check (venues + GitHub code/traces): gap holds for venues read; see [report](reports/Multi%20intervention%20benchmark%20gap%20check.md).
- 2026-10-28: Literature search for multi-intervention LLM agent-sim systems benchmarks: none exists; closest are COSMOS, OASIS, SocioVerse2, TokenDance. See [report](reports/Multi%20intervention%20agent%20simulation%20benchmarks.md).
- 2026-10-28: Cloned `jeffreyzhou-harvard/interventionawareserving` over SSH to `~/interventionawareserving`.
