# TODO

## Ongoing
- OASIS fork layer (branch `OASIS`): spike works, exact restore; next fix apply-order nondeterminism and run with a real model. [spike](docs/oasis_fork_spike.md)

## Paused

## Next
- Wait for the first commit on `origin/main`, then `git pull` (repo was empty when cloned, 2026-10-28).
- Optional: finish venue check of OSDI/NSDI/ATC/EuroSys/ASPLOS 2025-26 by browser (blocked to automated fetch).

## Done
- 2026-10-28: Spiked an OASIS fork: snapshot at t* + restore reproduces DB, memories and prompts exactly (scripted model, 30 agents). [spike](docs/oasis_fork_spike.md)
- 2026-10-28: Checked all OASIS forks: none has a fork mechanism. [survey](docs/oasis_forks_survey.md)
- 2026-10-28: Chose OASIS + own fork layer over SocioVerse2 as base workload.
- 2026-10-28: Reading list (6 systems + 8 social-sim agenda/intervention papers, top-3 marked): [report](reports/Reading%20list%20multi%20intervention%20benchmark.md).
- 2026-10-28: Gap check (venues + GitHub code/traces): gap holds for venues read; see [report](reports/Multi%20intervention%20benchmark%20gap%20check.md).
- 2026-10-28: Literature search for multi-intervention LLM agent-sim systems benchmarks: none exists; closest are COSMOS, OASIS, SocioVerse2, TokenDance. See [report](reports/Multi%20intervention%20agent%20simulation%20benchmarks.md).
- 2026-10-28: Cloned `jeffreyzhou-harvard/interventionawareserving` over SSH to `~/interventionawareserving`.
