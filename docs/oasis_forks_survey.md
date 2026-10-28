# Has any OASIS fork built simulation forking? (2026-10-28)

**Answer: no.** None of the forks of `camel-ai/oasis` adds a way to snapshot a running simulation at step t
and restore it into several branches. Counterfactual work in the forks reruns each arm from scratch, as upstream does.

## Method

1. Listed every fork with the GitHub API: 669 direct forks (the repo page says 654), plus 9 second-level forks.
2. Kept forks pushed after they were created (120 direct, 7 second-level), since the rest carry no commits of their own.
   Listed their 1,075 branches.
3. Compared each branch with `camel-ai/oasis:main`. 426 branches are ahead of upstream.
4. Dropped commits whose subject also appears anywhere in upstream: in its history, or ahead of `main` on its 34 branches.
   That leaves 2,700 commits that exist only in forks, from 67 forks.
5. Dropped files whose path appears anywhere in upstream history, leaving 2,808 fork-only files.
6. Searched those commit subjects and file paths for: fork, branch, snapshot, checkpoint, counterfactual, intervention,
   what-if, resume, restore, rollback, replay, clone, state, serialise, pickle. Then read the hits.

## Closest hits, none of them a fork mechanism

| Fork | What it has | Why it isn't forking |
|---|---|---|
| `gongshaojie12/oasis` (0 stars, `dev-0.0.1` / `release-0.0.1`) | `engine/timemachine/snapshot.py`, a counterfactual `compare_alternatives` | The "snapshot" only reads per-round summaries out of the SQLite DB, for a replay UI. `compare_alternatives` reruns a single-turn persona rating per alternative and restores no state. |
| `KGordo11/oasis` (`social-timeline-sim`, `llm-bias`) | Herd-effect counterfactual experiments on local Ollama, reasoning capture, seed sweeps, crash-safe resume of a *campaign* | The arms are separate runs. "Resume" skips work already done in a sweep and does not restore simulation state. Its `server_state.py` is a useful lesson: an unrecorded server context limit silently truncated prompts, which made runs look faster. |
| `ericsandu/oasis` | Persistent belief state, "resume capability" for a container build script | Neither is a simulation snapshot. |
| `YaoG722/oasis`, `minghf85/oasis`, `01000100GT`, `BorisGuo6` | Copies of upstream's Reddit counterfactual (up/down/control) configs and data | The same independent-arm design as upstream. |
| `AI-Zelos/` and `anbangr/mitosis-oasis` | A governance platform with "branches" (legislative, execution, adjudication) and replay adapters | "Branch" means a branch of government, and replay means replaying test fixtures. |

## Limits

- Only forks with pushes after creation were checked. A fork that copied code in without later pushes would be missed,
  but GitHub records `pushed_at` for every push.
- Four forks returned 404 (deleted or private). Forks deeper than the second level were not checked.
- The search used commit subjects and new file paths, not file contents. A fork mechanism hidden inside an existing
  file under a generic commit subject would slip through. Upstream files edited in forks were not grepped.
- Repos that copied OASIS without using GitHub's fork button were not covered. An earlier GitHub-wide search for
  counterfactual, branching or what-if simulation repos found none.
