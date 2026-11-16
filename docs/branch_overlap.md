# How much do intervention branches overlap, step by step? (2026-11-16)

The proposal says branches "often produce similar inference requests" whose responses overlap.
Asked after the proposal meeting: how much overlap at step 1, step 2, ..., and do some branches
overlap more than others (clusters)? This measures it on the two worlds we have run.

## Method

`iaserve/overlap/branch_overlap.py` takes every pair of branches of one run and, per step, over
the agents present in both, computes:

| quantity | meaning |
|---|---|
| prompt identical | fraction of agent-calls whose rendered prompt tokens are identical (exact-cache territory) |
| shareable prefix | token-weighted longest common prefix of the same agent's prompt in the other branch, as a fraction of the prompt (what the other branch's KV could serve) |
| own-cache baseline | best prefix match against the branch's own earlier prompts, warm-up included (what its own prefix cache already has); the cross-branch *gain* is the excess of shareable over this |
| output identical, output prefix | same for the model's output |
| drafts accepted / forward | the donor's output replayed as drafts for the receiver under the engine's chain verifier (k = 5, prefix and n-gram proposers), the Track A quantity; 3 per forward was the pre-registered go threshold |

Prompts are rendered as the server tokenises them (OASIS: chat template with tools, within +7
tokens of the server's `prompt_tokens`; toy world: the flattened prompt text). OASIS outputs are
the assistant content plus the parsed tool calls re-serialised in Qwen's `<tool_call>` format.
Summaries and per-agent CSVs sit in `runs/modal/<run>/overlap*/` (not committed).

Data:

- **OASIS, 30 agents** (Qwen3-4B-Instruct-2507, deterministic server with the output-cache fix,
  temperature 0.7 with per-call seeds): control vs one seeded rumour (agent 1 posts it at step 5,
  the first step after a 3-step warm-up), 8 branch steps, isolated arms. Three worlds with different
  persona draws: `evict2`, `evict1`, `rumour1_noout`. Same-seed sampling means identical prompts give
  identical outputs, so output differences are the intervention's.
- **Toy feed world, 30 agents** (Qwen2.5-1.5B, greedy on a plain server, 4 steps): `baseline`,
  `warning_label`, `remove_post`, forked at step 1; three replicate runs (`suite4`, `suite5`,
  `suite6_ngram`). The plain server is not batch-invariant, so identical prompts give identical
  outputs only 38-48% of the time here; read output numbers against that floor.

## OASIS: control vs seeded rumour, by step (mean of 3 worlds, [range])

| step after fork | prompt identical | shareable prefix | shareable tokens | own-cache baseline | cross-branch gain | output identical | output prefix | prefix drafts / fwd | n-gram drafts / fwd | n-gram fwd reduction |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 (step 5) | 0.86 [0.80-0.90] | 0.99 | 6.0k [5.2k-7.0k] | 0.78 | **+0.20** | 0.86 [0.80-0.90] | 0.89 | 4.1 [3.8-4.4] | 4.2 | 0.74 |
| 2 | 0.47 [0.33-0.60] | 0.91 [0.89-0.93] | 7.3k | 0.76 | **+0.15** | 0.50 [0.40-0.60] | 0.55 | 2.5 [2.1-3.0] | 2.6 | 0.51 |
| 3 | 0.14 [0.03-0.27] | 0.77 [0.74-0.83] | 7.9k | 0.80 | -0.03 | 0.18 [0.07-0.27] | 0.31 | 1.0 [0.5-1.5] | 1.2 | 0.35 |
| 4 | 0.02 | 0.64 [0.60-0.71] | 8.0k | 0.81 | -0.17 | 0.03 | 0.15 | 0.29 | 0.41 | 0.21 |
| 5 | 0.00 | 0.54 [0.49-0.60] | 8.0k | 0.83 | -0.30 | 0.01 | 0.12 | 0.18 | 0.32 | 0.19 |
| 6 | 0.00 | 0.46 [0.42-0.52] | 8.0k | 0.86 | -0.40 | 0.00 | 0.10 | 0.10 | 0.19 | 0.15 |
| 7 | 0.00 | 0.40 [0.35-0.46] | 8.0k | 0.86 | -0.46 | 0.00 | 0.10 | 0.10 | 0.20 | 0.16 |
| 8 | 0.00 | 0.35 [0.30-0.41] | 8.0k | 0.87 | -0.53 | 0.00 | 0.10 | 0.10 | 0.18 | 0.14 |

Prompts grow from 6.1k tokens (step 5) to 23k (step 12); outputs are 100-190 tokens.

When each agent's prompt first differs from the control's (30 agents per world): step 5: 3-6,
step 6: 9-14, step 7: 9-10, step 8: 0-8, step 9: 0-1. Every agent has diverged by the 5th step
after the fork, in the order the recommender shows them the post or a comment on it.

Reading:

- **Identical requests exist only until an agent sees something the intervention touched.** 86% at
  the fork step (the four agents whose feed already held the post differ), 47%, 14%, 2%, then none.
- **The shareable prefix is the pre-fork history, and it is a constant.** 6-10k tokens per agent,
  flat from the third step on; the fraction falls like 1/t only because the prompt grows 2.3k tokens
  a step. The branch's own cache already holds the previous step's whole prompt (76-87%), so the
  sibling branch adds beyond it only at the first two steps after the fork (+20 and +15 points of the
  prompt) and nothing afterwards. That is the "about half at the first step, nothing by the fourth"
  of the midterm draft, with the mechanism.
- **Outputs stop matching when prompts do.** Once prompts differ, outputs share a 10% prefix (the
  `<tool_call>{"name": ...` boilerplate) and 8-14% of trigrams. Drafts accepted per forward fall from
  4.1 (identical prompts) to 1.0 at the third step and 0.1-0.4 from the fourth, under the threshold
  of 3 everywhere except where prompts are identical anyway. This is Track A's pivot result on the
  real platform.

## Toy world: three branches, by step (mean of 3 runs, [range])

| pair | step | prompt identical | shareable prefix | own-cache baseline | output identical | output prefix | prefix drafts / fwd | n-gram drafts / fwd |
|---|---|---|---|---|---|---|---|---|
| baseline - warning_label | 0 | 1.00 | 1.00 | 0.10 | 0.48 [0.41-0.59] | 0.64 | 2.7 [2.2-3.2] | 3.0 |
| | 1 | 0.06 [0.03-0.10] | 0.46 [0.39-0.52] | 0.14 | 0.06 [0.00-0.10] | 0.22 [0.19-0.24] | 0.51 [0.26-0.68] | 1.18 [1.10-1.33] |
| | 2 | 0.00 | 0.20 | 0.11 | 0.01 | 0.14 | 0.25 | 0.75 [0.54-1.03] |
| | 3 | 0.00 | 0.17 | 0.10 | 0.01 | 0.11 | 0.20 | 0.60 [0.48-0.70] |
| baseline - remove_post | 0 | 1.00 | 1.00 | 0.10 | 0.38 [0.31-0.45] | 0.62 | 2.3 [1.9-2.7] | 2.7 |
| | 1 | 0.00 | 0.39 [0.36-0.42] | 0.15 | 0.00 | 0.14 [0.12-0.16] | 0.18 [0.12-0.24] | 0.73 [0.66-0.87] |
| | 2 | 0.00 | 0.19 | 0.12 | 0.00 | 0.10 | 0.11 | 0.51 |
| | 3 | 0.00 | 0.16 | 0.10 | 0.00 | 0.06 | 0.06 | 0.38 [0.30-0.46] |
| warning_label - remove_post | 0 | 1.00 | 1.00 | 0.10 | 0.44 | 0.64 | 2.5 | 2.7 |
| | 1 | 0.02 | 0.45 [0.43-0.47] | 0.15 | 0.01 | 0.15 [0.11-0.17] | 0.23 [0.14-0.34] | 0.81 [0.68-0.89] |
| | 2 | 0.00 | 0.20 | 0.12 | 0.00 | 0.10 | 0.11 | 0.57 |
| | 3 | 0.00 | 0.16 | 0.10 | 0.00 | 0.07 | 0.07 | 0.52 [0.42-0.59] |

Prompts are 79 tokens at step 0 and 380-610 after; outputs 53-96 tokens. The toy intervention
touches every agent's feed at once, so 29-30 of 30 agents diverge at step 1 in every pair. Unlike
OASIS, the toy prompts carry no history, so the shareable prefix (persona plus the unchanged part of
the feed, 17-46%) stays above the own-cache baseline (10-15%) at every step: cross-branch KV sharing
would pay in a memoryless world and does not in one where agents remember.

## Do branches cluster?

- **OASIS: not answerable yet.** Two branches per run.
- **Toy world: weakly, on outputs, at the first step only.** Prompt distances between the three
  branches are indistinguishable (1 - shareable prefix over all steps: 0.53-0.58, and which pair is
  closest flips between replicate runs). On outputs, `baseline` and `warning_label` are consistently the
  closest pair at step 1 in all three runs (n-gram drafts per forward 1.10-1.33 against 0.66-0.89 for the
  pairs involving `remove_post`; output prefix 0.19-0.24 against 0.11-0.17), because the label keeps the
  post in the feed and removal does not. By step 3 the three pairs are within replicate noise.

So the data support "interventions that leave more of the world untouched overlap more, and only
near the fork", not a stable cluster structure. Establishing clusters needs more branches than
anything we have run. The cheapest test uses the runner as it is: nine branches that differ only in
who seeds the rumour (agent k in branch `b<k>`), sequential arms only, on the `evict2` personas:

    modal run --detach scripts/modal_oasis.py --run-id overlap_k9 --profiles-from evict2 \
        --branches ctrl,b1,b2,b3,b4,b5,b6,b7,b8 --no-concurrent --no-output-cache
    PYTHONPATH=. python -m iaserve.overlap.branch_overlap oasis --calls runs/modal/overlap_k9/pilot/fcfs/calls \
        --arm iso_int --warmup runs/modal/overlap_k9/pilot/fcfs/calls/warmup.w30.jsonl.gz \
        --tokenizer Qwen/Qwen3-4B-Instruct-2507 --out runs/modal/overlap_k9/overlap_iso

An isolated two-branch arm took 800-1040 s in `evict2`, so nine branches are 60-80 minutes on an
A100-80GB (about $3-4 on Modal). The script then prints the 9 x 9 per-step matrix and an
average-linkage clustering on it. Hypothesis to test: branches cluster by which agents the
recommender shows the seed to first, visible in the pairwise shareable prefix at the second and
third steps after the fork, and the clusters dissolve by the fifth. A second axis (same seed agent,
different intervention: label, removal, a second rumour text) needs a per-branch seed text in
`make_plans.py` and `modal_oasis.py`, a small change.

## What this does to the proposal's claim

Overlap is real but concentrated: exact-request overlap lasts one or two steps after the fork and
is gone within four; the shared prompt prefix is the pre-fork history, which the engine already
reuses through each branch's own cache from the third step on; outputs overlap below the level at
which cross-branch drafts pay, except where the prompts are identical anyway. The claim should say
"at and just after the fork", and the serving design should be judged on how it exploits the fork
(warm every branch from the snapshot's KV, co-schedule branches while they still share) rather than
on steady-state overlap.

## Warm every branch from the snapshot's KV: the experiment (2026-11-16)

The proposal's next step after the overlap finding: warm all branches from the pre-fork KV, either by
running the first post-fork step of all branches together or by saving the KV cache before the fork
with the snapshot, and co-schedule branches only while they share. What the existing runs already
say, and what the new arms test.

**Already in the data (`evict2`, LPM block, per-branch cache hit by step).** The isolated arm is
cold at step 5 (hit 0.01) and at its own-cache level from step 6 (0.74-0.81). The concurrent arm
already gets the fork for *one* branch: whichever branch's step-5 requests arrive second hits the
other's prefixes (0.77 / 0.01 in the LPM block, 0.98 / 0.01 in the LRU block); from step 6 both
branches are back at the own-cache level. So "run the first step together" is half there by
accident; nothing warms the first branch, and nothing orders the fork.

**Offline bound from the per-agent overlap rows** (`b1` as receiver, `ctrl` as donor; prefill
tokens a branch needs over its 8 steps, with its own earlier prompts cached):

| step | prompt tokens | cold arm | snapshot KV kept | donor's KV available | both |
|---|---|---|---|---|---|
| 5 | 179k | 177k | 42k | 2k | 2k |
| 6 | 240k | 60k | 60k | 24k | 24k |
| 7 | 307k | 68k | 68k | 53k | 53k |
| 8 | 382k | 75k | 75k | 72k | 72k |
| 9-12 | 469k-780k | 87k-120k | same | same | same |
| total | 3.57M | 779k | 643k (-17%) | 549k (-30%) | 549k (-30%) |

The snapshot KV only matters at the first step (the warm-up's last prompt is 78% of it); the
donor's KV covers it and the next two steps; nothing changes from the fourth step on. For K
branches the saving is 17% of the first branch's prefill and 30% of every other branch's. At the
0.263 s per 1k uncached prompt tokens measured in the sequential arms, 779k tokens are about 205 s
of a 400-500 s branch wall, so the predicted wall gains are about 35 s per warm-started branch and
60 s per fork-shared receiver, i.e. 7-11% of a K = 2 arm, before any batching effect.

**Arms** (`modal_oasis.py --arms`, one LPM server, `evict2` personas, deterministic with the
output-cache fix; `rewarm` re-prefills the warm-up's last-step prompts before the arm, outside the
arm's wall, standing in for a restored snapshot KV):

| arm | layout | flush | warm | isolates |
|---|---|---|---|---|
| `iso_int` | sequential | each | no | the cold reference (same-work and gain_1 baseline) |
| `seqwarm_int` | sequential | each | rewarm before each branch | the snapshot KV alone, per branch |
| `k2stag_int` | staggered by 1 step | before | no | fork sharing alone: b1 starts after ctrl's step 5 |
| `k2warm_int` | staggered by 1 step | none | rewarm, right after the warm-up | both |
| `k2_int` | concurrent | before | no | the existing reference |

A second run adds `--enable-hierarchical-cache --hicache-ratio 1.5 --hicache-write-policy
write_through` (host-memory backing for evicted KV, SGLang's own "save the KV" mechanism) with
the same arms, to see whether the pre-fork and own-branch prefixes survive the pool overflow at
steps 9-12 instead of being recomputed.

**Predictions, written before the runs.** Same-work 1.0 in every arm (the warm start changes
nothing but cache hits). Cache hit at step 5: iso 0.01 / 0.01, seqwarm 0.78 / 0.78, k2stag
0.01 / 0.98 (ctrl / b1), k2warm 0.78 / 0.98. Steps 6-7: the receiver of a staggered arm at
0.89-0.91 and 0.80 against 0.75 and 0.78 for its own cache; from step 8 all arms at the own-cache
level, then the pressure regime takes over as in `evict2`. Walls: seqwarm 7-9% under iso, k2stag
and k2warm 7-11% under iso, before batching; k2warm should stay ahead of iso through step 8
(k2 was even at step 9-10 and 6% behind at the end). Hierarchical cache: hits at steps 10-12 stay
above 0.7 instead of falling to 0.4 (iso) and 0.3 (k2), unless host-device transfers cost more
than the recompute they replace.

### Results (2026-11-16, `warmfork_hic`: LPM + hierarchical cache; `warmfork1`: LPM alone, below)

Same-work 1.0 in every arm of the host-tier run (analyze.py) and, checked directly from the call
records, in every arm of the LPM run but one branch of `k2stag` (a proxy disconnect, see below), so
the warm start and the stagger change cache hits and nothing else. Walls below are the arm's wall as analyze.py reports it: the sum of
the branch step walls for a sequential arm, the makespan for a concurrent or staggered one; the
restore (`rewarm`) is outside the wall and listed separately. Per-step tables:
`crossover.py runs/modal/warmfork_hic/pilot` and `runs/modal/warmfork1/pilot`.

**Hierarchical-cache block** (`hic`: `--schedule-policy lpm --enable-hierarchical-cache
--hicache-ratio 1.5 --hicache-write-policy write_through`, 99 GB of host KV behind the 448k-token
device pool):

| arm | layout | wall s | vs iso | restore s (cached / prompt tokens) | step-5 wall ctrl / b1 | step-5 hit ctrl / b1 | b1 hit steps 6 / 7 | hit steps 10/11/12 ctrl | b1 | behind iso from step |
|---|---|---|---|---|---|---|---|---|---|---|
| `iso_int` | sequential | 628.3 | 1.00 | - | 28.3 / 28.0 | 0.01 / 0.01 | 0.75 / 0.78 | 0.84/0.82/0.74 | 0.85/0.84/0.77 | - |
| `seqwarm_int` | sequential | 611.9 | 0.97 | 14.2 and 14.3 (2k / 137k) | 13.9 / 13.7 | 0.76 / 0.77 | 0.75 / 0.78 | 0.84/0.82/0.71 | 0.85/0.84/0.76 | never |
| `k2_int` | concurrent | 736.6 | 1.17 | - | 34.7 / 35.2 | 0.01 / 0.77 | 0.79 / 0.78 | 0.67/0.63/0.33 | 0.75/0.52/0.65 | 11 |
| `k2stag_int` | staggered | 762.2 | 1.21 | - | 29.0 / 24.4 | 0.01 / 0.99 | 0.90 / 0.83 | 0.81/0.60/0.42 | 0.72/0.57/0.32 | 5 |
| `k2warm_int` | staggered | 709.5 | 1.13 | 1.5 (137k / 137k, still resident) | 13.9 / 24.3 | 0.76 / 0.99 | 0.90 / 0.83 | 0.79/0.69/0.44 | 0.62/0.66/0.45 | 10 |

Cumulative wall through each step, that arm over the isolated arm (`crossover.py`):

| step | seqwarm | k2 | k2stag | k2warm |
|---|---|---|---|---|
| 5 | 0.49 | 0.63 | 1.18 | 0.91 |
| 6 | 0.70 | 0.67 | 1.04 | 0.90 |
| 7 | 0.80 | 0.71 | 0.90 | 0.77 |
| 8 | 0.86 | 0.75 | 0.93 | 0.83 |
| 9 | 0.90 | 0.79 | 0.96 | 1.00 |
| 10 | 0.92 | 0.99 | 1.13 | 1.07 |
| 11 | 0.95 | 1.14 | 1.33 | 1.26 |
| 12 | 0.97 | 1.17 | 1.21 | 1.13 |

**LPM block without the host tier** (`warmfork1`, `--schedule-policy lpm` only, the `evict2` server). Modal's
workspace hit its spend limit as this run finished its last arm, so the container was killed before
analyze.py ran; the step and per-call records were complete on the volume (240 calls per branch at
every step, one exception below) and the same-work check was done directly from them: every
response identical to the isolated arm's in every arm and branch (240 / 240), except `k2stag`'s
`ctrl` branch, where the proxy's upstream connection dropped once at step 9 (aiohttp
`ServerDisconnectedError`, returned as HTTP 500; the server log shows no error), agent 1 lost that
step and 15 of the later 239 responses differ. That arm's wall is from a branch doing slightly less
work; the proxy should retry a disconnected upstream once.

| arm | layout | wall s | vs iso | restore s (cached / prompt tokens) | step-5 wall ctrl / b1 | step-5 hit ctrl / b1 | b1 hit steps 6 / 7 | hit steps 10/11/12 ctrl | b1 | behind iso from step |
|---|---|---|---|---|---|---|---|---|---|---|
| `iso_int` | sequential | 814.1 | 1.00 | - | 27.4 / 27.2 | 0.01 / 0.01 | 0.75 / 0.78 | 0.67/0.51/0.44 | 0.68/0.54/0.47 | - |
| `seqwarm_int` | sequential | 792.1 | 0.97 | 13.8 and 14.0 (2k / 137k) | 13.4 / 13.3 | 0.76 / 0.77 | 0.75 / 0.78 | 0.67/0.52/0.43 | 0.66/0.53/0.46 | never |
| `k2_int` | concurrent | 887.8 | 1.09 | - | 33.7 / 33.7 | 0.77 / 0.01 | 0.75 / 0.78 | 0.47/0.29/0.27 | 0.59/0.47/0.37 | 10 |
| `k2stag_int` | staggered | 894.9 | 1.10 | - | 27.4 / 26.0 | 0.01 / 0.99 | 0.90 / 0.83 | 0.57/0.38/0.24 | 0.51/0.40/0.27 | 5 |
| `k2warm_int` | staggered | 869.4 | 1.07 | 1.0 (137k / 137k, still resident) | 13.4 / 14.4 | 0.76 / 0.99 | 0.90 / 0.83 | 0.51/0.47/0.34 | 0.43/0.34/0.34 | 9 |

| step | seqwarm | k2 | k2stag | k2warm |
|---|---|---|---|---|
| 5 | 0.49 | 0.62 | 1.12 | 0.65 |
| 6 | 0.69 | 0.67 | 0.86 | 0.71 |
| 7 | 0.79 | 0.72 | 0.89 | 0.80 |
| 8 | 0.85 | 0.80 | 1.02 | 0.98 |
| 9 | 0.90 | 0.95 | 1.19 | 1.28 |
| 10 | 0.93 | 1.01 | 1.29 | 1.38 |
| 11 | 0.95 | 1.13 | 1.33 | 1.30 |
| 12 | 0.97 | 1.09 | 1.10 | 1.07 |

The two blocks agree on everything that matters: the warm start is 0.97 of the isolated arm in
both, the step-5 hits are the same to the second decimal, the receiver's 0.99 / 0.90 / 0.83 is the
same, and the staggered arms end 7-21% over the isolated one in both. The concurrent arm is 1.09 of
the isolated arm here against 1.06 in `evict2` (same server, same personas, nine days apart). In
the k2 arm the branch that gets the fork hit at step 5 is whichever arrives second: `b1` in the
host-tier block, `ctrl` here.

**Against the predictions.** The cache side came out as written: step-5 hits 0.76-0.77 for a
warm-started branch (predicted 0.78), 0.99 for the staggered receiver (0.98), 0.90 / 0.83 at
steps 6-7 (0.89-0.91 / 0.80), own-cache level from step 8. The wall side did not: the snapshot
warm start is worth 2.6% of the sequential arm (predicted 7-9%), and both staggered arms end
13-21% *over* the isolated arm (predicted 7-11% under). Three reasons, all visible in the tables.

1. *The warm start saves exactly one half of one step.* A warm branch's step 5 takes 13.9 s
   instead of 28 s; nothing changes afterwards, as the offline bound said (17% of the branch's
   prefill tokens, all at the first step). But step 5 is the cheapest step of the eight (the
   prompts are shortest), and steps 9-12 are 69% of the arm (433 of 628 s), so 14 s per branch
   is 4.5% of the arm, and run-to-run noise at step 12 (164 vs 172 s) eats part of it. The
   per-token model overpredicted because a step's wall is not linear in its uncached tokens:
   from the server log, step 5 is 7.3 s of decode (207 forwards for the 30 agents' 3k output
   tokens) in both cases, under 5 s of prefill when warm and 20 s when cold.
2. *Restoring by recompute costs what it saves.* Re-prefilling the snapshot's 137k tokens took
   14.2 s per branch, the same as the 14.1-14.3 s it then saved at step 5, because both are the
   same prefill. "Save the KV before the fork as part of the snapshot" only pays if the restore is
   a copy, not a recompute: a host-to-device copy of 137k tokens is 18.8 GB of KV for this model
   (137 KB per token), 1-2 s at PCIe rates, and the hierarchical cache re-confirmed the resident
   KV in 1.5 s in the `k2warm` arm. So the idea is worth about 12 s per branch per fork on this
   workload, 2% of an 8-step branch, more for shorter branches or more frequent forks.
3. *Staggering costs more than fork sharing earns.* The receiver's steps 5-7 go from 0.77 / 0.79
   / 0.78 to 0.99 / 0.90 / 0.83 hits, worth about 15 s, but the one-step offset puts the
   receiver's last step alone on the GPU after the donor is done (93-126 s of solo tail, the most
   expensive step of the branch) and, in the harness as written, boots the receiver's process
   after the gate instead of in parallel (13 s). The concurrent arm without a stagger (`k2`)
   beats both staggered arms. And all three concurrent arms fall behind the isolated one for good from
   step 10 (`k2warm`, `k2stag`) or 11 (`k2`), as in `evict2`: two branches' trees (550-800k tokens each by steps 10-12) exceed
   the device pool, hits drop to 0.3-0.7 and a shared step costs more than two sequential ones.
   The 670k-token host tier did not change that for two branches.

**The hierarchical cache is the real win in this run, and it is on the single-branch side.** Same
day, same personas, same server flags plus the host tier: the isolated arm went from 814.1 s
(`warmfork1`) to 628.3 s (`warmfork_hic`), -23%, because its own prefixes survive the overflow at
steps 10-12 (hits 0.74-0.85 instead of 0.44-0.68; steps 5-9 are within 1-2 s per step in the two
blocks); the warm sequential arm from 792.1 to 611.9 s (-23%), the concurrent arm from 887.8 to
736.6 s (-17%), the staggered arms from 894.9 / 869.4 to 762.2 / 709.5 s (-15% / -18%). `evict2`'s
LPM block (807.9 s isolated, 856.6 s concurrent) sits where `warmfork1` does. That is Michelle's item 3
(KV-cache capacity) answered without any branch-aware logic: a host-memory tier keeps a branch's
own history cached through the growth that evicts it on the device alone.

**What this means for the proposal's step.** Warming every branch from the snapshot's KV works
mechanically (the harness does it, hits match the overlap numbers) and is cheap if the snapshot
keeps its KV in host memory, but it is a 2-4% effect on this workload because the shareable
prefix is only the pre-fork history, and that is 17% of one step's tokens, not of the branch.
Co-scheduling branches "only while they share the same prefixes" means three steps at most, and
the stagger it needs costs a solo step at the end that is bigger than the three steps' savings
at K = 2. The order of levers on this workload is therefore: keep each branch's own prefixes
(host tier or a prompt memory window), then admission order (LPM), then the fork. A within-step
ordering that admits the donor's step-5 requests before the receiver's at the proxy, with no
stagger, would get the receiver's 0.99 hit without the solo tail; it is bounded by the same
15 s.
