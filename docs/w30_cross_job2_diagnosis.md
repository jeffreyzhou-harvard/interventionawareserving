# w30 cross_job2 (56956550): diagnosis

Job 56956550, `gpu` partition, one A100 80 GB (holygpu8a22201), commit 7db4e1f. COMPLETED in 3 h 55 min
(about 58 core-hours billed). All 10 arms ok; no items skipped by the deadline guard. Outputs on the VM:
`outputs/pilot/w30_cross_job2_56956550/` (`summary.json` from analyze.py; supervisor scripts and raw outputs
in `supervisor/`). Supervised live by one agent until 21:07 Cannon time, then by a second (2026-11-02).
References: cross_job1 56956530 (isolated sequential runs `iso_int`, `iso_rep`, same commit, other node).

Measured unless marked *inference*.

## Health

- Feed refreshes: 9,690 of 9,690 succeeded in all four blocks. Every sim_meta (41) carries
  `oasis_patches: ["quote_post_num_reports"]`. The quote-post patch works on a GPU.
- Calls: 9,690, all status 200, no length cuts, 0 retractions, 0 aborted requests.
- Not client-bound (clients use 0.04 cores; server 1.06). GPU never idle inside an arm: wall / server-busy
  is 1.000-1.001 for every arm, so the gain-2 bound is 1.0 throughout.
- Start-up: staged in 133 s, server ready in 79 s, warm-up 50 s.
- Follow actions never occurred (none in any block), so `--stable-ids` for follows is still untested.

## Arm walls, cache hit, gain_1

gain_1 = isolated sequential wall (cross_job1: iso_int 1008.7 s, iso_rep 988.0 s) / K=4 arm wall.
Caveat: branches diverge from step 8, so the K=4 arms do slightly different work after that (prompt size per
call is the same within 1%).

| Workload | Arm | Run | Wall (s) | Cache hit | gain_1 | Queue p50/p90 (s) |
|---|---|---|---|---|---|---|
| int | fcfs | 1 | 1279 | 0.42 | 0.79 | 24 / 203 |
| int | fcfs (restart) | 2 | 1274 | 0.43 | 0.79 | 24 / 199 |
| int | lpm | 1 | 1032 | 0.57 | 0.98 | 14 / 134 |
| int | lpm (same server) | 2 | 1084 | 0.54 | 0.93 | 15 / 132 |
| int | stagger (fcfs) | 1 | 1280 | 0.43 | 0.79 | 23 / 151 |
| rep | fcfs | 1 | 1426 | 0.30 | 0.69 | 42 / 220 |
| rep | fcfs (restart) | 2 | 1431 | 0.30 | 0.69 | 39 / 216 |
| rep | lpm | 1 | 1218 | 0.43 | 0.81 | 16 / 154 |
| rep | lpm (same server) | 2 | 1337 | 0.36 | 0.74 | 18 / 146 |
| rep | stagger (fcfs) | 1 | 1425 | 0.31 | 0.69 | 40 / 185 |

- Every K=4 arm is slower than running the four branches one after another (gain_1 < 1). lpm comes closest
  (0.93-0.98 on int).
- lpm vs fcfs: -17% wall on int (mean 1058 vs 1277 s), -11% on rep (1277 vs 1428 s).
- Repeat spread: fcfs after a server restart 0.4% (int) / 0.3% (rep); lpm on the same server 5% (int) /
  10% (rep). The lpm-fcfs gap is outside the spread for int; for rep it is about the size of lpm's own spread.
- Staggered arrival (1 step offset) gives the same wall as concurrent fcfs (within 0.1%).
- lpm cache reuse: realised cached fraction 0.54-0.57 vs 0.42 (int), 0.36-0.43 vs 0.30 (rep). Missed reuse
  (cacheable tokens recomputed) 3.2-3.5M vs 4.8M (int), 4.4-5.2M vs 5.8M (rep). The sharing bound is 0.85
  (int) / 0.83 (rep), so even lpm realises only about two thirds of it.

## KV pressure

Pool 448,492 tokens. Working set (all four branches' prompts) is 3.1x the pool.

| Arm | First refusal (s into arm) | Refused-admission s (% of wall) | Evicted tokens (pool-fulls) | Peak protected |
|---|---|---|---|---|
| fcfs int / fcfs2 int | 87 / 87 | 497 / 508 (39-40%) | 6.1M (13.6) | 0.985-0.987 |
| fcfs rep / fcfs2 rep | 55 / 56 | 558 / 560 (39%) | 7.5M (16.7) | 0.986 |
| lpm int r0 / r1 | 96 / 93 | 322 / 330 (30-31%) | 4.4-4.7M (10) | 0.984-0.986 |
| lpm rep r0 / r1 | 58 / 57 | 370 / 434 (30-32%) | 6.0-6.8M (13-15) | 0.986-0.988 |
| stagger int / rep | 124 / 90 | 513 / 546 (38-40%) | 6.1-7.4M (13.5-16.5) | 0.987-0.988 |

- First pressure: step 7 (int) and step 5-6 (rep) of the branch steps (branch steps are 5-12).
- Arm-steps under pressure (any refusal or eviction in the step window): 69 of 83 (all warm-up steps
  clean); 98% of summed step wall. Every K=4 arm runs under pressure for 93-100% of its step wall.
- 77% of evicted tokens had been idle 1-10 s, 15-28% under 1 s: the cache throws away prefixes that the
  next step needs again. Missed reuse grows with step (fcfs rep: 0.17M at step 7, 1.9M at step 12).
- No retractions anywhere, so there was no re-prefill cost from retraction. The cost shows up as queueing
  (queued mean 51-53 under fcfs vs 34-38 under lpm) and recomputation.
- Even one branch alone (cross_job1 iso runs) hits the limit at steps 10-12: 1-16 refused s and up to 0.4M
  evicted per step. So this is not only a K=4 effect: by step 10 one 30-agent world is about one pool.

## Same-work (deterministic outputs)

Method: calls keyed by (agent, step, call), prompt = hash of request messages, output = hash of content and
tool-call names and arguments. Full pairwise table: `supervisor/cmp_final.txt`.

- Against the isolated runs: prompt-identical fraction 0.50-0.69 (int), 0.25-0.59 (rep). All arms match
  30/30 through step 7. Divergence starts at step 8 (int) and steps 7-8 (rep), then compounds: by step 10,
  0-2 of 30 prompts match, because one changed post changes every agent's feed.
- Nearly all divergences have very different cached-prefix lengths in the two runs (e.g. 10319 vs 57), the
  known non-invariance of deterministic mode to cached-prefix length.
- **Not explained by cached length:** identical prompt, seed and cached-token count, different output.
  Rates among such calls:
  - against the isolated runs: 0-0.5% in every comparison;
  - fcfs vs fcfs after restart: int 4/697 (0.6%), rep 0/636;
  - lpm run 1 vs run 2 on the same server: int 10/504 (2.0%), rep 0/400;
  - fcfs vs lpm: int 24-28/690 (3.5-4.0%), rep 0-1/600;
  - stagger vs others: int 11-14/310-385 (3.4-3.7%), rep 0/150-330;
  - cross-node (cross_job1 vs cross_job2): 0.8-0.9% for the same arm.
  All are at steps 8-11, all on the intervention workload (rep is 0-0.2%). The supervisor's earlier checks
  found the request's own prefill batch identical in most cases; what differs is the running batch around
  it. The same few requests diverge repeatedly (e.g. ctrl agent 10 step 9, b1 agent 10 step 9).
  *Inference:* deterministic mode here is not invariant to batch composition under heavy KV pressure;
  which requests share a batch changes when refusals and evictions reorder admission. Why only the int
  workload shows it is open (it has more cross-branch prefix sharing, so more equal-cache pairs exist to
  diverge).

## What this means for the KV decision

The decision (2026-11-01) was to defer the KV fix and reassess if limits are hit often. Measured:
limits are hit in every K=4 arm, from the 1st-3rd branch step, for 93-100% of each arm's step wall, and
a single branch alone hits them by step 10. Same-work against the isolated runs is 0.25-0.69, and fixing
cached-length invariance alone would not reach 1.0: 0.6-4% of equal-cache calls also diverge, and each
divergence changes every later prompt. *Inference:* at w30 with 8 branch steps on one A100, KV pressure
is the normal operating regime, not an occasional event, so any K=4 vs isolated comparison of
deterministic same-work is confounded until the pool fits the working set, prompts stop growing that
fast, or the comparison is restricted to steps 5-7. The decision is Michelle's.
