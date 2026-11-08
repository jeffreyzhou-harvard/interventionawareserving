# Midterm report: Jeffrey's sections (Workload 1 telemetry, deterministic inference, next steps)

Drafted 2026-11-08 against the current Overleaf PDF (`CS2430_Midterm_Project_Report.pdf`, 3 pages). Written
to be pasted into the ICML template; each heading below names the slot it goes into.

Porting notes

- **2.1** is empty in the current PDF; the text under "2.1" fills it and refers to **Figure 3**
  (`docs/figures/w1_crossover.pdf`, column width; `docs/figures/make_w1_crossover.py` regenerates it) and
  **Table 1**.
- The determinism text continues **2.3 Reproducibility Controls** after Michelle's two bullets (which cover
  the platform side). If 2.3 gets long, make it **2.4 Deterministic inference** with the same text. It
  refers to **Table 2**.
- **Section 3** keeps Michelle's first bullet; the bullets below follow it and replace the placeholder.
- Length: about 1,600 words plus a figure and two tables, roughly 1.8 pages, which puts the report at the
  4-page cap. If it runs over, cut in this order: Table 2 (its last column and the sentence "In the full
  workload ..." carry it), the Cannon K = 4 sentence in 2.1, the last Section 3 bullet.
- Every number comes from `runs/modal/{evict1,evict2,rumour1*}/pilot/summary.json` and `crossover.json`
  (raw telemetry on the repo's `telemetry-2026-11-07` release), or from Michelle's
  `docs/w30_cross_job2_diagnosis.md` for the Cannon K = 4 figures. Round as you like.
- BibTeX for the new citations is at the end.

---

## 2.1 Initial Telemetry of Representative Workload 1: Information Diffusion Test

**Setup.** Workload 1 runs on OASIS through our harness, which adds the snapshot/fork layer and the
reproducibility controls of Section 2.3 and records every LLM call on the client, in a proxy and inside the
server (per-request queue, prefill and decode times, cached tokens, every eviction and refused admission). A
world of 30 agents runs three warm-up steps, is snapshotted, and is forked into a control branch and an
intervention branch in which one agent posts a rumour at the fork; each branch then runs eight steps, so a
branch step is 30 LLM calls and a pair of branches is 480. The model is Qwen3-4B-Instruct-2507 served by
SGLang 0.5.10 in deterministic mode, with a 64k context and a KV pool of 448k tokens, on one A100 80 GB
(the image and flags of our Cannon jobs; these runs were on Modal). Two arms do identical work. The
*sequential* arm runs the branches one after the other with the cache flushed in between, which is what a
researcher gets today; the *concurrent* arm runs both at once against one server. Each arm reports wall time,
prefix-cache hit (cached over prompt tokens), KV-pool pressure and, as the accuracy check, the fraction of
its prompts identical to the sequential arm's.

**Workload shape.** OASIS agents carry their whole history, so prompts grow by about 3k tokens per step,
from a mean of 6k tokens at the first step after the fork to 26k at the eighth (maximum 43k), while replies
are tool calls of 161 tokens (median). Per arm, 7.2M prompt tokens are processed against 74k generated
tokens: unlike Workload 2, this workload is prefill-bound, and the prefix cache rather than decode batching
decides its cost. The reuse is lopsided. Within a branch, 78% of a step's prompt tokens repeat the agent's
previous prompt; across branches only 3% of all tokens are shared, nearly all at the first step after the
fork (48% at step 1, 8% at step 2, under 1% from step 4), because one changed post changes every agent's
feed: the number of agents whose prompts are identical in the two branches falls 26, 14, 2, 0 of 30 over the
first four steps. The KV pool binds early. A single branch step's prompts exceed the pool from the fifth
step after the fork and the two branches' together from the second (top axis of Figure 3), and the server is
busy 98.5-99.8% of each arm's wall, so there is no idle GPU time for a client-side scheduler to recover at
this world size. Our Cannon runs at K = 4 branches showed the same regime more severely: every K = 4 arm was
under KV pressure for 93-100% of its step wall and slower than running the branches one by one (0.69-0.98 of
sequential throughput), with LPM admission 11-17% faster than FCFS; they predate the fix of Section 2.3, so
their arms did not do exactly identical work. The runs below do.

**Results.** Figure 3 and Table 1 compare the arms under SGLang's default scheduling (FCFS admission, LRU
eviction) and three alternatives, each on its own server. Concurrency wins while the cache holds and loses
once the pool overflows. Through the first three steps after the fork the concurrent arm needs 57-70% of the
sequential wall, because larger batches make an uncached prompt token 14% cheaper (0.22 against 0.25 s per
1k tokens). Under the defaults its cache hit then collapses from 0.8 to 0.0 between steps 4 and 7
(Figure 3b) and its cumulative wall ends 16% above the sequential arm's [1102 vs 950 s]; three runs of this
configuration agree on the shape and differ in where the collapse starts (step 4-6) and how deep it goes
(1.23-1.48). The server records say why. All 30 agents of a branch step submit within 0.1 s; FCFS admits the
requests that fit and, to make room for them, evicts the cached prefixes of those still waiting, which must
then be prefilled from scratch and evict more in turn. Admitting by longest cached prefix instead
(`--schedule-policy lpm`) made the sequential arm 15% and the concurrent arm 22% faster [808 and 857 s],
kept the concurrent arm level with the sequential arm through step 6 and left it 6% behind at step 8 with a
cache hit of 0.32 instead of 0.0; two runs of each configuration agree. The eviction policy is irrelevant
here: MRU, which should suit a cyclic scan over a working set larger than the pool, changed nothing for the
concurrent arm [1097 s] and slowed the sequential arm by 9%. Admitted requests lock their cache paths, so
whatever the policy, the only evictable entries are the waiting agents' prefixes from the previous step;
admission order decides who waits and loses its prefix. What remains after LPM is structural, two branches'
prompts in one pool, so the remaining lever is prompt growth itself (Section 3). Every concurrent arm in
Table 1 produced prompts identical to its sequential arm's at all 480 calls, so the timings compare exactly
the same work.

**Table 1.** Workload 1, two branches, eight steps after the fork, one server per row (A100 80 GB, SGLang
0.5.10, deterministic). Wall is the time to finish both branches. "Level through" is the last step at which
the concurrent arm's cumulative wall was at or below the sequential arm's. Cache hit is at step 8 after the
fork. In every row the concurrent arm's prompts were identical to the sequential arm's at 480 of 480 calls.

| Admission / eviction | Sequential wall (s) | Concurrent wall (s) | Concurrent / sequential | Level through step | Cache hit at step 8, sequential / concurrent |
|---|---|---|---|---|---|
| FCFS / LRU (SGLang default) | 950 | 1102 | 1.16 | 4 | 0.20 / 0.01 |
| FCFS / MRU | 1037 | 1097 | 1.06 | 4 | 0.06 / 0.01 |
| LPM / LRU | 808 | 857 | 1.06 | 6 | 0.43 / 0.32 |
| LPM / MRU | 806 | 878 | 1.09 | 6 | 0.45 / 0.26 |

**Figure 3 caption.** Workload 1 on one A100 80 GB: two branches of a 30-agent OASIS world run concurrently
against one SGLang server versus one after the other. (a) Cumulative wall of the concurrent arm over the
sequential arm, by step after the fork, under SGLang's default scheduling (FCFS admission, LRU eviction) and
with longest-prefix-match admission; thick lines are the main run, thin lines repeat runs. The top axis gives
the two branches' prompt tokens per step as a multiple of the 448k-token KV pool. (b) Prefix-cache hit per
step (cached over prompt tokens) for the concurrent arm (solid, mean of the two branches) and the sequential
arm (dashed). Concurrency wins while the pool holds the working set and loses once it does not; admission
order sets how much of the cache survives. Both arms did identical work: every prompt in the concurrent arm
was identical to the sequential run's.

---

## 2.3 Reproducibility Controls, continued (or a new 2.4 Deterministic inference)

**Deterministic inference.** Platform-level determinism is not enough: the model must return the same tokens
whether a branch runs alone or beside others. SGLang's deterministic mode (batch-invariant kernels and seeded
sampling, after He et al., 2025) promises this, and the harness checks it through *same-work*: the fraction
of (agent, step) prompts in a concurrent run that are byte-identical to the sequential run of the same
branch. In our Cannon runs at K = 4 same-work was 0.25-0.69, and every divergence compounded, since one
changed reply changes every later feed. Nearly all divergent calls had different cached-prefix lengths in the
two runs, but 0.6-4% diverged with the same prompt, seed and cached length, so the cause was not obvious.

**Cause.** We isolated it outside OASIS with a reproducer: a 10k-token prompt is generated cold, then again
after warming the cache with prefixes of it, and the outputs are compared token by token and logprob by
logprob. Batch composition is invariant (the prompt gives bit-identical output alone and in batches of 8 and
32); the prefix cache is not. SGLang inserts each finished request's prompt *and generated output* into its
radix cache, and KV written by the decode kernel is not numerically interchangeable with the KV the prefill
kernel writes for the same token. Whenever a later prompt's cache hit extends by even one token into KV that
was generated rather than prefilled, the logits change (text diverges from the 19th generated token, logprobs
by up to 0.14). Every OASIS reply is a tool call that reappears verbatim in that agent's next prompt, so
whether its KV is reused (a hit) or recomputed (after an eviction) decides the next output; and a hit on the
other branch's prefilled copy of the same prompt differs from a hit on the agent's own decoded reply, which
explains the equal-length divergences. SGLang's own determinism test misses the case (a 100-token prefix with
one decoded token), and the current release (0.5.23) still caches outputs.

**Fix and verification.** We keep generated tokens out of the radix cache: SGLang 0.5.10 has the switch
(`disable_finished_insert`) but nothing sets it, and a small import-time hook in our harness does. The cache
then holds only prefill-written KV, which the reproducer shows to be bit-identical to a cold prefill at every
prefix length (12 warm-up variants, both batch sizes). In the full workload (Table 2) same-work rose from
0.62, collapsing to zero once the pool filled, to 1.00 at every step, with the cache hit unchanged (0.64
against 0.62) and the run no slower: the next step re-prefills the previous reply, about 160 tokens of a
6-26k prompt. Turning the cache off also gives 1.00, at 1.9x the time. Every concurrent arm we have run since
(eight arms, 3,840 calls) matched its sequential arm exactly. This gives the project its accuracy metric for
the serving work, exact identity of every prompt and reply with the sequential run, checked on each
optimisation, and we are reporting the defect upstream with the reproducer.

**Table 2.** Same-work by step after the fork (fraction of the concurrent arm's 60 prompts per step identical
to the sequential arm's), Workload 1, two branches. Wall is the sequential arm's.

| Server | Steps 1-4 | 5 | 6 | 7 | 8 | Overall | Sequential wall (s) |
|---|---|---|---|---|---|---|---|
| SGLang 0.5.10, deterministic, radix cache on (as shipped) | 1.00 | 0.78 | 0.17 | 0.00 | 0.00 | 0.62 | 630 |
| SGLang 0.5.23, same flags | 1.00 | 0.18 | 0.00 | 0.00 | 0.00 | 0.52 | 849 |
| 0.5.10, radix cache off | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1068 |
| 0.5.10, generated tokens kept out of the cache (ours) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 553 |

(Optional footnote: the first two rows ran with a 32k context and a few calls at steps 7-8 exceeded it; the
divergence begins at step 5, before any of them.)

---

## 3. Plan for Remaining Time (bullets to follow Michelle's first bullet)

- **KV-cache management across branches.** Workload 1 fixed the regime we optimise for: prefill-bound,
  prompts growing 3k tokens per step, two branches overflowing the pool from the second step after the fork,
  and concurrency paying off only while the cache holds (Figure 3). Of the server-side knobs, admission order
  matters (LPM: 15-22% faster, now the default in all our plans) and eviction policy does not (with 30
  simultaneous arrivals it has no choice to make); the residual 6% deficit is structural. Next we attack the
  working set itself: (i) a memory window or summarisation of agent history in the client, which bounds
  prompt growth but changes the simulation and so is itself an accuracy experiment under the same-work
  protocol; (ii) step-aware admission that admits one branch's whole step before the next branch's, so a
  branch's prefixes are reused before they are evicted, bounded offline first from the per-request records we
  already collect; (iii) repeating the comparison on Cannon at K = 4 and 8 and on the 111-agent world with
  the fix in place, reported against the working-set ratio (K x agents x prompt tokens / pool) so that the
  crossover carries to other GPUs and models.
- **Intervention-aware prefix sharing.** Cross-branch sharing is 48% of prompt tokens at the first step after
  the fork and under 1% by the fourth, so the sharing opportunity is at the fork. We will warm every branch
  from the snapshot's KV (run all branches' first step together, or persist the pre-fork KV with the
  snapshot) and co-schedule branches only while they still share; past that point the gain from concurrency
  is batching, not sharing, and the benchmark should say so.
- **Accuracy protocol.** Exact same-work (every prompt and reply identical to the sequential run) is the
  accuracy check for every optimisation from now on. We will rerun the Cannon K = 4 arms with the fix,
  measure the cost of deterministic mode (1.5-1.7x in our timing pilot) and which gains survive on a normal
  server, and file the SGLang defect upstream with the reproducer.
- **Carrying the telemetry to Workload 2.** Raising concurrency in the multiagent-collusion client (first
  bullet) moves vLLM into the same KV-bound regime. We will add the same per-request records there (prefix
  hits, preemptions, queue time, pool pressure) and test admission order and pool pressure against the
  fidelity check of Section 2.2, under the fixed apply order of Section 2.3.
- **Intervention design for Workload 1.** A seeded rumour reached 18 of 30 agents and changed every feed
  within four steps, but on OASIS's empty initial follow graph with a random recommender the identity of the
  seeding agent barely matters, so the seven seeder branches in our plans are close to replicates. To make
  "which starting agent spreads a rumour fastest" discriminating we will seed a follow graph (or compare
  distinct messages: rumour, correction, counter-rumour), which also sets how much the branches share.

---

## BibTeX for the new citations

```bibtex
@inproceedings{zheng2024sglang,
  title     = {{SGLang}: Efficient Execution of Structured Language Model Programs},
  author    = {Zheng, Lianmin and Yin, Liangsheng and Xie, Zhiqiang and Sun, Chuyue and Huang, Jeff and Yu, Cody Hao and Cao, Shiyi and Kozyrakis, Christos and Stoica, Ion and Gonzalez, Joseph E. and Barrett, Clark and Sheng, Ying},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024}
}

@misc{yang2024oasis,
  title  = {{OASIS}: Open Agent Social Interaction Simulations with One Million Agents},
  author = {Yang, Ziyi and Zhang, Zaibin and Zheng, Zirui and Jiang, Yuxian and Gan, Ziyue and Wang, Zhiyu and Ling, Zijian and Chen, Jinsong and Ma, Martz and Dong, Bowen and Gupta, Prateek and Hu, Shuyue and Yin, Zhenfei and Li, Guohao and Jia, Xu and Wang, Lijun and Ghanem, Bernard and Lu, Huchuan and Lu, Chaochao and Ouyang, Wanli and Qiao, Yu and Torr, Philip and Shao, Jing},
  year   = {2024},
  note   = {arXiv:2411.11581}
}

@misc{he2025nondeterminism,
  title        = {Defeating Nondeterminism in {LLM} Inference},
  author       = {He, Horace and {Thinking Machines Lab}},
  year         = {2025},
  howpublished = {\url{https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/}}
}

@misc{qwen3,
  title  = {Qwen3 Technical Report},
  author = {{Qwen Team}},
  year   = {2025},
  note   = {arXiv:2505.09388}
}
```
