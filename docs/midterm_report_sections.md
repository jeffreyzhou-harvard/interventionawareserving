# Midterm report: Jeffrey's sections (Workload 1 telemetry, deterministic inference, next steps)

Drafted 2026-11-08 against the current Overleaf PDF (`CS2430_Midterm_Project_Report.pdf`), in the voice of
the existing sections. Each heading below names the slot it goes into.

Porting notes

- **2.1** is empty in the current PDF; the text under "2.1" fills it. It refers to **Figure 3**
  (`docs/figures/w1_crossover.pdf`, column width; `docs/figures/make_w1_crossover.py` regenerates it) and
  **Table 1**. The LaTeX for both floats is in `docs/midterm_report_floats.tex`, in the template's own
  conventions and compiled against it: paste it into 2.1 right after the paragraph that first mentions
  them ("Figure 3 and Table 1 compare the two arms ..."), upload the figure PDF to a `figures/` folder in
  the Overleaf project, and write the references as `\cref{fig:w1-crossover}` and `\cref{tab:w1-policies}`
  instead of the literal "Figure 3" and "Table 1" used below. Since 2.1 comes before 2.2, this figure will
  be numbered 1 and Michelle's become 2 and 3; any "Figure 1" typed literally in her text needs a `\cref`.
- The determinism text is a **third bullet for 2.3** (after "We introduced a deterministic action
  application order...") followed by two paragraphs. If 2.3 gets long, the bullet and paragraphs can become
  **2.4 Deterministic inference** unchanged.
- **Section 3** keeps the existing first bullet; the bullets below follow it and replace the placeholder.
- About 1,900 words of prose plus the figure and one table, roughly two pages, so the report lands a little
  over four. If it runs over, cut in this order: the Cannon sentence in 2.1, the last Section 3 bullet, the
  parenthetical about equal cached lengths in 2.3, then the "Share prefixes" bullet in Section 3.
- Numbers come from `runs/modal/{evict1,evict2,rumour1*}/pilot/summary.json` and `crossover.json` (raw
  telemetry on the repo's `telemetry-2026-11-07` release) and, for the Cannon four-branch runs, from
  Michelle's `docs/w30_cross_job2_diagnosis.md`.
- BibTeX for the new citations is at the end.

---

## 2.1 Initial Telemetry of Representative Workload 1: Information Diffusion Test

We ran the information-diffusion workload on OASIS through our own harness, which adds the snapshot and
restore layer and the reproducibility controls described in section 2.3, and records every LLM call from
the client, through a proxy and inside the serving engine (including every cache eviction and every request
the server refused to admit for lack of KV-cache space). A world of 30 agents runs for three warm-up steps,
is snapshotted, and is then forked into a control branch and an intervention branch in which one agent posts
a rumour at the fork. Each branch runs for eight more steps, so a branch step is 30 LLM calls and a pair of
branches is 480 calls. We serve Qwen3-4B-Instruct-2507 with SGLang in deterministic mode on one A100 80GB,
with a 64k context window and a KV cache that holds about 448k tokens (the same image and flags as our
Cannon jobs). We compare two arms that do exactly the same work: a sequential arm, which runs the two
branches one after the other with the cache flushed in between (what a researcher gets today), and a
concurrent arm, which runs both branches at once against one server.

The first thing the telemetry showed is that this workload is the opposite of the multiagent collusion one.
OASIS agents carry their whole history in the prompt, so prompts grow by about 3k tokens every step (from
about 6k tokens at the first step after the fork to about 26k at the eighth), while the replies are short
tool calls (~160 tokens). Each arm processes about 7.2M prompt tokens but generates only 74k, so almost all
of the time goes to prefill, and how much of each prompt is already in the prefix cache decides the runtime.
The reuse is also lopsided. Within a branch, about 78% of each step's prompt tokens repeat the agent's own
prompt from the previous step. Across branches, only about 3% of all tokens are shared, almost all of them
at the first step after the fork: one changed post changes every agent's feed within four steps, so the two
branches stop sharing prompts almost immediately. Finally, the KV cache binds early. The prompts of a single
branch step exceed the cache from the fifth step after the fork, and the two branches' together from the
second (see the top axis of Figure 3). The server was busy for over 98% of each arm's runtime, so there is
no idle GPU time for a client-side scheduler to recover at this world size. Our earlier runs on Cannon with
four branches saw the same regime more severely (the cache was under pressure for 93-100% of every arm's step
time, and running four branches concurrently was slower than running them one after the other), but they
predate the fix described in section 2.3, so their arms did not do exactly identical work. The runs below do.

Figure 3 and Table 1 compare the two arms under SGLang's default scheduling (first-come-first-served
admission and LRU eviction) and under three alternatives, each on its own server. Running the branches
concurrently wins while the cache holds and loses once it overflows. For the first three steps after the
fork the concurrent arm needs only 57-70% of the sequential arm's time: at the fork step the intervention
branch's prompts are almost entirely still cached from the control branch, and after that it batches two
branches' prefills together (an uncached prompt token is about 14% cheaper). With the default scheduling, the
concurrent arm's cache hit rate then collapses from 0.8 to zero between the fourth and seventh step (Figure
3b), and it finishes 16% slower than the sequential arm; three runs of this configuration agree on the shape.
The server records explain why. All 30 agents of a branch step submit their requests within a tenth of a
second. FCFS admits the requests that fit and, to make room for them, evicts the cached prefixes of the
requests that are still waiting, which then have to be prefilled from scratch and evict more in turn.
Switching admission to longest-prefix-match (SGLang's `--schedule-policy lpm`) made the sequential arm 15%
faster and the concurrent arm 22% faster, kept the concurrent arm level with the sequential arm through the
sixth step, and left it only 6% behind at the end, with a cache hit rate of about 0.3 instead of zero (we ran
each configuration twice and both runs agree). The eviction policy, on the other hand, made no difference:
MRU eviction, which should suit a workload that touches every agent's prefix once per step, changed nothing
for the concurrent arm and slowed the sequential arm by 9%. This is because admitted requests lock their
cache entries, so whichever policy is used, the only entries that can be evicted are the prefixes of the
agents still waiting. Admission order decides who waits and loses its prefix; what remains after LPM is
structural (two branches' prompts do not fit in one cache), so the remaining lever is the prompt growth
itself (see section 3). In every configuration the concurrent arm produced prompts identical to the
sequential arm's at all 480 calls, so these timings compare exactly the same work.

**Table 1.** Workload 1 on one A100 80GB: two branches, eight steps after the fork, one server per row.
Runtime is the time to finish both branches. "Level through" is the last step at which the concurrent arm's
cumulative time was at or below the sequential arm's. Cache hit rate is at the last step, sequential /
concurrent. In every row the concurrent arm's prompts were identical to the sequential arm's at all 480
calls.

| Admission / eviction | Sequential (s) | Concurrent (s) | Concurrent / sequential | Level through step | Cache hit at step 8 |
|---|---|---|---|---|---|
| FCFS / LRU (SGLang default) | 950 | 1102 | 1.16 | 4 | 0.20 / 0.01 |
| FCFS / MRU | 1037 | 1097 | 1.06 | 4 | 0.06 / 0.01 |
| LPM / LRU | 808 | 857 | 1.06 | 6 | 0.43 / 0.32 |
| LPM / MRU | 806 | 878 | 1.09 | 6 | 0.45 / 0.26 |

**Figure 3 caption.** Two branches of a 30-agent OASIS world run concurrently against one SGLang server
versus one after the other, on one A100 80GB, doing identical work. (a) Cumulative runtime of the concurrent
arm divided by the sequential arm's, by step after the fork, under SGLang's default scheduling (FCFS
admission, LRU eviction) and with longest-prefix-match admission; thin lines are repeat runs. The top axis
shows the two branches' prompt tokens per step as a multiple of the KV cache. (b) Prefix-cache hit rate per
step for the concurrent arm (solid, mean of the two branches) and the sequential arm (dashed).

---

## 2.3 Reproducibility Controls: third bullet and two paragraphs

- We made the LLM serving layer reproducible as well. Even with a fixed application order, the model has to
  return the same tokens whether a branch runs alone or alongside other branches. SGLang's deterministic
  mode (batch-invariant kernels with seeded sampling, following He et al., 2025) is meant to guarantee this,
  and our harness checks it directly with what we call same-work: the fraction of prompts in a concurrent run
  that are byte-for-byte identical to the sequential run of the same branch. In our Cannon runs with four
  branches, same-work was only 0.25-0.69, and every divergence compounded, since one changed reply changes
  every later feed.

Almost all of the divergent calls had a different number of cached prefix tokens in the two runs, which
pointed at the prefix cache rather than at batching. We confirmed this with a small reproducer outside
OASIS: we generate from a 10k-token prompt with a cold cache, then again after warming the cache with
prefixes of the same prompt, and compare the outputs token by token. Batch composition turned out not to
matter (the prompt gives bit-identical output alone and inside batches of 8 and 32), but the cache does.
SGLang inserts each finished request's prompt and its generated output into the prefix cache, and the KV
entries written while decoding are not numerically identical to the ones the prefill kernel would write for
the same tokens. Whenever a later prompt's cache hit extends even one token into generated text, the logits
change. In OASIS every reply is a tool call that reappears verbatim in the agent's next prompt, so whether
that reply's KV is reused from the cache or recomputed after an eviction decides the agent's next action.
(This also explains the few divergences with equal cached lengths: a hit on the other branch's prefilled copy
of the same prompt differs from a hit on the agent's own decoded reply.) SGLang's own determinism test does
not cover this case, and the current release still caches generated tokens, so upgrading does not fix it.

The fix is to keep generated tokens out of the prefix cache. SGLang already has a switch for this but never
sets it, so our harness sets it when the server starts. With the fix, same-work went from 0.62 (1.0 for the
first four steps after the fork, then 0.78, 0.17 and zero once the cache filled) to 1.0 at every step, with
the cache hit rate unchanged and the run no slower, since the next step only has to re-prefill the previous
reply (about 160 tokens of a 6-26k prompt). Disabling the prefix cache altogether also gives 1.0, but takes
1.9 times as long. Every concurrent arm we have run since (eight arms, 3,840 calls) matched its sequential
arm exactly. This gives us the accuracy check we wanted for the serving work: every prompt and reply in an
optimized run must be identical to the sequential run's. We are reporting the bug upstream with the
reproducer.

---

## 3. Plan for Remaining Time (bullets to follow the existing first bullet)

- **Manage the KV cache across intervention branches.** The information-diffusion workload told us which
  regime we are optimizing for: prefill-bound, prompts growing by about 3k tokens per step, two branches
  overflowing the cache from the second step after the fork, and concurrency paying off only while the cache
  holds (Figure 3). Of the knobs the server offers, admission order matters (longest-prefix-match is 15-22%
  faster and is now the default in all of our plans) and eviction policy does not, since with 30
  simultaneous arrivals it has no choice to make; the 6% that remains is structural. So the next step is to
  shrink the working set itself. We will (i) add a memory window or summarization of agent history in the
  client, which bounds prompt growth but also changes the simulation, so it has to be evaluated as an
  accuracy experiment with the same-work check; (ii) try a step-aware admission policy that admits one
  branch's whole step before the next branch's, so that a branch's prefixes are reused before they are
  evicted (we can bound its benefit offline from the per-request records we already collect before building
  it); and (iii) repeat the comparison on Cannon with four and eight branches and on the 111-agent world,
  reported against the working-set ratio (branches x agents x prompt tokens / cache size) so that the
  crossover point carries over to other GPUs and models.
- **Share prefixes across branches only where they actually overlap.** Cross-branch sharing is about half of
  the prompt tokens at the first step after the fork and under 1% by the fourth, so the opportunity is at the
  fork. We will warm every branch from the snapshot's KV cache (by running all branches' first step together
  or by saving the pre-fork cache with the snapshot) and co-schedule branches only while they still share.
  Past that point the gain from concurrency is batching, not sharing, and the benchmark should say so.
- **Use exact same-work as the accuracy check for every optimization.** Now that identical outputs are
  achievable, every optimized run must reproduce the sequential run's prompts and replies exactly. We will
  rerun the Cannon four-branch arms with the fix, measure the cost of deterministic mode (1.5-1.7x in our
  timing pilot) and which gains survive on a normal server, and file the SGLang bug upstream with the
  reproducer.
- **Carry the same telemetry to the multiagent collusion workload.** Raising the number of concurrent
  requests in the MAC client (first bullet) will push vLLM into the same KV-bound regime, so we will record
  the same per-request information there (prefix-cache hits, preemptions, queue time and cache pressure) and
  test admission order against the fidelity check of section 2.2, under the fixed application order of
  section 2.3.
- **Redesign the intervention set for the information-diffusion workload.** A seeded rumour reached 18 of 30
  agents and changed every agent's feed within four steps, but on OASIS's empty initial follow graph it
  barely matters which agent posts it, so the seven seeder branches in our current plans are close to
  replicates of one another. To make "which starting agent spreads a rumour fastest" a question the
  simulation can discriminate, we will seed a follow graph, or compare distinct messages (a rumour, a
  correction and a counter-rumour) instead, which also sets how much the branches share.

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
