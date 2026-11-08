# Review of `CS2430_Midterm_Project_Report (1).pdf` (2026-11-08, 5 pages)

Three parts: factual errors to fix (A), LaTeX and formatting fixes (B), and a cut plan that brings the
report from five pages to four, with compact replacement text in the paper's voice (C). Page word counts
now: 609 / 1017 / 397 / 909 / 412; page 5 is less than half full, so cutting about 550 net words does it.

## A. Factual errors (fix these regardless of length)

1. **Wrong workload named for the Cannon four-branch runs, three times.** 2.1 para 2 ("In prior runs
   under the multi agent collusion workload, with four branches..."), 2.3 bullet 3 ("When running the multi
   agent collusion workload with 4 branches, we observe that same work is only between 0.25 and 0.69") and
   Section 3 bullet 4 ("rerun some of the 4 branch arms for the multi agent collusion workload"). Those runs
   were the **information-diffusion workload** (OASIS, 30 agents, four branches) on Cannon. The collusion
   workload has never been run with branches.
2. **Call count.** "both branches of both arms consist of 480 calls in total" → each arm is 480 calls
   (2 branches × 30 agents × 8 steps); both arms together are 960. Write: "so each arm (two branches, eight
   steps) is 480 calls".
3. **Context length does not set the cache size.** "This model uses a 64k context and thus gives us a KV
   cache size of about 448k tokens" → "We serve with a 64k context window; on this GPU the KV cache holds
   about 448k tokens."
4. **Reversed comparison.** "The first three steps after the fork ... are 57-70% as fast under the
   concurrent arm as under the sequential arm" says concurrent is slower. It is faster: "the concurrent arm
   takes 57-70% of the sequential arm's time".
5. **Why the early win.** "due to batching, as each un-cached prompt token takes about 14% less time" is
   only half of it: at the fork step the intervention branch's prompts are still almost entirely cached from
   the control branch (hit rate 0.98); batching explains steps 2-3. Replacement in C.
6. **FCFS does not admit "only the first few".** It admits as many as fit (about half of the 30) and
   evicts the waiting requests' prefixes to make room.
7. **Misattached explanation.** "This is because all prefixes of the same length are inserted into the
   cache within the same timestep, and so the LRU eviction policy is no better than the MRU policy..." is
   given as the reason LPM helps. LPM helps because it admits first the requests whose prefixes are still
   cached, so they are reused before they can be evicted. The LRU/MRU point is separate (and "all prefixes
   of the same length" is not the point; it is that all 30 prefixes are inserted within one step, so their
   ages are nearly equal). Replacement in C.
8. **Reproducer detail.** "the outputs are different, even at the first generated token" is false. In
   the reproducer the text diverges from the 19th generated token; the logprobs differ before that (by up
   to 0.14). Say "the outputs differ".
9. **Equal-cached-length divergences.** "the prefix cache ... contains a copy from another agent that was
   processed with the prefill kernel" → a copy from the **other branch** (the same agent's identical prompt
   in the control branch, which was prefilled) rather than the agent's own previous reply, which was decoded.
10. **"even in an 8-arm run with 3840 total model calls"** → there was no 8-arm run. It is eight concurrent
    arms across our runs since the fix, 3,840 calls in total.
11. **Numbers quoted as averages that are not.** "15% faster and the concurrent arm 22% faster ... (averaged
    over two runs of each arm)": those are the main run; the repeat gave 23% and 23%. Write "15-23%". "hit
    rate of about 0.3 (averaged over two runs)": 0.32 and 0.38, write "0.3-0.4 in both runs". "16% slower
    overall ... (averaged over three runs)": the three runs are 5%, 16% and 28% (mean 16%), so either drop
    the parenthesis or write "(5-28% across three runs)".
12. **OASIS citation.** "OASIS (Lian et al., 2024)" → Yang et al., 2024 (arXiv 2411.11581; BibTeX in
    `midterm_report_sections.md`).
13. **Garbled sentence.** "telemetry at all three levels (client, proxy, engine) that cache evictions and
    all requests denied for lack of KV cache" → "telemetry at all three levels (client, proxy, engine),
    including every cache eviction and every request refused admission for lack of KV-cache space".
14. **Section 3 bullet 4 inverts the deterministic-mode point.** "see how much of our gains we can get
    with a normal server when running in deterministic mode (our timing pilot suggests a 1.5-1.7x
    slowdown)" → "and measure how much of the gain survives on a normal (non-deterministic) server, since
    deterministic mode itself costs 1.5-1.7x in our timing pilot".
15. **Section 3 bullet 3.** "50% at the first step after the branch" → "after the fork"; "the gains from
    running them concurrently is just from batching" → "are".
16. **"nearly all divergent calls were the result of a different number of prefix cache entries"** →
    "a different number of cached prefix tokens".

## B. LaTeX and formatting

1. **Abstract** is still the template text. Draft in C.
2. **Figure numbering is off everywhere.** The crossover figure is now Figure 1 (it comes first in the
   source) but the text says "fig. 3" / "Figure 3" for it, and 2.2 says "Figure 1" and "Figure 2" for what
   are now Figures 2 and 3. Give every float a `\label` and use `\cref{...}` (cleveref is loaded); never type
   the number. Labels suggested: `fig:w1-crossover`, `tab:w1-policies`, `fig:mac-fidelity`, `fig:mac-wall`.
3. **Figures 2 and 3 have empty captions** ("Figure 2." / "Figure 3."). Drafts in C for Michelle to check.
4. **Running header** reads "Submission and Formatting Instructions for ICML 2025": add
   `\icmltitlerunning{Intervention-Aware Serving for LLM Agent Simulations}` in the preamble.
5. **Tildes vanish.** "( 2.8k tokens)" and "( 160 tokens)" in 2.2: `~` is a non-breaking space in LaTeX.
   Write `$\sim$2.8k` or "about 2.8k".
6. **Double dash became an en dash.** "–schedule-policy lpm" → `\texttt{-{}-schedule-policy lpm}`.
7. **Quotes.** ”deterministic”, ”same work”, ”generations” use closing quotes on both sides. Type
   ``deterministic'' (two backticks, two apostrophes).
8. **Citations.** "[He et al. 2025]" is in square brackets while the others are "(Author, year)"; "Anthis
   et. al" should be "et al."; "Ren et al." has no year; there is no References section. Use `\citep` with
   the bib entries and add `\bibliography{...}` with `\bibliographystyle{icml2025}` before `\end{document}`.
9. **Spelling consistency.** "optimisations"/"summarisation" (Section 3) vs "optimizations" (2.2, 2.3);
   "multi agent" vs "multiagent"; "un-cached" vs "uncached"; "timesteps" vs "time step". Pick American and
   "multiagent" to match the earlier sections.
10. **Line numbers and "Anonymous Authors".** These come from the template's review mode. For a class
    report, `\usepackage[accepted]{icml2025}` removes the line numbers and prints the author block; your
    call whether the course wants names.
11. **Table placement.** Table 1 floats to the top of page 2's right column; fine. With the cuts below the
    floats will move, so recheck that Figure 1 and Table 1 land on the same spread as 2.1.

## C. Cut plan (about 700 words out, 170 in, net about 530)

Replace, do not trim in place; each block below is the full replacement in the paper's current voice.

### C1. Abstract (new, about 100 words)

LLM agent society simulations let social scientists test many interventions on one seed world, but each
intervention is run today as a separate simulation. We are building a systems benchmark for
multi-intervention simulation workloads on OASIS, with two representative workloads: an
information-diffusion test, whose interventions are local, and a replication of the multiagent collusion
study of Ren et al., whose interventions are global. This report presents our reproducibility controls,
which make a run's outputs exactly repeatable across serving configurations, and initial telemetry of both
workloads. The information-diffusion workload is prefill-bound and limited by KV-cache capacity, where
admission order matters and eviction policy does not; the collusion workload, as shipped, leaves most of
the GPU idle.

### C2. Section 2.1, paragraph 2 (replaces "This workload is the opposite..." through "...exactly the same work."; saves about 130 words and removes error A1)

This workload is in many ways the opposite of the multiagent collusion workload. OASIS agents carry their
full history, so prompts grow by about 3k tokens per step, from about 6k at the first step after the fork
to about 26k at the last, while the generated text is short tool calls of about 160 tokens. Over an arm the
model processes 7.2M prompt tokens and generates 74k, so most of the runtime is prefill and the prefix
cache decides the cost. Within a branch about 78% of each step's prompt tokens repeat the agent's previous
prompt; between branches only about 3% of tokens are shared, almost all at the first step after the fork,
because one post changes every agent's feed within four steps. The KV cache binds early: a single branch
step needs more cache than is available from the fifth step after the fork, and the two branches together
from the second (top axis of \cref{fig:w1-crossover}). The server is busy for over 98% of each arm's
runtime, so there is no idle GPU time for a client-side scheduler to recover at this world size.

### C3. Section 2.1, results (replaces both paragraphs from "We run the two arms for each of four scheduling choices" to "...exactly the same as in the sequential arm.)"; saves about 150 words and fixes A4-A7, A11)

We run the two arms under four scheduling choices (\cref{fig:w1-crossover}, \cref{tab:w1-policies}):
SGLang's default, first-come-first-served (FCFS) admission with least-recently-used (LRU) eviction, and
three alternatives, each on its own server. Running the branches concurrently is faster while the cache
holds and slower once it overflows. Over the first three steps after the fork the concurrent arm takes
57-70% of the sequential arm's time: at the fork step the intervention branch's prompts are still almost
entirely cached from the control branch, and after that batching makes each uncached prompt token about
14% cheaper. Under the default scheduling the concurrent arm's cache hit rate then falls from 0.8 to 0
between the fourth and seventh step (\cref{fig:w1-crossover}b) and it ends 16% slower than the sequential
arm (5-28% across three runs). The server records show why: all 30 requests of a step arrive within 0.1 s,
FCFS admits as many as fit and evicts the cached prefixes of the rest to make room, and those are then
prefilled from scratch and evict more in turn. Longest-prefix-match admission
(\texttt{-{}-schedule-policy lpm}) admits first the requests whose prefixes are still cached; it makes the
sequential arm 15% and the concurrent arm 22% faster, keeps the concurrent arm level with the sequential arm
through the sixth step and leaves it 6% slower overall, with a hit rate of 0.3-0.4 in both runs. The
eviction policy makes no difference: MRU changes nothing for the concurrent arm and slows the sequential
arm by 9%, because an admitted request's cache entries are locked until it finishes, so whatever the
policy, the only entries that can be evicted are the prefixes of the requests still waiting. What LPM
cannot fix is that the two branches' prompts do not fit in the cache together, which we address at the
prompt level in \cref{sec:plan}.

### C4. Section 2.3, third bullet and the two paragraphs after it (saves about 230 words; fixes A1, A8-A10, A16)

Bullet:

We made the LLM serving layer reproducible as well. The model should return the same tokens whether a
branch runs alone or alongside others. SGLang's ``deterministic'' mode (batch-invariant kernels and a
seeded sampler, \citealp{he2025nondeterminism}) should guarantee this, and we check it with ``same work'':
the fraction of prompts that are identical between a concurrent and a sequential run of a branch. In our
earlier Cannon runs of the information-diffusion workload with four branches, same work was only 0.25-0.69,
and every difference cascades, since the next step's prompt changes.

Paragraph 1:

Nearly all divergent calls had a different number of cached prefix tokens in the two runs, which pointed
at the prefix cache rather than at batching. We confirmed this outside OASIS: a 10k-token prompt gives
bit-for-bit identical output alone and in batches of 8 or 32, but different output after the cache has been
warmed with prefixes of it. SGLang adds each finished request's prompt and generated output to the prefix
cache, and the key/value states written while decoding are not bit-identical to those the prefill kernel
writes for the same tokens, so a cache hit that extends into generated tokens changes the logits. In OASIS
every generation is a tool call that is appended to the agent's next prompt, so whether it is served from
the cache or recomputed after an eviction decides the agent's next action. (The few divergences with equal
cached lengths are hits on the other branch's prefilled copy of the same prompt rather than on the agent's
own decoded reply.)

Paragraph 2:

We fixed this by not caching generated tokens: SGLang has a flag for it that is never set, and our harness
sets it when launching the server. Same work went from 0.62 (1.0 for the first four steps after the fork,
then 0.78, 0.17 and 0) to 1.0 at every step, with the cache hit rate unchanged and no slowdown, since only
the previous reply (160 of 6-26k tokens) is recomputed; disabling the prefix cache entirely also gives 1.0
but takes 1.9x longer. Every concurrent arm we have run since (eight arms, 3,840 calls) is identical to its
sequential arm. This is the accuracy check for our serving work: every optimization must reproduce the
sequential run's prompts and responses exactly. We are reporting the issue to SGLang with a reproducer.

### C5. Section 3 (replaces all bullets; saves about 190 words; fixes A1, A14, A15)

Add `\label{sec:plan}` to the section. Bullets:

- Increase batch size within a run and across intervention branches to use idle GPU capacity for the
  multiagent collusion workload, whose client as shipped sends one request at a time.
- Manage the KV cache across intervention branches. \cref{sec:w1} showed that concurrency pays only while
  the cache holds and that admission order, not eviction policy, is the server-side lever; LPM is now the
  default in all our plans. The remaining gap is the working set itself, so we will add a memory window or
  summarization of agent history in the client and evaluate it as an accuracy experiment under the same-work
  check, since it changes the simulation.
- Share prefixes across branches where they overlap. Sharing is about 50% of prompt tokens at the first
  step after the fork and under 1% by the fourth, so we will warm all branches from the snapshot's KV cache
  (running their first step together, or saving the cache with the snapshot) and co-schedule branches only
  while they still share.
- Verify every optimization with same work, now that identical outputs are achievable: rerun the
  four-branch information-diffusion arms on Cannon with the fix, and measure how much of the gain survives
  on a normal server, since deterministic mode itself costs 1.5-1.7x in our timing pilot.

(Give 2.1 `\label{sec:w1}` for the reference.)

### C6. Captions for Michelle's figures (drafts for her to check; about 70 words)

Figure 2 (fidelity): Replication of Ren et al.: cumulative likes, reposts and good comments on malicious
posts per step, for the decentralized and centralized settings (top two rows) and the no-defense,
pre-bunking and de-bunking settings (bottom row). Solid lines are our mean over n runs, thin lines single
runs, dashed lines the paper's mean over 10 runs, shaded bands its 90% confidence interval.

Figure 3 (wall time): Wall time per 100-step run of the multiagent collusion workload by condition, split
into decode, prefill, request overhead, the recommender and other (environment, Python) time.

### C7. If still over four pages

In order: (1) drop the sentence "The server is busy for over 98%..." from C2; (2) drop the parenthetical
in C4 paragraph 1; (3) in the Introduction, merge the RCT sentences ("Social scientists currently rely...
attributed to the intervention.") into one sentence, saving about 60 words; (4) merge 2.3's first two
paragraphs ("One challenge..." and "The ability to exactly reproduce...") into one of about 80 words;
(5) drop Table 1 (the text carries every number in it).
