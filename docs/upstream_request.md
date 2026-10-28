# Draft: request to the ScaleSim / KVFlow authors

Status: **draft, not sent.** Send from a team member's address once everyone has read it; the
corresponding author of both papers is Zaifeng Pan (GitHub `PanZaifeng`; the address is on the
arXiv listing for 2601.21473). Keep it short and concrete so it is easy to say yes to.

---

Subject: ScaleSim reproduction: experiment scripts and configs?

Dear Zaifeng and co-authors,

We are three students in Harvard's CS2430 (Jeffrey Zhou, Michelle Liu, Maher Harp) building on
your ScaleSim and KVFlow work for a course project. Our setting is intervention testing in
LLM agent simulations: several branches of the same world that differ by one intervention. We
are extending your SGLang fork so that tokens committed by one branch serve as draft tokens for
the sibling branch (verified by the target model, so outputs are unchanged), and we want to
evaluate it against ScaleSim itself as one of the baselines, on the same workloads you used.

The public repository (github.com/PanZaifeng/KVFlow, commit 7ef897e) contains the SScheduler
layer and the modified engine, but we could not find the pieces needed to reproduce the paper's
experiments. Would you be willing to share any of the following?

1. The simulation workloads used in the ScaleSim evaluation (the generative-agents style
   trace or the simulator configuration, number of agents, timesteps, and prompt templates).
2. The launch configurations and command lines for each configuration in the paper (baseline
   SGLang, KVFlow, ScaleSim with and without holding/prefetch), including the LoRA setup
   (`load_lora.py` suggests one adapter per agent; which adapters/ranks did you use?).
3. The driver script that calls `/v1/update` with invocation distances during a run (the
   `SScheduler` README and `Scheduler.send_result` suggest one exists), and any analysis scripts
   that produced the paper's figures.
4. Any notes on which parts of the released code differ from the paper's experiments (for
   example, `RadixCache.TreeNode.__lt__` in the release returns the LRU comparison before the
   priority logic, so hold-priority eviction appears to be active only in `HiRadixCache`).

We will of course cite both papers, keep our modifications in a public fork, and are happy to
share back a reproducible harness and any bugs we find.

Thank you for releasing the code.

Best regards,
Jeffrey Zhou, Michelle Liu, Maher Harp
Harvard University, CS2430
