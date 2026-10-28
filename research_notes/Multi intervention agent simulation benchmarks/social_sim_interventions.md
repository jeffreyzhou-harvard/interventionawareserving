# LLM-agent social simulations with multiple interventions / counterfactual variants of one world (workloads for intervention-aware serving)

Scope note: researched 2026-10-28 with ~24 search/fetch calls. Items marked **[fetched]** had their primary paper page read this session. Items marked **[prior knowledge, not fetched]** come from the researcher's training knowledge and only the arXiv ID/URL is offered as a pointer; verify before quoting numbers. Nothing in the literature reports "LLM calls per run" explicitly except in rough form; this is a general gap.

## Q1. Information-diffusion LLM simulations: which vary the seed/source, message or network, and how big are they?

### Takeaway
Many diffusion simulators exist (OASIS, MOSAIC, RumorSphere, HiSim, PolicySim, MIDSim, Hu et al. rumor sim, Belief Cascades). They usually sweep a few conditions (2-8) with a handful of seeds, not hundreds of variants. Varying the seed/source agent explicitly is rare; Belief Cascades (2026) and Hu et al. (2025) come closest. OASIS's herd-effect experiment (up/down/control vote on the same post) and its RecSys/LLM ablations over the same 28 topics are the cleanest "same world, different intervention" designs in this group, and the code is open (Apache-2.0).

### Cited Findings
**OASIS (camel-ai, NeurIPS 2024 workshop / arXiv 2411.11581) [fetched]**
- Simulates X and Reddit with up to 1M users, mixing rule-based ABM and LLM agents. It replicates information spreading, group polarization and herd effects. Code is on GitHub (camel-ai/oasis, Apache-2.0) — [arXiv](https://arxiv.org/abs/2411.11581v1); [OASIS site](https://oasis.camel-ai.org)
- Information propagation: 198 real propagation instances from Twitter15/16 across 9 categories, 100-700 users each, seeded with the real source post and path. One timestep = 3 minutes. Model is Llama-3-8B-Instruct. Ablations rerun the same 28-topic subset with RecSys = none/MiniLM/BERT/TwHIN-BERT, temporal feature on/off, and LLM = Qwen1.5-7B / InternLM2-20B / Llama-3-8B. This is a "same initial world, swap one component" design — [arXiv HTML](https://arxiv.org/html/2411.11581v3)
- Group polarization: 196 real core users discuss a dilemma for 80 timesteps (judged every 10). Conditions are uncensored vs aligned Llama-3-8B, judged by GPT-4o-mini. Scaled from 196 to 100K and 1M agents; the same 196 core users are measured at every scale — [arXiv HTML](https://arxiv.org/html/2411.11581v3)
- Herd effect (Reddit): 116,932 real comments over 7 topics, with 3,600 generated users, for 40 steps. Then 21,919 counterfactual posts with 10,000 generated users for 30 steps. Three treatment arms per post: down-treated (one initial dislike), control, up-treated (one initial like) — [arXiv HTML](https://arxiv.org/html/2411.11581v3)
- Misinformation at 1M scale: celebrity accounts seed four truth/misinformation pairs (tech, health, education, entertainment). Activation probability is 0.1 for core users and 0.01 for regular users — [arXiv HTML](https://arxiv.org/html/2411.11581v3)
- Compute (vLLM): 1M agents took 27 A100s and about 18 h per timestep (about 48.5K new tweets plus 97.1K comments per step). 100K agents took 5 A100s and about 3 h per step. 10K agents took 2 A100s and about 0.2 h per step. Reddit at 10K took 4 A100s and about 15 min per step (about 1,393 comments per step). The paper states no LLM call counts and no number of random seeds or runs — [arXiv HTML](https://arxiv.org/html/2411.11581v3)

**MOSAIC (Liu et al., EMNLP 2025 main, arXiv 2504.07830) [fetched]**
- LLM-agent social network for content diffusion and misinformation. Personas come from human surveys or are synthetic. Agents have memory and reflection, and the graph is Barabási–Albert — [arXiv HTML](https://arxiv.org/html/2504.07830v3); [ACL Anthology](https://aclanthology.org/2025.emnlp-main.325.pdf)
- Interventions: 4 core arms (no fact-checking, community-based, third-party, hybrid). The GPT-4o ablation adds third-party variants (5 posts offline / 5 online / 10 online), for 6 GPT-4o configurations. Each strategy runs as a separate experiment. The paper does not state whether arms share initial personas, network and seed, and gives no run count per arm — [arXiv HTML](https://arxiv.org/html/2504.07830v3)
- Scale: 50 starting agents, with up to 2 joining per step, over 40 steps. Separate studies used 161 and 204 agents. News is injected each step from 1,353 NewsGuard false items and 2,470 NewsAPI factual items — [arXiv HTML](https://arxiv.org/html/2504.07830v3)
- Models: GPT-4o (main), DeepSeek-V3, Claude-3.7-Sonnet. Fact-checkers are GPT-4o and Perplexity sonar-pro. Open-weight models can be served via SGLang/vLLM. Reported API spend: about $600 OpenAI, $300 Anthropic, $40 DeepSeek. Code: github.com/genglinliu/MOSAIC — [arXiv HTML](https://arxiv.org/html/2504.07830v3)

**RumorSphere (arXiv 2509.02172) [fetched]**
- Million-agent rumor simulation. The LLM activates only "core agents" at conflict boundaries, which the authors say cuts tokens about 10x versus full-LLM. Scales tested: 100, 10K, 1M. Model gpt-4o-mini at temperature 1.0. Results are averaged over 10 runs — [arXiv HTML](https://arxiv.org/html/2509.02172)
- Counterfactual interventions on the Xinjiang-cotton dataset: single-round corrections at different start times (including a late intervention at T=6), reactive correction, proactive inoculation (pre-bunking), and an opinion-leader strategy. "Intervene at time t" variants of one trajectory are natural fork points. The exact variant count is in an appendix not read. Code is "after acceptance", so unreleased as of the fetched version — [arXiv HTML](https://arxiv.org/html/2509.02172)

**Hu et al., "Simulating Rumor Spreading in Social Networks using LLM Agents" (arXiv 2502.01450) [partly fetched; PDF unreadable]**
- Varies network structure, personas and spreading scheme. One configuration reached 83% of agents. Agents revised beliefs after counter-arguments — [arXiv](https://arxiv.org/pdf/2502.01450); [Lacuna summary](https://lacuna.tiptreesystems.com/work/simulating-rumor-spreading-in-social-networks-using-llm-agents/wrk_863fb5101e78cbf002783212b319a029). Agent counts, model and whether the origin agent is varied were not verified (the PDF did not extract).

**Belief Cascades Drive Persuasion in LLM Agent Networks (arXiv 2608.25152, 2026) [abstract fetched]**
- 5 graphs based on real ego-network topologies, 4 LLM backbones, 55 policy statements. Factors are topology, competing vs non-competing persuaders, topic and model prior. Initial persuaders are seeded with high-reach Kempe et al. (2003) seeding, so the seed is a design factor. Agent and run counts are not on the abstract page, and no code link was found — [arXiv](https://arxiv.org/abs/2608.25152); [search snippet](https://arxiv.org/pdf/2608.25152)

**HiSim (arXiv 2402.16333) [search snippet]**
- Hybrid design: LLM-driven core users plus deductive ABM ordinary users, in a Twitter-like environment. Replicates response dynamics after trigger events in social movements. Intervention experiments were not verified — [arXiv](https://arxiv.org/pdf/2402.16333)

**PolicySim (WWW '26, arXiv 2603.19649) [fetched via alphaXiv]**
- LLM social sandbox for evaluating platform intervention policies: recommender and exposure control, aimed at cross-view interaction and misinformation mitigation. 1,000 agents (a 924-node TwiBot-20 subgraph), with transfer to Weibo. Agents are LoRA-tuned Qwen2.5-3B, with baselines GLM4-light, Llama-3-8B and Qwen2.5-0.5B/7B — [alphaXiv](https://www.alphaxiv.org/abs/2603.19649.md)
- About 10 rounds, with trigger news injected at rounds 0, 4 and 7. Arms: Origin, ε-greedy, UCB, PolicySim. The HiSim comparison used 5 replications. A bandit-style policy search implies many policy evaluations per base world. Code: github.com/renH2/PolicySim — [alphaXiv](https://www.alphaxiv.org/abs/2603.19649.md)

**MIDSim (arXiv 2606.13140) [abstract fetched]**
- Multi-channel diffusion (social plus algorithmic exposure) with personalized LLM user agents. Three real diffusion datasets: Weibo, RedNote, Twitter. Agent counts, model and code were not on the abstract page — [arXiv](https://arxiv.org/abs/2606.13140)

**Crowd (arXiv 2412.10781) [snippet]**
- Social network simulation framework with an influence-maximization example. Seeds are chosen randomly or by centrality, with IC/LT diffusion models. Whether its agents are LLM-backed was not verified — [arXiv](https://arxiv.org/pdf/2412.10781); [docs](https://crowd.readthedocs.io/en/latest/examples_docs/influence_maximization/index.html)
- A different paper, 2501.11968, uses multimodal LLMs to *choose* influence-maximization seeds; it does not simulate agents — [arXiv](https://arxiv.org/pdf/2501.11968)

**Y Social (arXiv 2408.00818) [snippet]**
- LLM-powered social-media digital twin for what-if scenarios (content spread, network dynamics, platform policy). Moderator, bot and gatekeeper roles are listed as future work — [arXiv](https://arxiv.org/pdf/2408.00818)

**Prior knowledge, not fetched (verify):**
- S3: social-network simulation of information, emotion and attitude propagation calibrated on real events — [arXiv 2307.14984](https://arxiv.org/abs/2307.14984)
- RecAgent / user-behavior simulation with LLM agents in a recommender sandbox — [arXiv 2306.02552](https://arxiv.org/abs/2306.02552)
- Generative Agents (Smallville): 25 agents. Seeding one agent (Isabella) with the intent to host a Valentine's party, and another with a mayoral candidacy, was used to measure information diffusion. It is effectively a single-seed diffusion experiment that could be swept over seed agent and message — [arXiv 2304.03442](https://arxiv.org/abs/2304.03442)
- "Infected Smallville" compares agents given outbreak news vs no news (a two-arm intervention on a Smallville-style world) [snippet] — [arXiv](https://arxiv.org/html/2506.13783v2)

### Inferences
- For a seed-agent × message × network sweep, OASIS is the most reusable base. It is open, already parameterized by seed post and source user (Twitter15/16), and serves via vLLM. A benchmark could fork the 198 propagation instances over K alternative source users or messages. The shared prefix is all agent system prompts and profiles, plus the history before injection.
- RumorSphere's "correction starting at time t" and OASIS's up/down/control herd arms naturally share the trajectory up to the intervention step. That is exactly the prefix that intervention-aware serving could deduplicate. But neither paper states that its arms reuse an identical pre-intervention trajectory, so the published designs most likely rerun from scratch.
- Typical published sweep sizes are small: 3 arms (OASIS herd), 4-6 (MOSAIC), 4 strategies × 10 runs (RumorSphere), 4 arms × 5 reps (PolicySim). A systems benchmark would probably need to synthesize larger sweeps (for example 10-100 seeds × messages) on top of these codebases.

### Gaps
- None of the diffusion papers report total LLM calls per run. You can roughly estimate them as active agents × steps from OASIS's per-step post and comment counts.
- Whether MOSAIC, PolicySim or OASIS herd arms share identical random seeds or initial state is not stated.
- Hu et al. 2502.01450 details (agent count, model, whether the origin agent is varied) were not verified because the PDF did not extract.
- SoMoSiMu, "SimSpark", "Decoding echo chambers" and Chirper-based sims were not found or verified in this pass.

## Q2. Intervention / policy platforms (AgentSociety, Concordia, EconAgent, epidemics, elections, AgentTorch, etc.)

### Takeaway
AgentSociety runs explicit treatment/control experiments (polarization 3 arms, UBI 2 arms, hurricane phased) with Qwen-Plus at 100 agents in the replication paper (the platform supports 10K agents). Epidemic GABMs and AgentTorch (8.4M agents via "LLM archetypes") are framed around counterfactual policy analysis. The strongest example of literal branching from a shared state is COSMOS (AAAI 2026): factual and counterfactual moderation branches run in lockstep with shared LLM seeds.

### Cited Findings
**COSMOS — "Evaluating Online Moderation via LLM-Powered Counterfactual Simulations" (Fidone, Passaro, Guidotti; AAAI 2026; arXiv 2511.07204) [fetched]**
- Runs "two parallel simulations: a factual simulation and a counterfactual simulation". Both use the same agent profiles, the same shuffled action order, the same post topics, and a common LLM seed, so identical inputs give identical outputs. The branches diverge only through moderation messages in memory, through bans, or through divergent parent text. This is a true shared-prefix fork design — [arXiv HTML](https://arxiv.org/html/2511.07204v1)
- Scale: 30 agent profiles, 5 runs, 50 timesteps (one sub-population study: 6 agents for 250 steps). Each run has a counterfactual branch for each of 8 strategies (OSFA, 3 personalized-message variants, BAN with e ∈ {1,2,4,8}). Generation uses an uncensored SOLAR-10B (top-k 50, T 0.8), and toxicity is scored with the Perspective API. Code: github.com/gfidone/COSMOS — [arXiv HTML](https://arxiv.org/html/2511.07204v1); [AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/41186)

**AgentSociety (Tsinghua FIB lab, arXiv 2502.08691) [fetched abstract via search; replication paper fetched]**
- Platform for 10K+ agents with about 500 interactions per agent per day. It reproduces polarization, inflammatory-message spread, UBI effects and hurricane shocks — [arXiv](https://arxiv.org/html/2502.08691v1); [docs](https://agentsociety.readthedocs.io/en/v1.3.7/)
- In "Exploring LLM Agents for Piloting Social Experiments" (arXiv 2508.08678), every experiment simulates 100 agents with Qwen-Plus (T=1.0). Polarization has 3 arms (control, homophilic, heterogeneous interaction). UBI has 2 arms (none vs $1,000/month, about 10 simulated years). The hurricane study is one 9-day run split into phases, with the shock injected by editing global environment prompts. The paper does not say whether arms share an initial state, and reports no step counts or cost. Code: github.com/tsinghua-fib-lab/agentsociety — [arXiv HTML](https://arxiv.org/html/2508.08678v1)
- An "AgentSociety 2" human-in-the-loop paper (alphaXiv 2607.11895) was seen but not verified — [alphaXiv](https://www.alphaxiv.org/abs/2607.11895.md)

**Epidemic GABMs**
- Williams et al., "Epidemic Modeling with Generative Agents" (arXiv 2307.04986): ChatGPT-backed agents decide whether to quarantine or isolate, and they flatten the curve — [arXiv](https://arxiv.org/abs/2307.04986v1)
- A follow-up Virginia Tech dissertation (2026) runs a shared epidemic GABM with prompt-sensitivity sweeps. Synonymous rewording and persona names leave trajectories unchanged. LLMs agree on the direction of persona effects but differ several-fold in magnitude. This is a many-variant prompt sweep on one base world — [VTechWorks](https://vtechworks.lib.vt.edu/items/47c7b73f-72be-4bb8-ac3c-36d71999fd8d)
- "AI Agents as Policymakers in Simulated Epidemics" (arXiv 2601.04245): an LLM mayor sets weekly business restrictions in an SEIR world — [arXiv](https://arxiv.org/html/2601.04245v1)
- Epi-LLM framework (arXiv 2606.02867): probes LLM behavioral priors through epidemiological ABMs [snippet only] — [arXiv](https://arxiv.org/pdf/2606.02867)
- AgentTorch / "LLM archetypes" (arXiv 2409.10568): 8.4M NYC agents for COVID-19, comparing heuristic and LLM agents. LLM "archetypes" batch similar agents to make predictive and counterfactual analysis cheap. The abstract names neither the models nor the call counts — [arXiv](https://arxiv.org/abs/2409.10568)

**Concordia (DeepMind, arXiv 2312.03664) [snippet]**
- GABM library with a Game Master that grounds actions. v2.0 uses an Entity-Component architecture. Counterfactual or what-if use is not documented in the sources retrieved — [arXiv](https://arxiv.org/abs/2312.03664v1); [Cooperative AI post](https://www.cooperativeai.com/post/google-deepmind-releases-concordia-library-v2-0); [PyPI](https://pypi.org/p/gdm-concordia)

**Elections / mobilization**
- LLM-SocioPol (NeurIPS 2026): 20,000 LLM agents benchmarked against a voter-mobilization field experiment with two message arms. It gets the ranking right but overstates effect sizes — [NeurIPS 2026](https://neurips.cc/virtual/2026/171745)

**Prior knowledge, not fetched (verify):** EconAgent (macroeconomic sim, 100 agents, policy variants) [arXiv 2310.10436](https://arxiv.org/abs/2310.10436); CompeteAI (restaurant competition) [arXiv 2310.17512](https://arxiv.org/abs/2310.17512); Project Sid (Altera, 1,000 agents in Minecraft, varied "constitutions" / tax laws) [arXiv 2411.00114](https://arxiv.org/abs/2411.00114); GenSim (general social sim platform) [arXiv 2410.04360](https://arxiv.org/abs/2410.04360).

### Inferences
- COSMOS is the best published template for intervention-aware serving: N strategies × 5 runs, lockstep branches, a shared seed, and an open 10B model. Its branches share the whole system and profile prefix and all history up to the first moderation event. It is small, though (30 agents, 50 steps, 9 branches).
- AgentSociety's environment-prompt shocks (hurricane) and policy toggles (UBI) can be injected at time t into a common world. That makes it a good base for synthesizing "same world, K policies" sweeps at 100-10K agents.
- AgentTorch's archetype batching is a different, orthogonal compute-sharing idea (across similar agents rather than across variants). It is worth citing as related work.

### Gaps
- Per-run LLM calls, steps and cost are not reported for AgentSociety, the epidemic GABMs or AgentTorch.
- No source confirmed that Concordia ships counterfactual or branching utilities.
- Project Sid, EconAgent, CompeteAI and GenSim intervention counts were not verified this session.

## Q3. Benchmarks that explicitly score interventions / counterfactuals

### Takeaway
No standardized "intervention benchmark for LLM agent societies" with many-variant sweeps was found. The nearest are SocioVerse (10M-user pool, politics/news/economics), experiment-prediction archives (70 survey experiments, 276 field experiments) and single-experiment validations (LLM-SocioPol). These score treatment-effect prediction but are mostly individual-level, not multi-agent world forks.

### Cited Findings
- SocioVerse (Fudan, arXiv 2504.10157): LLM-agent world model with a pool of 10 million real users. Experiments cover politics, news and economics. Code is at FudanDISC/SocioVerse — [arXiv](https://arxiv.org/abs/2504.10157); [HF papers](https://huggingface.co/papers/2504.10157)
- Predicting survey experiments (Stanford GSB): 70 preregistered US survey experiments. GPT-4 matched pooled human forecasters and overestimated effect sizes — [Stanford GSB](https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments)
- Predicting field experiments (arXiv 2504.01167): 276 field experiments (2000-2024), about 78% accuracy — [arXiv](https://arxiv.org/pdf/2504.01167)
- LLM-SocioPol: 20K agents, two mobilization messages — [NeurIPS 2026](https://neurips.cc/virtual/2026/171745)
- Review of LLMs as synthetic social agents (arXiv 2509.26080) — [arXiv](https://arxiv.org/pdf/2509.26080)
- A 2026 challenges paper, "LLM Agents Make Collective Belief Dynamics Programmable" (arXiv 2605.19915), was seen only in its references; content not verified — [arXiv](https://arxiv.org/pdf/2605.19915)

### Inferences
- The experiment-prediction archives (70 or 276 experiments, each with 2+ arms) give many intervention arms over a shared persona population. Each arm differs only in the treatment text near the end of the prompt, so prefix sharing is very high. They are a cheap, ready-made "many variants" workload, but single-turn rather than multi-step.

### Gaps
- SimBench, SOTOPIA (arXiv 2310.11667, prior knowledge) and any "causal/intervention benchmark for agent societies" were not verified in this pass.
- SocioVerse's per-experiment variant counts and call volumes were not read.

## Q4. Which are already designed as many-variant sweeps, how big, and do variants share a prefix?

### Takeaway
Explicit lockstep sharing exists only in COSMOS (9 branches × 5 runs). Everything else reruns a few arms independently, at most about 10 runs × a few strategies. Scale is the opposite: OASIS reaches 1M agents (27 A100s, about 18 h/step) but with few variants. A realistic intervention-aware workload would combine OASIS- or AgentSociety-scale worlds with COSMOS-style forking over seed agent, message, policy or start time.

### Cited Findings
- COSMOS: 8 strategies + factual, × 5 runs, 30 agents, 50 steps, shared LLM seed, lockstep — [arXiv HTML](https://arxiv.org/html/2511.07204v1)
- OASIS: 3-arm herd study over 21,919 counterfactual posts with 10K agents. RecSys/LLM/temporal ablations over the same 28 topics. Run or seed counts are not stated — [arXiv HTML](https://arxiv.org/html/2411.11581v3)
- RumorSphere: 4 intervention strategies plus correction-start-time variants, 10-run averages, up to 1M agents, gpt-4o-mini, code unreleased — [arXiv HTML](https://arxiv.org/html/2509.02172)
- MOSAIC: 4-6 moderation arms, 50+ agents, 40 steps, about $940 total API spend — [arXiv HTML](https://arxiv.org/html/2504.07830v3)
- PolicySim: 4 policy arms, 924-1,000 agents, 10 rounds, 5 replications — [alphaXiv](https://www.alphaxiv.org/abs/2603.19649.md)
- AgentSociety pilots: 2-3 arms, 100 agents, Qwen-Plus — [arXiv HTML](https://arxiv.org/html/2508.08678v1)
- Belief Cascades: 5 graphs × 4 LLMs × 55 statements × competition on/off (a factorial sweep; per-cell runs unknown) — [arXiv](https://arxiv.org/abs/2608.25152)

### Inferences
- Reusable as a workload with open code: OASIS (Apache-2.0, vLLM-native), MOSAIC, COSMOS, PolicySim and AgentSociety. RumorSphere is not reusable yet (code unreleased). Belief Cascades and MIDSim have no code link found.
- The prefix-sharing opportunity has three levels. (1) The same agent system prompts and profiles across all variants: always true when the base world is reused. (2) The same trajectory up to the intervention step: true by construction only in COSMOS, possible in OASIS herd and RumorSphere if forked rather than rerun. (3) After divergence, most agents' feeds may still be largely identical for a while, so partial sharing continues.
- Logprobs and reasoning traces are not reported as stored in any of these papers, so any sampling-vs-intervention variance analysis would require new runs.

### Gaps
- No paper reports how much of the post-intervention computation is identical across arms (for example, the fraction of agents whose context is unchanged).
- None report wall-clock or token cost per variant except OASIS (per-step GPU-hours) and MOSAIC (total API dollars).
