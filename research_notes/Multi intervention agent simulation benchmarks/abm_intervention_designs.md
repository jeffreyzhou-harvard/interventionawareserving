# Multi-intervention ABM and network-diffusion experiment designs (classical and LLM-powered), as candidate workloads for intervention-aware serving

Scope: experiment designs that run MANY variants of ONE simulation (seed sweeps, policy-scenario ensembles, counterfactual forks, sensitivity grids, replicate ensembles), what is public, and how the variants relate (same initial state, shared prefix up to an intervention step). Researched 2026-10-28. About 20 tool calls. Where a figure comes only from a search-engine summary and not the primary text, it is marked "(snippet only, unverified)".

Shorthand for how variants relate (used throughout):
- **SAME-INIT**: every variant starts from the same initial state (graph, population, parameters). Variants differ from step 0 (for example, a different seed set), so they share only the static prompt prefix (personas, rules), not the trajectory.
- **FORK@t\***: variants share a full trajectory prefix up to an intervention step t\*, then diverge. This is the best case for sharing compute (KV cache and simulation state up to t\*).
- **REPLICATE**: same configuration, different RNG or sampling seed. Identical prompts at step 0, diverging stochastically afterwards.
- **GRID**: full-factorial sweep of parameters × replicates (NetLogo BehaviorSpace, Mesa batch_run style).

---

## Q1. Influence-maximization / seed-selection benchmarks (IC/LT, SNAP) and LLM-agent versions

### Takeaway
Classical IM benchmarking is the textbook multi-intervention workload: each candidate seed set is scored by about 10,000 Monte Carlo cascade simulations on the same graph (SAME-INIT, REPLICATE), and greedy algorithms evaluate this for every candidate node, for each of k = 1 to 200 seeds. I found no 2023-2026 paper that ports a full IM seed sweep to LLM agents. The LLM-agent diffusion papers instead fix one seed (the most-followed node, or random seeds) and sweep statements, graphs, models and seeds. An LLM-agent IM benchmark therefore looks like an open gap and a natural workload to build: one graph and persona set, N candidate seed nodes, R replicates each, all sharing the persona/system-prompt prefix.

### Cited Findings
**Classical IM benchmark (Arora, Galhotra, Ranu, SIGMOD 2017, "Debunking the Myths of Influence Maximization: An In-Depth Benchmarking Study")**
- It benchmarks IM algorithms on a common platform and finds that efficiency depends on the problem instance, with no single algorithm best on time, memory and quality together. — [aminer PDF](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- Diffusion models: IC, WC (weighted cascade) and LT. Datasets (nodes/edges): NetHEPT 15K/31K, HepPh, DBLP 317K/1.05M, YouTube, LiveJournal 4.85M/69M, Orkut 3.07M/117.1M, Friendster 65.6M/1.8B. — [aminer PDF](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- Expected spread is computed with "a high number (typically 10,000) of MC simulations". Once seeds are found, the authors run 10K MC simulations to score them. Seed budgets are k = 1, 50, 100, 150, 200. CELF uses 10,000 MC simulations per spread estimate, CELF++ 7,500 to 10,000, and EaSyIM 25 to 50. — [aminer PDF](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- Cost: "CELF consumes 80 hours to finish at 20,000 simulations" on NetHEPT, the smallest dataset. Some algorithms ran out of memory, exceeded 256 GB of RAM on Orkut, or did not finish after 2,400 hours. — [aminer PDF](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- The code is public at https://sigdata.github.io/infmax-benchmark. — [aminer PDF](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- A rebuttal by Lu, Xiao, Goyal, Huang and Lakshmanan says the study had buggy experiments and "refute[s] 11 of their misclaims". This is relevant if the benchmark's conclusions are cited, but not its design. — [arXiv 1705.05144](https://arxiv.org/abs/1705.05144v3)
- A later study looks at the distribution of IM solutions across three algorithmic approaches. — [arXiv 2003.09816](https://arxiv.org/pdf/2003.09816)

**Social-network simulation frameworks with seed selection**
- Crowd (arXiv 2412.10781) is a social-network simulation framework with an influence-maximization example. It chooses seeds (random, or PageRank, degree, betweenness and other centralities, or seeds loaded from an external method) and then simulates IC/LT spread. It also ships a "generative epidemic agents" example. — [Crowd docs IM example](https://crowd.readthedocs.io/en/latest/examples_docs/influence_maximization/index.html); [arXiv 2412.10781](https://arxiv.org/pdf/2412.10781); [Crowd generative epidemic example](https://crowd.readthedocs.io/en/latest/examples_docs/generative_epidemic_agents/index.html)

**LLM-agent diffusion and persuasion on networks (closest existing ports)**
- "Belief Cascades Drive Persuasion in LLM Agent Networks" (arXiv 2608.25152, 25 Aug 2026):
  - Uses 5 directed SNAP Twitter ego-network graphs with 18 to 42 nodes (topology only).
  - The persuader is the most-followed node, justified as "standard high-reach seeding" (Kempe et al. 2003). A dual-persuader setting adds a distant second persuader.
  - Persuader placement is deterministic and not swept.
  - Design: 2 settings × 5 graphs × 4 models (GPT-4o, GPT-4.1, Gemini-2.5-Flash/Pro) × 55 statements × 2 seeds = 4,400 runs of T = 10 rounds.
  - Each agent decision is 2 LLM calls plus a belief-probe call per persuadee per round. No total cost is reported.
  - [arXiv 2608.25152](https://arxiv.org/html/2608.25152v1)
- LLM-AIDSim (Systems 13(1):29, Jan 2025) extends Independent Cascade with LLM agents. Seed users are chosen at random with equal probability rather than optimised, "unlike traditional influence diffusion models, which focus on selecting a specific set of initial active users as seeds". — [MDPI](https://www.mdpi.com/2079-8954/13/1/29)
- "Integrating LLM and Diffusion-Based Agents for Social Simulation" (arXiv 2510.16366) has a subset of core users played by LLM agents. Their engagements form the seed cascade for a cheaper diffusion-model agent, a hybrid that cuts LLM calls. — [arXiv 2510.16366](https://arxiv.org/html/2510.16366v1)
- MIDSim (arXiv 2606.13140) simulates multi-channel diffusion (social plus algorithmic/recommender channels) with LLM agents, as an alternative to IC/LT. — [arXiv 2606.13140](https://arxiv.org/pdf/2606.13140)
- Multimodal LLMs on graph combinatorial optimisation (arXiv 2501.11968): LLM agents pick IM seed sets with different heuristics (community coverage, centrality), with and without local search, scored under IC and LT. Here the LLM is the optimiser, not the simulated population. — [arXiv 2501.11968](https://arxiv.org/pdf/2501.11968)
- Other LLM-network cascade work:
  - "LLM Multi-Agent Systems Are Vulnerable to Herding and Runaway Cascades" (arXiv 2610.30769) — [arXiv](https://arxiv.org/html/2610.30769)
  - "Emergence of polarization in networks of LLM agents" — [arXiv 2501.05171](https://arxiv.org/html/2501.05171v3)
  - "Simulating Influence Dynamics with LLM Agents" (misinformation vs counter-misinformation) — [arXiv 2503.08709](https://arxiv.org/pdf/2503.08709)

### Inferences
- A ported LLM IM workload would have this shape: one graph (for example, a SNAP ego-net or a NetHEPT subgraph) and one persona set; candidate seeds = all nodes, or the top-c by centrality; R replicates per seed set; T rounds.
  - Even c = 50 candidates × R = 10 × T = 10 × N = 40 agents is about 200K agent decisions. Classical MC counts (10K replicates) are infeasible with LLMs, which is a direct motivation for sharing compute.
  - Variants are SAME-INIT (identical personas and graph) but diverge from step 1, because the seed differs. The shareable part is the per-agent static prefix (persona plus rules), and in round 1 the agents far from the seed see identical inputs across seed variants.
  - Under IC-like dynamics, most of the graph stays inactive for several rounds in every variant. Agents whose observation is unchanged across variants issue byte-identical prompts, so there is cross-variant deduplication beyond prefix sharing. This is an inference to measure, not a cited result.
- The 4,400-run Belief Cascades design is itself a multi-intervention workload: 55 statements are interventions on the same graph and personas, sharing the persona prefix.

### Gaps
- I found no source using the name "IMBench". The Arora et al. platform (sigdata.github.io/infmax-benchmark) is the benchmarking suite. Other suites are unverified here: IMM/TIM+ codebases, the "IM evaluation" papers of 2020-2024, and NDlib/cdlib.
- I found no paper (2023 to Oct 2026) that runs a full seed-selection sweep (greedy or CELF over candidate seeds) with LLM-agent populations. Searches returned only fixed-seed or random-seed LLM diffusion work. Treat this as "not found", not "does not exist".
- I could not retrieve the Belief Cascades code URL or total call counts.

---

## Q2. Epidemic and policy ABM intervention ensembles, and their LLM-ABM equivalents

### Takeaway
Epidemic ABMs are built around scenario ensembles. The US COVID-19 Scenario Modeling Hub ran 16 rounds × 4 scenarios across many teams, and OpenABM-Covid19 and Covasim are designed for NPI sweeps. These scenarios usually share an initial state and often a calibrated history up to the intervention date (FORK@t\*). LLM-ABM equivalents exist, chiefly AgentTorch "LLM archetypes" (8.4M NYC agents) and the Williams et al. generative-agent epidemic. They mostly run few counterfactuals, because per-agent LLM calls are too expensive. They cut cost by querying archetypes rather than individuals, not by sharing across variants.

### Cited Findings
**Classical ensembles**
- US COVID-19 Scenario Modeling Hub (SMH):
  - Formed Dec 2020. From Feb 2021 to Nov 2022 it produced 16 rounds (14 public), each with 4 scenarios. Early rounds varied vaccine availability and NPIs, later rounds vaccine uptake and new variants.
  - Projections come from multiple independent teams and are combined into an ensemble. Scenarios stayed close to reality for 22 weeks on average, and the ensemble was more reliable than any single model.
  - Published in Nature Communications 14:7260 (Nov 2023). A later paper counts 17 rounds through April 2023.
  - [PMC10661184](https://pmc.ncbi.nlm.nih.gov/articles/PMC10661184); [USGS record](https://pubs.usgs.gov/publication/70250205); [PSU news](https://science.psu.edu/news/Howerton12-2023); [PMC10350156](https://pmc.ncbi.nlm.nih.gov/articles/PMC10350156)
- OpenABM-Covid19 (Hinch et al., PLOS Comput Biol 17:e1009146, July 2021):
  - Age-structured ABM with realistic networks, calibrated to the UK.
  - Interventions: manual and digital contact tracing (triggered by symptoms or tests, first- or second-degree contacts, delays, missed contacts), testing, vaccination.
  - It simulates 1M people "in seconds per day", which allows "parameter sweeps and formal statistical model-based inference". Open source with Python and R interfaces.
  - [PMC8328312](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8328312/); [medRxiv](https://www.medrxiv.org/content/10.1101/2020.09.16.20195925.full.pdf)
- Covasim (Kerr et al., PLOS Comput Biol 17(7):e1009149, July 2021): multi-layer transmission networks with country demographics, and NPI, testing and vaccination interventions. Open source at github.com/institutefordiseasemodeling/covasim. — [DOI](https://www.doi.org/10.1371/JOURNAL.PCBI.1009149); [Burnet](https://burnet.edu.au/knowledge-and-media/research-articles/covasim-an-agent-based-model-of-covid-19-dynamics-and-interventions)
- An England application of Covasim compared "delaying the relaxation of restrictions by one month" and continued vaccination against baseline under Delta, a typical what-if from a shared calibrated history. — [PMC9376711](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9376711/)

**LLM-ABM equivalents**
- AgentTorch "LLM archetypes" (Chopra et al., arXiv 2409.10568; AAMAS 2025 "On the Limits of Agency in Agent-based Models"):
  - Population and period: 8.4M NYC agents, isolation and employment behaviour, Aug 2020 to Jul 2022.
  - Archetypes are groups with identical attributes (age, sex, binned income). Each gets M Monte Carlo LLM queries per action, and individual agents sample from the resulting Bernoulli distribution.
  - Query budget: about 400 queries per weekly decision for the full population, and a fixed 300 queries per step in the benchmark, instead of millions.
  - Interventions and counterfactuals:
    - stimulus payments ($600 per adult plus $600 per child)
    - pandemic fatigue (a 30-week offset in the prompt)
    - variant transmissibility (Delta β 2.5 to 4.0 vs Omicron-like β 5.5 to 8.0)
    - 2 counterfactual simulations
    - 3 prompt-context scenarios × 5 runs
    - a sensitivity grid of 2 models × M ∈ {1, 3, 6}
  - Archetypes "consum[e] 95% less run-time compared to LLM-as-agents". Models: GPT-3.5, plus GPT-4o in the sensitivity analysis.
  - [arXiv HTML v3](https://arxiv.org/html/2409.10568v3); [AAMAS 2025 PDF](https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p500.pdf)
- AgentTorch code: github.com/AgentTorch/AgentTorch (a differentiable, GPU-accelerated ABM framework with LLM integration). The broader "Large Population Models" agenda is in arXiv 2507.09901. — [LPM arXiv 2507.09901](https://arxiv.org/pdf/2507.09901); [BDTechTalks](https://bdtechtalks.com/2024/10/02/agenttorch-llm-agents/)
- Williams et al., "Epidemic Modeling with Generative Agents" (arXiv 2307.04986): each day, every ChatGPT agent decides whether to stay home, given its traits, its health, and the share of new cases. The agents "flatten the curve". — [arXiv 2307.04986](https://arxiv.org/abs/2307.04986v1); [VT dissertation](https://vtechworks.lib.vt.edu/items/47c7b73f-72be-4bb8-ac3c-36d71999fd8d)
- Follow-ups: a 2026 prompt-sensitivity study (arXiv 2608.26221) reproduces the findings from 462 DeepSeek decisions. A VT dissertation finds that across 21 LLM configurations, models agree on the direction of persona effects but "disagree several-fold on magnitude". Prompt and model variants are therefore themselves a sensitivity sweep. — [arXiv 2608.26221](https://arxiv.org/pdf/2608.26221); [VT](https://vtechworks.lib.vt.edu/items/47c7b73f-72be-4bb8-ac3c-36d71999fd8d)
- Review of generative ABMs for complex systems: [arXiv 2408.09175](https://arxiv.org/pdf/2408.09175)
- SocioVerse2 residential case (arXiv 2609.24911):
  - 19,235 weighted agents over 781 tracts, 15 steps, 5 perturbation seeds.
  - Archetype-level batching (one DeepSeek-V3 call per archetype × tract group) makes a full-city run about 275,000 calls, roughly 350M input and 20M output tokens.
  - This is a concrete per-variant cost figure. Each extra seed or intervention multiplies it.
  - [arXiv 2609.24911](https://arxiv.org/pdf/2609.24911)

### Inferences
- SMH-style designs (4 scenarios × multiple teams × months-long projections from a shared calibration window) are the canonical FORK@t\* epidemic workload. In an LLM-ABM port, all scenarios share every agent's history up to the projection start, so prefix and KV sharing up to t\* is directly exploitable.
- AgentTorch's stimulus, fatigue and variant counterfactuals are prompt-level interventions: they change one clause in the archetype prompt. Variants share most of each prompt and differ in a small span, which suits prefix caching if the intervention text is placed late in the prompt.
- The 275K-call, 370M-token SocioVerse2 run shows that a 5-seed × k-intervention study runs to billions of tokens.

### Gaps
- I did not verify JUNE (Aylett-Bullock et al.), FRED or EpiModel scenario counts or scales: the searches returned nothing usable.
- I did not find the AgentTorch paper's code URL for the archetype experiment itself; only the framework repository is confirmed.
- No LLM-ABM epidemic paper I found ran an SMH-scale (16 × 4) scenario ensemble.

---

## Q3. ABM benchmark suites and model libraries with many replicates or scenarios, and LLM-agent ports

### Takeaway
The standard multi-run tooling is NetLogo BehaviorSpace and Mesa `batch_run` (full-factorial grid × repetitions). The clearest LLM port of a classical ABM suite is SocioVerse2's 10-model canonical ABM benchmark (Schelling, Sugarscape, opinion dynamics, minority game, flocking, evacuation and others; 40 to 810 agents; 30 to 200 steps; 10 rule seeds vs 3 LLM seeds). Mesa-LLM and Shachi are frameworks for writing such ports.

### Cited Findings
- NetLogo BehaviorSpace "runs a model many times, systematically varying the model's settings" (parameter sweeping), using value lists or ranges, with repetitions because runs differ under the same settings. The bspace extension was added in NetLogo 7.0.0. — [BehaviorSpace guide 7.0.0](https://ccl.northwestern.edu/netlogo/7.0.0/docs/behaviorspace.html); [docs.netlogo.org](https://docs.netlogo.org/behaviorspace.html)
- Mesa `batch_run` generates every combination in a parameter dictionary and runs each `iterations` times, parallelised with `number_processes`. — [Mesa batch run tutorial](https://mesa.readthedocs.io/stable/_sources/tutorials/11_batch_run.ipynb.txt); [Mesa batchrunner API](https://mesa.readthedocs.io/stable/apis/batchrunner.html)
- Mesa-LLM: `LLMAgent` is a drop-in Mesa agent whose decision logic is delegated to an LLM through LiteLLM (OpenAI, Anthropic, Ollama, Hugging Face and others), with ReAct reasoning and memory modules. It ships examples including Epstein civil violence and buyer/seller negotiation. Its API is "under active development". — [Mesa-LLM docs](https://mesa-llm.readthedocs.io/); [PyPI](https://pypi.org/project/mesa-llm/); [examples](https://mesa-llm.readthedocs.io/en/stable/_sources/examples.md.txt)
- SocioVerse2 canonical-ABM benchmark (arXiv 2609.24911, Sept 2026):
  - "Organizes 10 canonical ABMs into four families, flow, market, organization, and diffusion". The roster is in its Table 12. Named tasks include Schelling, Sugarscape, Opinion Dynamics, Minority Games, Collective Motion (flocking) and Crowd Evacuation.
  - "Ten tasks with 40 to 810 agents and 30 to 200 abstract steps each. The control group runs 10 independent seeds per task and each LLM condition 3 seeds per task."
  - LLMs: GPT-4o, DeepSeek-V3 and Qwen3-235B at temperature 0.7, with at most 256 output tokens.
  - Consistency vs the rule-based run-to-run ceiling of 0.911: GPT-4o 0.898, DeepSeek-V3 0.900, Qwen3-235B 0.885.
  - Plus a Schelling probe (20×20 grid, 400 agents, 50 steps, 3 configurations).
  - [arXiv 2609.24911](https://arxiv.org/pdf/2609.24911)
- Shachi (arXiv 2509.21862) is "a modular, controllable framework for LLM-based ABM of emergent collective behavior". — [arXiv 2509.21862](https://arxiv.org/pdf/2509.21862)
- "Towards Agentic Agent-based Models: Feasibility…" (arXiv 2607.17948) and "LLM-powered reasoning in agent-based modeling" (arXiv 2607.06757) are 2026 LLM-ABM feasibility papers. I saw only their titles; contents unverified. — [alphaxiv 2607.17948](https://www.alphaxiv.org/abs/2607.17948.md); [alphaxiv 2607.06757](https://www.alphaxiv.org/abs/2607.06757.md)
- Cost workaround without systems support: "Poor Man's Agentic Modeling" (Itkin, arXiv 2608.11215, Jul 2026) replaces each LLM agent with a low-parameter surrogate fitted to a few hundred to a few thousand LLM queries ("a few dollars"). Simulations then run "at any N" on a laptop. Validated on EconAgent and seven other LLM simulations. Code: github.com/YehudaItkin/poor-mans-agentic-modeling. — [arXiv 2608.11215](https://arxiv.org/abs/2608.11215)
- OASIS (arXiv 2411.11581): X- and Reddit-like simulator with up to 1M LLM agents. Components: Environment Server, RecSys, Agent Module, Time Engine, Scalable Inferencer. Replicates information propagation, group polarization and the herd effect. — [arXiv 2411.11581](https://arxiv.org/pdf/2411.11581)

### Inferences
- Porting BehaviorSpace-style GRID designs to LLM agents multiplies cost by |grid| × repetitions. SocioVerse2 already cut LLM replicates from 10 to 3 per task, an implicit cost concession.
- In GRID or REPLICATE designs over the same model, all runs share every agent's static prompt at step 0. REPLICATE runs at temperature > 0 share exact step-0 prompts, which is the "K identical requests" case. There, `n=K` sampling or cache warming captures the sharing.

### Gaps
- I found no LLM-agent port of the full NetLogo Models Library, and no named "LLM-ABM benchmark" separate from SocioVerse2's suite.
- I did not check classical ABM performance-benchmark suites (for example, the Rousset et al. ABM platform benchmarks, or FLAME GPU benchmarks).

---

## Q4. Counterfactual and causal designs with LLM agents (forks, digital twins, treatment arms)

### Takeaway
Several 2025-2026 LLM-simulation platforms now expose explicit fork/branch operations that create FORK@t\* variants:
- SocioVerse2: replay-based branching. Inherited steps make no decision calls.
- POSIM: checkpoint callbacks.
- "Inject, Fork, Compare": a fork primitive in an interaction vocabulary.

On the survey and persona side, multi-arm treatment simulation is established (Hewitt et al.: 70 experiments, 476 effects). These designs are SAME-INIT with arms differing only in the stimulus text.

### Cited Findings
- SocioVerse2:
  - An intervention δ = (t\*, op) names a fork step and an operation. "The branch shares its parent's history through step t\*−1", and op is applied to the environment at t\*.
  - Worked example: a branch forked at step 4 into control and treatment arms (a media campaign at step 5) "reproduce the parent's rows for steps 0 to 4 exactly, invoke the decision model only for steps 5 to 8".
  - The same mechanism "extends a finished run to a longer horizon at no cost for the inherited steps".
  - Agents keep an 8-step action memory window by default. It provides a population service over 5 persona pools and an environment service over 21 sources (the exact noun was truncated in the text I read).
  - [arXiv 2609.24911](https://arxiv.org/pdf/2609.24911)
- POSIM (arXiv 2603.23884, Mar 2026):
  - LLM agents with a social BDI architecture on a Weibo-like platform, driven by a Hawkes-process time engine.
  - "Checkpoint callback enables counterfactual comparison by branching from identical states under different interventions."
  - Interventions include event queue, platform policy and node control. Its guidance experiments found an "empathy paradox".
  - It states that "large-scale simulation requires massive LLM calls", managed through an API pool with per-usage-type counters to "balance reasoning quality and cost".
  - Code: github.com/DeepCogLab/posim. Linked models include Qwen2.5-7B-Instruct and Qwen3-8B (their roles were not confirmed).
  - [arXiv 2603.23884](https://arxiv.org/pdf/2603.23884)
- "Inject, Fork, Compare" (arXiv 2509.13712) defines three primitives. Fork "creates independent timeline branches from any timestamp, preserving complete state while allowing divergent exploration". Demonstrated on a 14-agent commodity market. — [arXiv 2509.13712](https://arxiv.org/html/2509.13712v1)
- LALS counterfactual life trajectories: 2,500 LLM personas in a 2×2 factorial design, each persona cloned across conditions against an untreated counterpart. (Snippet only, unverified; probably arXiv 2512.18803.) — [arXiv 2512.18803](https://arxiv.org/pdf/2512.18803v1)
- Automated experimental design for social simulations (arXiv 2512.08935) perturbs key events or agent personalities to push a simulation off its historical path. A forced hardline stance caused a significant trajectory deviation. — [arXiv 2512.08935](https://arxiv.org/pdf/2512.08935)
- Hewitt, Ashokkumar, Ghezae and Willer, "Predicting results of social science experiments using LLMs":
  - 70 pre-registered, nationally representative US survey experiments. GPT-4 simulated samples respond to each arm's stimulus.
  - Predicted treatment effects correlate with actual effects at r = 0.85, and r = 0.90 on unpublished studies. Effect sizes are overestimated.
  - Counts conflict across sources: 476 effects / 105,165 participants (Stanford AI4PB) vs 469 effects / 119,330 participants (GSB abstract).
  - [Stanford AI4PB](https://ai4pb.stanford.edu/projects/predicting-results-of-social-science-experiments-using-large-language-models); [Stanford GSB](https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments)
- Silicon sampling: Argyle et al. reproduced ANES opinion distributions with persona-prompted GPT-3, measuring distributional correspondence. Divergence grows on sensitive topics, attributed to social desirability bias. — [arXiv 2512.22725](https://arxiv.org/html/2512.22725v1); [arXiv 2409.02601](https://arxiv.org/html/2409.02601v2); [arXiv 2607.03091](https://arxiv.org/pdf/2607.03091)

### Inferences
- SocioVerse2's replay branching is a simulation-level form of what intervention-aware serving would do at the serving layer: it skips decision calls for the shared prefix. It does not share KV cache after t\*, where each branch's agent prompts still share the long history (memory window, personas). The post-fork steps are where serving-level sharing would add value beyond replay.
- Survey multi-arm designs (Hewitt-style) are the simplest workload: P personas × A arms × R samples, sharing the persona prefix, with the arm stimulus as a suffix. That is near-ideal for prefix caching and `n>1` sampling.

### Gaps
- I did not find a synthetic-control-with-LLM-populations paper. No search was dedicated to it; that is a remaining gap.
- No branching platform reports measured savings (tokens or GPU-hours) from forking vs re-running from scratch.

---

## Q5. Statements that running many LLM-agent intervention variants is expensive and needs systems support

### Takeaway
Many papers state that cost is the bottleneck. AgentTorch calls per-agent querying "computationally infeasible", POSIM notes "massive LLM calls", and SocioVerse2 reports 275K calls and 370M tokens per run. The systems work (AI Metropolis, MLSys 2025) speeds up a single simulation by out-of-order scheduling. I found no paper that targets sharing across intervention variants, which leaves that niche open as far as these searches show.

### Cited Findings
- AgentTorch: "Querying an LLM for each individual agent's decision at every time step quickly becomes computationally infeasible" at million-agent scale. Archetypes save 95% of run time. — [arXiv 2409.10568](https://arxiv.org/html/2409.10568v3)
- POSIM: "Large-scale simulation requires massive LLM calls." — [arXiv 2603.23884](https://arxiv.org/pdf/2603.23884)
- SocioVerse2: a full-city run is about 275,000 calls (about 350M input and 20M output tokens), even with archetype batching. — [arXiv 2609.24911](https://arxiv.org/pdf/2609.24911)
- Poor Man's Agentic Modeling frames LLM societies as expensive and replaces agents with fitted surrogates. — [arXiv 2608.11215](https://arxiv.org/abs/2608.11215)
- Classical IM: CELF takes 80 h at 20K MC simulations on a 15K-node graph. Replacing cascade steps with LLM calls is infeasible without sharing. — [Arora et al.](https://static.aminer.org/pdf/20170130/pdfs/sigmod/pyxcahm7zkwqyefuhn0o5luit9ms3jvn.pdf)
- AI Metropolis (MLSys 2025, arXiv 2411.03519):
  - Out-of-order execution tracks real dependencies between agents, so distant agents run ahead.
  - 1.3× to 4.15× speedup over parallel simulation with global step sync, and close to an order of magnitude over the original Generative Agents code.
  - It evaluates on replayed Generative Agents traces and plans to release them "as an LLM serving benchmark". I found no release link.
  - It targets ONE simulation, not cross-variant sharing.
  - [arXiv 2411.03519](https://arxiv.org/abs/2411.03519v1); [MLSys poster](https://mlsys.org/virtual/2025/poster/3243)
- OASIS includes a "Scalable Inferencer" component for running up to 1M agents. — [arXiv 2411.11581](https://arxiv.org/pdf/2411.11581)

### Inferences
- The literature cuts cost in four ways:
  - fewer calls: archetypes, hybrid LLM plus diffusion agents, surrogates
  - fewer replicates: SocioVerse2 uses 3 LLM seeds vs 10 rule seeds
  - replay of shared prefixes: SocioVerse2 branching
  - better single-simulation scheduling: AI Metropolis

  None shares serving-level compute (KV cache, batched decoding of near-identical prompts) across intervention variants. That supports the novelty claim for intervention-aware serving, subject to a dedicated systems-literature search.
- Candidate workload suite, ranked by how much the variants share:
  1. FORK@t\*: SocioVerse2 branches, POSIM checkpoints, SMH-style scenarios from a calibrated history.
  2. Prompt-span interventions on SAME-INIT: AgentTorch stimulus or variant prompts, Hewitt-style survey arms, Belief Cascades statements.
  3. SAME-INIT with a different initial perturbation: IM seed sweeps.
  4. REPLICATE and GRID: BehaviorSpace or batch_run ports, the SocioVerse2 10-task suite.

### Gaps
- I did not search systems venues (OSDI, SOSP, EuroSys, MLSys 2026) specifically for "fork-aware" or "branch-aware" LLM serving for simulations. A parallel researcher may cover this. Tree-of-thought and parallel-sampling serving work (SGLang RadixAttention, Parrot, Hydragen) is relevant prior art and was not checked here.
- AI Metropolis trace release: not confirmed.
