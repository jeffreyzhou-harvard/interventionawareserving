# Venue sweep: systems work on multi-intervention / forked LLM multi-agent simulations (2025 to Oct 2026)

Sweep run 2026-10-28. Access was partial (see the access log under Q3). About 20 tool calls.

## Q1. Does any 2025 to 2026 systems-venue paper benchmark or serve multiple intervention, counterfactual or forked variants of one LLM multi-agent simulation?

### Takeaway
No such paper turned up in the venue lists I could read: MLSys 2025, MLSys 2026 and SOSP 2025 were read in full; NSDI 2026 only through search. The work closest to the claim is outside systems venues. **SocioVerse2** (arXiv, Sep 2026) forks counterfactual branches by *replaying* the parent's recorded actions up to the fork step, but it reports no compute or throughput numbers. **WhatIf** (UIST, HCI) is an interface study of branching. Neither shares KV cache or serving state across branches. The claim holds for the venues checked, but the "no systems benchmark" half is not fully verified, because the USENIX, ASPLOS, EuroSys 2026, VLDB/SIGMOD and NeurIPS/ICLR lists could not be read directly.

### Cited Findings
**Systems venues, read directly**
- MLSys 2025 accepted list. Relevant titles: AI Metropolis (single timeline, already known); "FastTree: Optimizing Attention Kernel and Runtime for Tree-Structured LLM Inference" (tree-shaped prefix sharing in general, not simulation); Marconi (prefix caching for hybrid models); AIOpsLab (agent benchmark for cloud operations). None of them branches a simulation. — [MLSys 2025 accepted papers](https://mlsys.org/Conferences/2025/AcceptedPapers)
- MLSys 2026, from the full list of 308 entries in the virtual-site JSON. Agent-related titles: FlashAgents ("Accelerating Multi-Agent LLM Systems via Streaming Prefill Overlap"), ForeCache (KV-cache management for coding agents), Hippocampus (memory module for agentic AI), AgenticCache (embodied-agent planning cache), Matrix (peer-to-peer multi-agent synthetic data generation), BatchLLM (global prefix sharing, already known), HiServe, OSWorld-Human, "Impact of Scheduling for Terminal Agent Workloads on Unified-Memory Workstations", and Charon (a training/inference simulator, not an agent simulation). No title covers agent or social simulation, counterfactuals, what-if runs or forked simulation state. — [MLSys 2026 virtual data](https://mlsys.org/static/virtual/data/mlsys-2026-orals-posters.json)
- SOSP 2025 accepted list, read in full. No title on agents, multi-agent work, simulation, forking or KV sharing. LLM-adjacent titles: Jenga, DiffKV, IC-Cache, Pie (programmable serving for LLM applications), and PhoenixOS (GPU checkpoint/restore, not agent state). — [SOSP 2025 accepted](https://sigops.org/s/conferences/sosp/2025/accepted.html)

**Systems venues, seen only through search snippets**
- NSDI 2026 has two agent-serving papers. "Agentix: An Efficient Serving Engine for LLM Agents as General Programs" does program-level scheduling and reports 4 to 15x program throughput over vLLM. "JITServe" is SLO-aware serving of compound requests. Neither is about simulation or branching. — [Agentix NSDI'26](https://www.usenix.org/conference/nsdi26/presentation/luo); [JITServe NSDI'26](https://www.usenix.org/conference/nsdi26/presentation/zhang-wei)
- APSys 2026 (SIGOPS Asia-Pacific Workshop on Systems): "Congestion-Aware Serving of Agentic LLM Applications" cites TokenDance. Only its title and venue were seen; it was not read. — [Semantic Scholar citations of TokenDance](https://api.semanticscholar.org/graph/v1/paper/arXiv:2604.03143/citations?fields=title,venue,year,externalIds&limit=200)
- A 2026 GitHub tracker lists about 22 serving papers at EuroSys 2026. I could not reach the accepted list itself (2026.eurosys.org/accepted-papers.html returned 404). — [InferMatrixCopilot issue #57](https://github.com/JiusiServe/InferMatrixCopilot/issues/57)

**Non-systems or arXiv work that does fork simulations: this is the nearest prior art**
- SocioVerse2 (arXiv 2609.24911, cs.CL, 21 Sep 2026, Fudan DISC; no peer-reviewed venue). It "forks counterfactual branches via interventions." An intervention δ=(t*, op) names a fork step. The branch keeps the parent's realized behaviour for t<t* by **replay**: it reads the parent's stored actions, applies them to the environment and pushes them into the agents' memory windows, "without decision calls". It then makes fresh LLM calls only from t* on. "Two branches forked from the same parent therefore share an identical realized history." Studies form a version tree. The validation is case studies on social-science fidelity. No throughput, GPU or KV-cache numbers were found in the HTML, and there is no KV or serving-state sharing: the replay saves the pre-fork LLM calls, but each branch still re-prefills its history. Code: the paper says it is open-sourced and lists the project page socioverse.fudan-disc.com and github.com/Lishi905/SocioVerse-ABM. — [arXiv abs](https://arxiv.org/abs/2609.24911); [arXiv HTML](https://arxiv.org/html/2609.24911)
- WhatIf (arXiv 2604.17615, cs.HC, accepted to ACM UIST; v2 dated 19 Oct 2026). An interactive system for steering and comparing LLM social simulations, with an "intervene–simulate–inspect–fork" loop. It was evaluated with 5 emergency-preparedness professionals on 3 evacuation scenarios. "Real-time scale" is a design requirement, but the abstract page gives no serving mechanism or efficiency benchmark, and I found no code link. — [arXiv 2604.17615](https://arxiv.org/abs/2604.17615)
- SocioVerse2 also cites "Inject, fork, compare: Defining an interaction vocabulary for multi-agent simulation platforms." From the title it looks like HCI or platform work. I did not read or locate it. — [SocioVerse2 HTML references](https://arxiv.org/html/2609.24911)
- Other intervention-oriented simulators found by search: IntervenSim (arXiv 2604.06600), PolicySim (arXiv 2603.19649), and TopoSim (arXiv 2604.18011), which shares inference units *across agents*, not across branches. Only their search snippets were seen. — [IntervenSim](https://arxiv.org/pdf/2604.06600); [PolicySim](https://arxiv.org/pdf/2603.19649); [TopoSim](https://arxiv.org/html/2604.18011)

**Generic fork / KV-state work that might be argued to "cover" the workload**
- SPORK (arXiv 2607.03333) forks a decode from a shared KV prefix to speculate on tool calls in single-agent inference. — [SPORK](https://arxiv.org/html/2607.03333v1)
- "Aborted but Not Forgotten" (arXiv 2608.15939). Its search snippet says agent-framework checkpoint/replay/fork operates on persisted graph state with "no contract over serving-layer KV cache". This is a correctness concern for rollback and fork, which supports the gap. Only the snippet was seen. — [arXiv 2608.15939](https://arxiv.org/pdf/2608.15939)
- AgentServeSim (arXiv 2606.09613) is a hardware-aware simulator of multi-turn agent serving: KV residency during tool gaps, and policy search. It targets agent programs, not social simulations or branches. — [AgentServeSim](https://arxiv.org/abs/2606.09613)
- Other 2026 agent-KV preprints seen only as titles, none suggesting simulation branching: UNISON (2609.09643, session KV residency), SMetric (2607.08565), "Learning Agent Execution for KV-Cache Management" (2608.14624), SwiftCache (2606.16135), SpecBox (2607.23933), Chimera (2603.22206), Kairos (2508.06948), Scepsy (2604.15186). — [web search results](https://arxiv.org/pdf/2609.09643)

### Inferences
- The gap is narrower than "no one forks simulations". Social-science frameworks (SocioVerse2, WhatIf) already make forking a first-class operation, and SocioVerse2's replay already avoids the pre-fork LLM calls. The defensible claim is: *no systems benchmark or serving system measures or optimizes the cost of many intervention branches of one LLM multi-agent simulation by sharing serving state (KV / prefix) or scheduling across branches.* SocioVerse2 can serve as an example workload and a baseline (replay without KV sharing).
- Generic prefix caching, including RadixAttention, BatchLLM, FastTree and ForkKV, would partly cover replayed branches whose prompts are byte-identical up to the fork. None of these papers evaluates such a workload.

### Gaps
- The full text of SocioVerse2 was only keyword-scanned. A short efficiency appendix could have been missed.
- "Inject, fork, compare" was not located, so its venue and whether it has a systems component are unknown.
- "A Dual-Roofline Runtime Model for Capacity Planning in Shared-Backend LLM Multi-Agent Social Simulation: A Case Study of AgentSociety" (CIML 2026; cites AI Metropolis) is a capacity model for a single-timeline simulation as far as its title shows. It was not read and should be checked for scenario sweeps. — [S2 citations of AI Metropolis](https://api.semanticscholar.org/graph/v1/paper/arXiv:2411.03519/citations?fields=title,venue,year,externalIds&limit=200)

## Q2. Later versions or citers of AI Metropolis, ScaleSim and TokenDance that add branching

### Takeaway
None of the 21 citers of AI Metropolis or the 13 citers of TokenDance (Semantic Scholar, 2026-10-28) is a systems paper on branched simulations. The only branching citer is WhatIf, which is HCI. I could not retrieve the citers of ScaleSim.

### Cited Findings
- AI Metropolis has 21 citers. The simulation-related ones are WhatIf, the Dual-Roofline AgentSociety capacity-planning paper (CIML 2026), ScaleSim, and a KBS survey of social-network simulation. The rest are agent serving or caching papers (SmoothAgent 2607.00151, Agentic Plan Caching NeurIPS'25, Batch Query Processing for Agentic Workflows 2509.02121, and others). — [S2 AI Metropolis citations](https://api.semanticscholar.org/graph/v1/paper/arXiv:2411.03519/citations?fields=title,venue,year,externalIds&limit=200)
- TokenDance has 13 citers, all on KV sharing for multi-agent or RAG systems or on latent communication: ATTUNER (2609.36722), PReCache (2609.34054), KVCMAS (2609.34060), Tessera, BIO-MEMART, "Augment the Cache, Replace the Activation" (2610.22026), Tokencake (2510.18586), LCGuard, Vision Wormhole, the APSys'26 congestion-aware paper, an ICWS'26 on-device multi-agent survey, and "Architectural Implications of Agentic AI Workflows". None concerns simulation branching. — [S2 TokenDance citations](https://api.semanticscholar.org/graph/v1/paper/arXiv:2604.03143/citations?fields=title,venue,year,externalIds&limit=200)

### Inferences
- Semantic Scholar finds no citation trail from the single-timeline simulation-serving papers to a branched-simulation systems paper.

### Gaps
- The Semantic Scholar API returned HTTP 429 for the ScaleSim citations; Google Scholar "cited by" was not tried.
- Later arXiv versions of ScaleSim, TokenDance and AI Metropolis were not re-checked.

## Q3. Venue access log (what was and was not checked)

### Takeaway
Read in full: MLSys 2025, MLSys 2026 and SOSP 2025. Seen through search only: NSDI 2026. **Not checked:** OSDI 2025/26, NSDI 2025, ATC 2025/26, ASPLOS 2025/26, EuroSys 2025/26, SoCC 2025, VLDB/SIGMOD, NeurIPS/ICLR, and the workshops (HotOS, HotNets, MLforSys, EuroMLSys, MLArchSys).

### Cited Findings
- usenix.org technical-sessions pages for osdi25, osdi26, nsdi25, nsdi26, atc25 and atc26 returned a Cloudflare "Just a moment..." challenge (curl) or HTTP 403 (WebFetch). Only a site:usenix.org search was possible, and it surfaced only the NSDI'26 papers above. — [USENIX NSDI'26 Agentix page](https://www.usenix.org/conference/nsdi26/presentation/luo)
- The DBLP search API returned HTTP 429 from the first query, so the per-venue keyword sweep (agent / simulation / fork / branch / counterfactual) over OSDI, SOSP, NSDI, EuroSys, ATC, ASPLOS, MLSys, SoCC, PVLDB and PACMMOD returned nothing. — [dblp search API](https://dblp.org/search/publ/api)
- The EuroSys 2026 accepted-papers page returned 404. The proceedings exist (DOI 10.1145/3767295) but were not read. — [EuroSys'26 proceedings](https://doi.org/10.1145/3767295)
- One search for ASPLOS 2026 agent or simulation papers found no hit. — [web search, same results as TokenDance PDF](https://arxiv.org/pdf/2604.03143)

### Inferences
- A paper titled around "agent simulation" or "fork" could still be hiding in OSDI'26, ATC'26, ASPLOS'26 or EuroSys'26. Topical web searches for those terms ran several times and never surfaced one, which makes a highly visible miss less likely, but it is not ruled out.

### Gaps
- Retry DBLP after its rate limit resets, querying 1 per 3 s: `https://dblp.org/search/publ/api?q=<kw> venue:<V>: year:2026:&format=json`.
- Get the USENIX programs through a browser (the Claude in Chrome tool) or through DBLP's "conf/osdi/2026" TOC pages.
- Workshops and the NeurIPS/ICLR systems tracks were not swept.
