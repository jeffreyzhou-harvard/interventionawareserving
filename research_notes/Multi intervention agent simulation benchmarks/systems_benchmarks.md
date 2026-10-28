# Systems-level benchmarks and workloads for LLM multi-agent simulation, and whether any run multiple interventions

Researched 2026-10-28 (about 17 tool calls). Every claim below cites a source I fetched or found in search results this session. Items I could not verify this session are listed under Gaps.

## Which systems papers target LLM multi-agent simulation serving, and what workloads do they use?

### Takeaway
Three papers are explicitly systems work on agent-simulation serving: AI Metropolis (MLSys 2025), ScaleSim (arXiv, Jan 2026) and TokenDance (arXiv, Apr 2026). A fourth, OpenCity, is a platform with efficiency claims. Each benchmarks one simulation trajectory, or a replay of collected traces, and sweeps agent count, GPUs or load. None benchmarks several intervention variants of the same simulation. Simulator papers (OASIS, AgentSociety, AgentTorch/LLM archetypes) do run interventions and counterfactuals, but they report only coarse runtime and share no state between variants.

### Cited Findings

**AI Metropolis (Xie et al., Stanford and Georgia Tech; MLSys 2025; arXiv 2411.03519)**
- Technique: out-of-order execution. Dependencies are tracked from the agents' spatio-temporal distance, which removes false dependencies created by global step-wise synchronization. Speedups are 1.3x to 4.15x over parallel simulation with global sync, and close to an order of magnitude over the original GenAgent code. — [arXiv](https://arxiv.org/pdf/2411.03519); [MLSys 2025 poster](https://mlsys.org/virtual/2025/poster/3243)
- About 95% of simulation time in Generative Agents goes to LLM inference. — [arXiv PDF](https://arxiv.org/pdf/2411.03519)
- Workload: GenAgent SmallVille (100x140 grid, 25 agents, one simulated day at 10 s per step), about 56.7k LLM calls per day. The busy hour has about 5,000 calls and the quiet hour about 800. The average call is 642.6 input tokens and 21.9 output tokens. The run scales to 1,000 agents by concatenating SmallVilles, with each segment replaying separately collected traces. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- Traces: 40 simulated days from the original GenAgent run with GPT-3.5, replayed with output lengths fixed via `ignore_eos`. The authors "plan to" release the traces and open-source the system; no URL is given in v1. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- Prefix caching: "we turned off its automatic common prefix caching feature" in SGLang v0.1.17 for stable benchmarks. Turning it on gives about 20% higher throughput. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- Models and hardware: Llama-3-8B on 1 to 8 L4s, Llama-3-70B with TP=4 on A100-80GB, and Mixtral 8x7B on 8 A100s. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- No multiple seeds or intervention variants are mentioned. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)

**ScaleSim (Pan, Shen, Hu, ..., Yufei Ding; arXiv 2601.21473, Jan 2026, cs.AI/cs.DC)**
- Problem: each agent has private GPU-resident state (LoRA adapter, prefix cache), and this state exhausts memory as the agent count grows. ScaleSim exploits sparse activation and an estimable invocation order ("invocation distance") for proactive prefetching and priority eviction. It reports up to 1.74x speedup over SGLang. — [arXiv abs](https://arxiv.org/abs/2601.21473)
- Workloads: (1) AgentSociety with 25 to 1,000 agents; (2) a modified AgentSociety with spatial, Generative-Agents-style conversations; (3) information diffusion on a social network, using hop count as the invocation distance. About 20% of agents are active at a time, and resident agents are capped at 25% of the total. Speedups over SGLang are 1.73x, 1.31x and 1.74x. TTFT is 48 to 68% lower than SGLang HiCache. Models are Qwen2.5-7B and 32B on H100s. — [arXiv HTML](https://arxiv.org/html/2601.21473)
- "we assume each agent has its own LoRA adapter and prefix cache as the agent-specific memory". In the implementation, all agents share one adapter but have distinct logical IDs. — [arXiv HTML](https://arxiv.org/html/2601.21473)
- No step or call counts, seeds, branches or code URL are reported. — [arXiv HTML](https://arxiv.org/html/2601.21473)

**TokenDance (Bian et al., PKU and SJTU; arXiv 2604.03143, Apr 2026)**
- Targets the "All-Gather" round structure of multi-agent and social simulation: each round, every agent receives the others' outputs, so KV is largely redundant across agents. Its mechanisms are collective KV reuse (a shared block is paid for once regardless of agent count, with one batched RoPE rotation), diff-aware storage (one Master cache plus block-sparse Mirror diffs at about 10 to 20% of full size) and fused restore. Built on vLLM and LMCache. — [arXiv HTML](https://arxiv.org/html/2604.03143)
- Workloads: GenerativeAgents and AgentSociety, at small scale (1 to 10 agents for capacity, up to 20 for the microbenchmark), on one A100 with Qwen2.5-7B and 14B. It supports up to 2.7x more concurrent agents than vLLM with prefix caching under an SLO, and cuts per-agent KV storage up to 17.5x. — [arXiv HTML](https://arxiv.org/html/2604.03143)
- No seeds, branches or intervention variants; the accuracy check is eight scenarios at temperature 0. No code URL. — [arXiv HTML](https://arxiv.org/html/2604.03143)

**OpenCity (arXiv 2410.21286)**
- An urban-activity simulation platform for "massive LLM agents". It states that vLLM and SGLang serve general LLM inference and ignore the specific characteristics of generative (urban) agents, and it is built to exploit those characteristics. — [arXiv PDF](https://arxiv.org/pdf/2410.21286) (found via search; full text not fetched)

**OASIS (CAMEL-AI; arXiv 2411.11581)**
- Uses vLLM for inference across multiple GPUs. The recommender system runs on one A100, and agent requests are load-balanced across GPUs. — [arXiv HTML v3](https://arxiv.org/html/2411.11581v3)
- Scale (Table 2, group polarization): 1M agents take about 18.0 h per time step on 27 A100s (48.5K tweets and 97.1K comments per step); 100K agents take 3.0 h per step on 5 A100s; 10K agents take 0.2 h per step on 2 A100s. Herd effect (Table 3): 10K agents take 15 min per step on 4 A100s. The number of LLM calls is not reported. — [arXiv HTML v3](https://arxiv.org/html/2411.11581v3)
- Code: https://github.com/camel-ai/oasis — [arXiv HTML v3](https://arxiv.org/html/2411.11581v3)
- The docs list efficient database operations, multiple LLM instances for load balancing, a cap on concurrent requests and time acceleration. — [OASIS docs](https://docs.oasis.camel-ai.org/overview)

**AgentSociety (Piao et al., Tsinghua; arXiv 2502.08691)**
- More than 10,000 agents and about 5M interactions. Five use cases: polarization, inflammatory messages, UBI policy, hurricane shock and urban sustainability. — [arXiv abs](https://arxiv.org/abs/2502.08691)
- Reported elsewhere: 30,000 agents ran faster than wall-clock on 24 A800s, and performance scaled linearly with LLM resources. — [secondary summary, learnopoly](https://learnopoly.com/agentsosociety-an-open-source-ia-framework-to-simulate-large-scale-societal-interactions-with-llm-agents/) (secondary; not verified in the primary text)
- AgentSociety2 uses Ray tasks of 256 agents each (`step_agent_batch`) and adaptive concurrency. — [AgentSociety2 docs](https://agentsociety2.readthedocs.io/en/latest/architecture.html)

**AgentTorch / LLM archetypes ("On the limits of agency in agent-based models", arXiv 2409.10568, AAMAS 2025)**
- Groups agents into archetypes and queries the LLM per archetype, not per agent. The New York City COVID case has 8.4M agents and about 400 queries per decision step. The benchmark fixes "the prompt budget to 300 LLM queries per step". Archetypes give "95% less run-time compared to LLM-as-agents". — [arXiv HTML v3](https://arxiv.org/html/2409.10568v3); [MIT Media Lab post](https://www-prod.media.mit.edu/posts/new-paper-on-limits-of-agency-at-aamas-2025/)

### Inferences
- Only AI Metropolis offers a published workload characterisation of agent simulation (calls per day, token lengths, burstiness), and its traces were promised rather than released as of v1.
- The three serving papers all optimise within one trajectory: AI Metropolis optimises parallelism, ScaleSim per-agent memory and TokenDance cross-agent KV redundancy within a round. None treats several runs of the same scenario as one workload.
- TokenDance's "shared block paid once regardless of agent count" and diff-aware Master/Mirror storage are the closest existing mechanisms to intervention-aware sharing. Variants of one simulation that differ by a small intervention should have even higher KV overlap than agents within one round.

### Gaps
- No public URLs for AI Metropolis code or traces, ScaleSim code, or TokenDance code were found. I did not check GitHub directly.
- I did not fetch OpenCity's efficiency mechanisms or numbers (I recall "group-and-distill" prompt sharing, but have not verified it).
- Not found or not checked this session: Concordia, GenSim, SOTOPIA, AgentScope's million-agent simulation, a "SimLLM", "Affordable Generative Agents", and any OSDI/SOSP/NSDI/EuroSys/ATC/ASPLOS/VLDB 2025-26 paper specifically on agent-simulation serving. Searches for "GenSim", "SimuLLM" and "Affordable Generative Agents" returned nothing relevant.
- AgentSociety's GPU and serving details were taken from a secondary summary.

## Do any of them benchmark many variants or branches of the same simulation?

### Takeaway
No systems benchmark found has a multi-intervention workload. Simulator papers do run multiple variants (OASIS: up, down and control treatments, RecSys and LLM ablations, four misinformation pairs; AgentTorch: two counterfactuals; AgentSociety: policy and shock scenarios). These runs are independent, and their compute is reported as plain per-step runtime. One HCI demo ("Inject, Fork, Compare") forks full simulation state for what-if branches, but measures no compute and reuses no KV. This combination looks like an open gap.

### Cited Findings
- AI Metropolis replays one trace set and does not mention seeds or interventions. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- ScaleSim sweeps agent count, sparsity and model/GPU configuration, with no repeated seeds or simulation branches. — [arXiv HTML](https://arxiv.org/html/2601.21473)
- TokenDance has no seeds or branching experiments; it runs eight scenarios at temperature 0 to check accuracy. — [arXiv HTML](https://arxiv.org/html/2604.03143)
- OASIS runs many variants of one simulator: herd-effect posts "up-treated (one initial like), down-treated (one initial dislike), and control"; 100 to 10,000 agents; three LLM backends; RecSys removed or with a swapped embedding model; activity-probability ablation; four truth/misinformation pairs at 1M agents. It does not describe repeated seeds, and reports 95% confidence intervals across instances. There is no shared computation across variants. — [arXiv HTML v3](https://arxiv.org/html/2411.11581v3)
- AgentTorch archetypes: "we conduct two counterfactual simulations" (Q1 delays Delta with a pandemic-fatigue offset; Q2 uses an Omicron-like transmission rate), plus three prompt variants and GPT-3.5 vs GPT-4o. There is no caching across runs, and "LLMs need to be sampled online during the simulation". — [arXiv HTML v3](https://arxiv.org/html/2409.10568v3)
- AgentSociety explores UBI policy, hurricane shocks and other interventions as separate experiments. — [arXiv abs](https://arxiv.org/abs/2502.08691)
- "Inject, Fork, Compare" (Lee et al., Northeastern and KAIST; arXiv 2509.13712, demo, Sep 2025). Fork "performs a complete state capture at that exact timestamp" and the branch "inherits the complete history up to the fork point… differences between branches stem solely from the diverging events". Inject can be retroactive; Compare runs branches side by side. The toy market has 14 GPT-4o-mini agents. Compute, KV and prefix reuse are not discussed, and there is no code URL. — [arXiv HTML](https://arxiv.org/html/2509.13712)
- In the security-attitudes simulation literature, agent simulation is valued for running counterfactual experiments that would be costly or infeasible with humans. — [arXiv 2602.18464](https://arxiv.org/pdf/2602.18464) (seen in search; motivation only)

### Inferences
- The demand side exists: social-science users routinely run treatment, control and ablation variants (OASIS, AgentSociety, AgentTorch), and HCI tooling exposes fork and what-if branching (Inject, Fork, Compare). The supply side, serving systems, benchmarks single trajectories. An "intervention-aware serving" benchmark could be built by turning the OASIS herd-effect (up, down, control) or misinformation-pair set-ups into forked runs from a shared prefix of history.
- The OASIS variants differ in the recommender system and LLM, and AgentTorch's in a calibrated parameter. These variants share the persona and system prompts, and share history up to the intervention point if they are forked rather than restarted. That is exactly the redundancy that prefix or KV sharing could exploit.

### Gaps
- I could not confirm whether any paper's text, beyond what I fetched, measures cost per variant or reuses outputs across variants. I did not read the final third of the OASIS HTML.
- I did not check the Semantic Scholar citation graphs of AI Metropolis and OASIS for other systems papers; a 2026 paper on fork-aware simulation serving could exist that these searches missed.

## What agent-workflow serving benchmarks exist, and do they include branching or forking structure?

### Takeaway
General agentic serving work (KVFlow, Continuum, Helium, FlashAgents, ForkKV, SPORK, AgentServeSim, CacheScout, Murakkab) and new agentic traces (TraceLab, MLPerf agentic) model multi-turn and multi-agent DAG workloads. Forking appears only as KV copy-on-write between agents (ForkKV), speculative forking within one generation (SPORK) or counterfactual policy sweeps in a serving simulator (AgentServeSim). None of these is a workload of variants of one simulation.

### Cited Findings
- KVFlow (arXiv 2507.07400): prefix caching for multi-agent workflows. It notes that agents in one application often share partially overlapping prefixes, and it uses the workflow step graph to drive eviction and prefetch. — [arXiv HTML](https://arxiv.org/html/2507.07400v1)
- Continuum (arXiv 2511.02230): multi-turn agent scheduling with a KV-cache time-to-live. — cited in search results ([source list](https://arxiv.org/pdf/2608.14624)); not fetched
- Helium ("Efficient LLM Serving for Agentic Workflows: A Data Systems Perspective", arXiv 2603.16104): workflow-aware serving with proactive caching and cache-aware scheduling across prompts, KV states and workflows. — [arXiv HTML](https://arxiv.org/html/2603.16104v1)
- FlashAgents (MLSys 2026): overlaps one agent's decode with the next agent's prefill (streaming prefill) and uses a radix-tree intra-turn prefix cache across concurrent requests. Reports 3.5x in controlled benchmarks. — [MLSys 2026 PDF](https://proceedings.mlsys.org/paper_files/paper/2026/file/9a6f6e0d6781d1cb8689192408946d73-Paper-Conference.pdf)
- ForkKV (arXiv 2604.06370): OS-style fork with copy-on-write of the KV cache for multi-LoRA agent workflows. The KV is split into a large shared part and light per-agent parts. — [arXiv HTML](https://arxiv.org/html/2604.06370v1)
- SPORK (arXiv 2607.03333): forks the KV after the first token to predict tool calls early. This is a latency technique, not what-if branching. — [arXiv PDF](https://arxiv.org/pdf/2607.03333)
- GraniKV (arXiv 2608.15584): asymmetric-granularity KV paging for multi-agent systems with a long shared prefix. — [arXiv PDF](https://arxiv.org/pdf/2608.15584) (title only)
- AgentServeSim (arXiv 2606.09613): a hardware-aware simulator for multi-turn agent serving. It reproduces real systems within about 6% on CPUs and supports counterfactual sweeps over serving policies (retention, routing, scheduling) and hypothetical tool durations. "Counterfactual" here refers to serving policies, not to simulation interventions. — [arXiv HTML](https://arxiv.org/html/2606.09613); [v2](https://arxiv.org/html/2606.09613v2)
- CacheScout ("Learning Agent Execution for KV-Cache Management in Agentic Serving", arXiv 2608.14624): reusable agent contexts get evicted before their next invocation in multi-agent serving. — [arXiv abs](https://arxiv.org/abs/2608.14624)
- Murakkab (Microsoft and MIT; arXiv 2508.18298): profile-guided mapping of workflow components to models and hardware under SLOs. Up to 2.8x less GPU, 3.7x less energy and 4.3x lower cost. — [MSR page](https://www.microsoft.com/en-us/research/publication/systemx-resource-efficient-agentic-workflow-orchestration-in-cloud-platforms/)
- DroidSpeak (arXiv 2411.02820): KV-cache sharing across different LLMs in multi-LLM serving. — [arXiv PDF](https://arxiv.org/pdf/2411.02820) (title only)
- "Agentic AI Workload Characterization" (arXiv 2605.26297). — [arXiv HTML](https://arxiv.org/html/2605.26297v2) (title only)
- XPerf ("Benchmarking LLM Serving Systems for Agentic AI Workloads", arXiv 2608.20370). — [arXiv PDF](https://arxiv.org/pdf/2608.20370) (contents not verified)

### Inferences
- The serving primitives intervention-aware serving needs mostly exist in pieces: copy-on-write KV fork (ForkKV), cross-agent diff storage (TokenDance) and workflow-graph-aware eviction (KVFlow, ScaleSim). The missing piece is a cross-run scheduler and cache policy that knows several runs share a history prefix and diverge at an intervention point, together with a benchmark that exercises it.

### Gaps
- Not verified this session: Parrot (OSDI 2024, semantic variables), Autellix (program-level scheduling), Ayo/Teola, Agent.xpu and Tempo. Searches for Agent.xpu and Tempo returned nothing. I did not fetch SGLang's `fork` primitive docs, which support in-program branching from a shared prefix.
- I could not check whether XPerf or the agentic characterization paper include branch or fork workloads.

## What public datasets, traces and replays are available?

### Takeaway
For agent simulation specifically, the open artefacts are simulator code (OASIS, AgentSociety) and promised but unconfirmed AI Metropolis traces. Public agentic serving traces (TraceLab, MLPerf agentic) cover coding and workflow agents, not simulations, and contain no intervention variants.

### Cited Findings
- AI Metropolis: 40-day GenAgent GPT-3.5 traces, release planned. — [arXiv HTML](https://arxiv.org/html/2411.03519v1)
- OASIS code is public at github.com/camel-ai/oasis. — [arXiv HTML v3](https://arxiv.org/html/2411.11581v3)
- TraceLab (UW SyFI, arXiv 2606.30560, June 2026): about 4,300 Claude Code and Codex sessions and about 357K LLM steps, open-sourced at uw-syfi/TraceLab. It argues that Mooncake and BurstGPT traces lack multi-step tool-calling structure. It finds high but imperfect prefix-cache hit rates. — [arXiv HTML](https://arxiv.org/html/2606.30560v1); [SyFI blog](https://syfi.cs.washington.edu/blog/2026-06-25-tracelab/)
- MLPerf Inference agentic benchmark (MLCommons, July 2026): 613 trajectories (113 agentic coding, 500 agentic workflow), multi-turn with growing context and a closed loop. Models are Kimi K2.6 and Qwen3.6-35B-A3B. — [MLCommons](https://mlcommons.org/2026/07/agentic-inference-for-mlperf-inference/)

### Inferences
- An intervention-aware serving project would probably need to make its own multi-intervention trace. One option is OASIS or AgentSociety forked at time t with K interventions, logging per-call prompts, outputs, logprobs and the fork structure. That trace would itself be a contribution, since none exists publicly.

### Gaps
- I did not check whether the AI Metropolis traces, AgentSociety logs, or ScaleSim and TokenDance code have since been posted on GitHub or Hugging Face.
