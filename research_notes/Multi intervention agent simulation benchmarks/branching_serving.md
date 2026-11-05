# Branching / forking / shared-prefix LLM serving and their benchmarks (for intervention-aware serving)

Scope note: about 18 tool calls (searches plus primary-page fetches), 2026-10-28. Items marked **[unverified this session]** come from prior knowledge and were not re-fetched; check them before citing. Abstract-only items are marked [abstract only].

## (a) Serving techniques that exploit shared prefixes / forkable state

### Takeaway
The shared-prefix toolbox is mature at three layers:
- **Attention kernels:** Hydragen, DeFT, ChunkAttention, RelayAttention, FlashInfer cascade.
- **Cache management:** RadixAttention/SGLang, vLLM APC and copy-on-write, BatchLLM, KVFlow, Continuum, TokenDance, ForkKV.
- **Distributed scheduling:** Preble, Autellix, Parrot.

An explicit "fork" primitive exists in SGLang (`fork`/`join`). Copy-on-write fork semantics now appear in ForkKV (2026) and in RL rollout-tree systems.

None of these treats "one simulation history, then K intervention branches that each run for many further steps" as the first-class unit.

### Cited Findings
**Kernels (exact attention over a shared prefix):**
- **Hydragen** (ICML 2024, Juravsky et al.):
  - It splits attention into a shared-prefix part and per-sequence suffix parts, and batches prefix queries across sequences so they use matrix-matrix ops (tensor cores).
  - It reports up to 32x throughput on CodeLlama-13b and over 16x attention speedup vs FlashAttention.
  - Going from a 1K to a 16K prefix costs Hydragen less than 15% throughput, while baselines drop more than 90%.
  - It supports tree-shaped sharing and cut inference time 55% on competitive-programming problems.
  - Code: github.com/jordan-benjamin/hydragen.
  - Sources: [Hydragen arXiv](https://arxiv.org/abs/2402.05099), [ICML page](https://icml.cc/virtual/2024/39631).
- **DeFT** (ICLR 2025):
  - Tree attention with KV-Guided Grouping (no reload of shared-prefix KV) and Flattened Tree KV Splitting.
  - It reports 73–99% less KV IO and up to 2.23x end-to-end and 3.59x attention speedup on Llama3-8B on an A100.
  - Its three workloads are few-shot prompting (a two-level prefix tree), multi-step reasoning (Graph-of-Thoughts tasks from Besta et al. 2023: sorting, document merging, keyword counting, set intersection) and speculative decoding.
  - SpecInfer's kernel was excluded as a baseline because it caps the token tree at 64 tokens.
  - Code: LINs-lab/DeFT.
  - Sources: [DeFT arXiv](https://arxiv.org/abs/2404.00242), [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a6df53f082619d02b9fad64a022e5de3-Abstract-Conference.html).
- **[unverified this session]** ChunkAttention (prefix-aware KV with a prefix tree, [arXiv 2402.15220](https://arxiv.org/abs/2402.15220)), RelayAttention (long shared system prompts, [arXiv 2402.14808](https://arxiv.org/abs/2402.14808)), FlashInfer cascade/shared-prefix attention ([arXiv 2501.01005](https://arxiv.org/abs/2501.01005)), and SpecInfer token-tree verification ([arXiv 2305.09781](https://arxiv.org/abs/2305.09781)).

**Cache management / fork semantics:**
- **SGLang / RadixAttention:**
  - It provides `fork` (parallel copies of the prompt state) and `join` primitives. For example, an essay judge forks into three copies, one per scoring dimension.
  - RadixAttention reuses KV across calls in a radix tree.
  - For the ReAct and generative-agents workloads, SGLang reuses the KV of the agent template and of previous calls.
  - Source: [SGLang arXiv 2312.07104](https://arxiv.org/html/2312.07104v2).
- **BatchLLM** (MLSys 2026):
  - It identifies common prefixes globally, ahead of time, instead of relying on LRU caches. It schedules requests that share a prefix together, reorders them to mix decode with prefill chunks, and uses memory-centric token batching.
  - It reports 1.3–10.8x over vLLM/SGLang on microbenchmarks and an industry workload.
  - The v1 abstract claimed only 1.1–2x over vLLM, so the figures differ by version.
  - Sources: [BatchLLM arXiv](https://arxiv.org/abs/2412.03594), [MLSys 2026](https://mlsys.org/virtual/2026/poster/3610).
- **KVFlow** (NeurIPS 2025, UCSD/AWS):
  - It models the multi-agent workflow as an Agent Step Graph and gives each agent a steps-to-execution score.
  - That score drives node-level eviction in the tree cache, replacing LRU, and the system prefetches CPU-resident KV for agents due in the next step.
  - It reports up to 1.83x (single workflow, large prompts) and 2.19x (many concurrent workflows) over SGLang's hierarchical radix cache.
  - Source: [KVFlow arXiv 2507.07400](https://arxiv.org/abs/2507.07400) [abstract only].
- **Continuum** (ICLR 2026, Berkeley/Tsinghua):
  - It pins a KV cache with a time-to-live (TTL) across tool calls and uses program-level FCFS scheduling.
  - It is evaluated on SWE-Bench and BFCL with Llama-3.1 8B and 70B.
  - Reported speedups vary by version, from 1.12–3x to "up to 8.18x".
  - A vLLM-fork preview is released.
  - Source: [Continuum arXiv 2511.02230](https://arxiv.org/abs/2511.02230).
- **TokenDance** (arXiv 2604.03143, April 2026, preprint under review):
  - It targets the All-Gather pattern in multi-agent apps, where each round redistributes the combined context to every agent.
  - A KV Collector reuses KV once per round, and Diff-Aware Storage keeps sibling agents' caches as block-sparse diffs against one master copy.
  - It reports up to 2.7x more concurrent agents than vLLM with prefix caching under SLO, up to 17.5x less per-agent KV storage, and 1.9x prefill speedup over position-independent caching.
  - Source: [TokenDance](https://arxiv.org/abs/2604.03143).
- **ForkKV** (arXiv 2604.06370, April 2026):
  - It applies OS fork with copy-on-write to KV for multi-LoRA agents.
  - A DualRadixTree lets children inherit the shared KV and copy-on-write only their divergent parts, and a ResidualAttention kernel rebuilds the KV in SRAM.
  - It reports up to 3.0x throughput over multi-LoRA serving systems; datasets are not named in the abstract.
  - Source: [ForkKV](https://arxiv.org/abs/2604.06370) [abstract only].
- **GraniKV** (arXiv 2608.15584): asymmetric-granularity KV paging for multi-agent systems with a long shared prefix. Seen only as a search hit; not read. Source: [GraniKV](https://arxiv.org/pdf/2608.15584).
- **MLX feature request:** a branchable KV cache with an immutable shared prefix, copy-on-write suffixes and a `fork()` handle. It is a proposal (RFC), not implemented. Source: [mlx-swift-lm #629](https://github.com/ml-explore/mlx-swift-lm/issues/629).
- **[unverified this session]**
  - vLLM PagedAttention shares KV blocks with copy-on-write for parallel sampling and beam search ([arXiv 2309.06180](https://arxiv.org/abs/2309.06180)).
  - Prompt Cache: modular, position-aware reuse of prompt modules ([arXiv 2311.04934](https://arxiv.org/abs/2311.04934)).
  - CacheBlend: non-prefix KV fusion for RAG ([arXiv 2405.16444](https://arxiv.org/abs/2405.16444)).
  - DroidSpeak: KV reuse across fine-tuned variants of one base model ([arXiv 2411.02820](https://arxiv.org/abs/2411.02820)).
  - Mooncake: KV-centric disaggregated serving with released traces ([arXiv 2407.00079](https://arxiv.org/abs/2407.00079)).
  - LMCache: a KV offload and sharing layer.

**Distributed scheduling / program-aware serving:**
- **Preble** (ICLR 2025, UCSD):
  - It is the first distributed serving platform built around prompt sharing. It co-optimizes KV reuse and load balancing with a global request scheduler plus a per-GPU iteration scheduler.
  - It reports 1.5–14.5x average and 2–10x p99 latency gains over SOTA.
  - Source: [Preble arXiv 2407.00023](https://arxiv.org/abs/2407.00023).
- **Autellix** (Berkeley/GDM/SJTU, 2025):
  - It treats a program as the scheduling unit to cut head-of-line blocking, and reports 4–15x program throughput at the same latency vs vLLM.
  - It has no explicit KV fork API. Parallel LATS threads share one per-program priority entry.
  - Requests of 2048 tokens or fewer go to the least-used engine; longer ones stay on their program's engine for locality.
  - Source: [Autellix arXiv 2502.13965](https://arxiv.org/html/2502.13965).
- **Parrot** (OSDI 2024, SJTU/MSR): its "Semantic Variable" exposes the dataflow between chained LLM requests to the service, and it reports up to an order-of-magnitude gain. Source: [USENIX OSDI'24](https://www.usenix.org/conference/osdi24/presentation/lin-chaofan).
- **AgentServeSim** (arXiv 2606.09613; listed at NeurIPS 2026): a hardware-aware simulator for multi-turn agent serving. It models KV residency across tool gaps and cross-turn prefix reuse. Source: [AgentServeSim](https://arxiv.org/abs/2606.09613) [not read in full].
- **XPerf** (arXiv 2608.20370): a benchmarking framework for agentic workloads, with 8 default apps (coding, deep research, QA, ...). Source: [XPerf](https://arxiv.org/pdf/2608.20370) [search hit only].

### Inferences
- The mechanisms an intervention-aware server needs already exist piecemeal:
  - copy-on-write KV fork (vLLM, ForkKV)
  - radix sharing of the common history (SGLang)
  - diff storage across siblings (TokenDance)
  - lookahead eviction from a known step graph (KVFlow)
  - TTL pinning across non-LLM gaps (Continuum; an analogue of environment-step gaps in a simulation)
  - globally planned prefix grouping (BatchLLM; the analogue of knowing all K branches in advance)
- What is missing is a scheduler that knows the branch structure (the intervention tree) and the per-branch simulation clock. TokenDance's sibling-diff idea maps naturally onto K branches whose contexts stay mostly identical after the branch point.

### Gaps
- I did not fetch the full texts of ForkKV, GraniKV, KVFlow (for datasets), AgentServeSim or XPerf.
- I did not verify these this session: Ayo/Teola, Conveyor, Tempo, Kairos, ALTO, "AgentServe", LMCache, the Mooncake trace contents, the CacheBlend and DroidSpeak benchmarks, or the ChunkAttention, RelayAttention and FlashInfer evaluations.

## (b) Benchmarks / workloads / traces used by these papers

### Takeaway
Branching workloads in this literature are reasoning trees, not simulations:
- tree-of-thought (GSM8K)
- skeleton-of-thought
- branch-solve-merge judging
- Graph-of-Thoughts tasks
- LATS/MCTS on HotpotQA
- few-shot shared-prefix batches
- parallel sampling for competitive programming
- RL rollout trees (math, SWE-bench, τ²-Bench)

Agent workloads are ShareGPT, BFCL, SWE-bench, ReAct traces, ToolBench and LooGLE. The one simulation workload is Generative Agents (Smallville) trace replay, and since 2026 also AgentSociety.

### Cited Findings
- **SGLang's evaluation set:**
  - 5-shot MMLU and 20-shot HellaSwag
  - ReAct agent trace replay and Generative Agents trace replay (Park et al. 2023)
  - tree-of-thought on GSM-8K, skeleton-of-thought (tip generation) and an LLM judge using branch-solve-merge
  - JSON decoding, multi-turn chat (4 turns of 256–512 input tokens each) and a DSPy RAG pipeline
  - Source: [SGLang](https://arxiv.org/html/2312.07104v2).
- **Autellix's workloads:**
  - ShareGPT, replaying full conversations: mean 6.66 calls per program, up to 80.
  - BFCLv3 (ReAct tool use): 735 prefill and 34 decode tokens per call, 10.75 calls per program.
  - LATS (MCTS on HotpotQA): 159.7 calls per program, 467 prefill and 73 decode tokens per call; a fork/merge DAG.
  - A mix of the three.
  - Programs arrive as a Poisson process. Prefix cache-hit rates exceed 90% within a program; across programs, sharing is mostly limited to the system prompt.
  - Source: [Autellix](https://arxiv.org/html/2502.13965).
- **Preble:** five workloads, including tool-augmented LLMs (ToolBench), chain- or tree-structured prompting, LooGLE (long documents) and programming. Gains over SGLang were largest on ToolBench and LooGLE. Source: [Preble](https://arxiv.org/abs/2407.00023).
- **Continuum:** SWE-Bench and BFCL agent traces. Source: [Continuum](https://arxiv.org/abs/2511.02230).
- **DeFT:**
  - few-shot prompting (a prefix plus several suffixes)
  - multi-step reasoning on Graph-of-Thoughts tasks (sorting, document merging, keyword counting, set intersection)
  - speculative decoding
  - Source: [DeFT](https://arxiv.org/abs/2404.00242).
- **Hydragen:** synthetic shared-prefix batches (1K–16K prefix) and competitive-programming parallel sampling. Source: [Hydragen](https://arxiv.org/abs/2402.05099).
- **TokenDance:** GenerativeAgents and AgentSociety. Source: [TokenDance](https://arxiv.org/abs/2604.03143).
- **AI Metropolis** (MLSys 2025, Stanford/GaTech):
  - GenAgent Smallville: 25 agents on a 100x140 grid, traces from 40 simulated days, about 56.7k LLM calls per day.
  - Scaled to 1,000 agents by concatenating Smallvilles, with a busy hour (12–1 PM, about 5,000 calls) and a quiet hour (6–7 AM, about 800 calls).
  - Models: Llama-3-8B on L4s, Llama-3-70B and Mixtral-8x7B on A100s, served by SGLang v0.1.17.
  - Prefix caching was disabled for stable benchmarks; the paper notes it gives roughly 20% throughput.
  - It reports 1.3–4.15x over globally synchronized parallel simulation.
  - Sources: [AI Metropolis arXiv](https://arxiv.org/html/2411.03519v1), [MLSys 2025](https://mlsys.org/virtual/2025/poster/3243).
- **RL rollout trees** (each workload in its source):
  - TreePO uses segment-level tree sampling with shared-prefix KV reuse across a subtree, and reports about 40% less trajectory inference time (up to 43% fewer GPU hours at equal accuracy). Sources: [TreePO arXiv 2508.17445](https://arxiv.org/abs/2508.17445), [ICML 2026 poster](https://icml.cc/virtual/2026/poster/61677).
  - HARTS covers agentic RL over arbitrary rollout trees on hybrid-attention models, and reports a 4.81–4.87x fwd/bwd speedup on an agentic workload built from SWE-bench. Source: [HARTS arXiv 2608.28158](https://arxiv.org/pdf/2608.28158) [search snippet only].
  - Tree Training computes each shared prefix once in forward and backward. Source: [arXiv 2511.00413](https://arxiv.org/pdf/2511.00413v2) [snippet].
  - AReaL-DTA (dynamic tree attention) reports 9.43x compression on τ²-Bench rollouts from prefix sharing. Source: [ICML 2026 slides](https://icml.cc/media/icml-2026/Slides/62287.pdf) [snippet; attribution of the slides to AReaL-DTA comes from the search summary].
  - Tree-GRPO is related agent-RL work that shares common prefixes across tree rollouts. Source: [arXiv 2509.21240](https://arxiv.org/pdf/2509.21240) [snippet].

### Inferences
- Branching benchmarks in serving papers are shallow (a 2–3 level tree, a few dozen tokens per branch) or reasoning-search trees. None has the "long shared simulation history, then K long multi-agent continuations" shape.
- Generative Agents (Smallville) traces are the de facto multi-agent simulation workload: SGLang, AI Metropolis, TokenDance. AgentSociety is emerging.
- RL tree rollouts (TreePO, HARTS, AReaL-DTA, Tree-GRPO) are the closest structural match: branch points mid-trajectory, followed by environment interaction.

### Gaps
- I could not confirm the exact BFCL/SWE-bench trace details for Continuum, the KVFlow datasets, or the Mooncake/BurstGPT usage in the agent papers.

## (c) Is any benchmark a multi-agent simulation with interventions or counterfactual branching?

### Takeaway
I found **no** serving benchmark or system that evaluates multi-agent simulations with intervention or counterfactual branches.
- The multi-agent simulation workloads (Smallville, AgentSociety) are run as single factual timelines.
- Counterfactual-rollout work exists only on the analysis side (Causal Agent Replay) or outside LLM serving (video world models).
- This is a genuine gap for "intervention-aware serving".

### Cited Findings
- **AI Metropolis:** no interventions, counterfactuals or forking. Speculative execution is listed only as future work. Source: [AI Metropolis](https://arxiv.org/html/2411.03519v1).
- **TokenDance** uses GenerativeAgents and AgentSociety but describes no forks, interventions or counterfactuals. Source: [TokenDance](https://arxiv.org/abs/2604.03143).
- **SGLang's** Generative Agents workload is plain trace replay of the original paper, with no branching described. Source: [SGLang](https://arxiv.org/html/2312.07104v2).
- **Causal Agent Replay (CAR)** (2026):
  - It treats an agent run as a structural causal model, intervenes on one step, and re-executes under the same stochastic policy to estimate the outcome shift, with Monte-Carlo Shapley credit assignment.
  - It is validated on synthetic models with planted ground truth, not on a serving workload.
  - It is the closest "branch-at-step-t, roll out many continuations" workload and is open source.
  - Source: [CAR alphaXiv 2606.08275](https://www.alphaxiv.org/abs/2606.08275) [summary only].
- **Twin Rollouts:** counterfactual branching mid-rollout in video world models, with factual and counterfactual branches coupled through shared exogenous noise. It is a design reference (common random numbers across branches), not LLM serving. Source: [arXiv 2608.08982](https://arxiv.org/pdf/2608.08982).
- **Counterfactual reasoning benchmarks** (CounterBench, WhatIfBench) test text reasoning, not branching rollouts. Source: [CounterBench](https://arxiv.org/pdf/2502.11008).
- **A blog prototype ("SwarmKV")** prefills a shared document once, snapshots the KV state, and restores it into separate llama.cpp contexts for parallel branches. It is not peer-reviewed. Source: [TDS write-up](https://towardsdatascience.com/kv-cache-reuse-for-multi-agent-llm-inference-i-built-a-c-orchestrator-so-my-gpu-would-stop-reading-the-same-document-twice/).

### Inferences
- **A natural new benchmark:** take Smallville or AgentSociety traces, snapshot at step t, apply K interventions (to an agent's memory or persona, or to an environment event), and roll each branch forward H steps. The metrics would be:
  - KV reuse across branches
  - branch-level makespan
  - fidelity, meaning branches are bit-identical to independent runs under fixed seeds
- No existing named benchmark appears to cover "many counterfactual rollouts sharing a prefix" for agent simulations. The closest are TreePO/HARTS/AReaL-DTA rollout trees, LATS in Autellix, and CAR's intervene-and-replay.
- Twin Rollouts' shared-noise coupling suggests branches should share sampling seeds and RNG state, not only KV. That has implications for batch-invariant or deterministic kernels.

### Gaps
- I may have missed 2026 workshop papers on "simulation forking" or "what-if" LLM serving. Searches with the phrasing "counterfactual rollouts agent simulation serving" returned nothing relevant.
- I did not check whether AgentSociety, Concordia, or OASIS-style simulators ship snapshot/fork tooling.
