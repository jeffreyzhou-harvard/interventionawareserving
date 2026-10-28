# CS2430 Project Proposal

Michelle Liu, Jeffrey Zhou, Maher Harp

> This is the proposal as submitted. The working plan that supersedes parts of it lives in
> [plan.md](plan.md).

## Problem Statement

In LLM agent simulations, evaluating different interventions on the same scenario requires
running closely related versions of a world which can generate substantial redundant
computations.

Imagine you're using 100 LLM agents to simulate people on a social media platform and you want
to test whether warning labels reduce misinformation. You run two versions of the same
simulation, one where a misleading post appears without a warning and one where the same post
appears with a warning label. Both worlds start with the same agents, personalities, and
conversation histories but running both worlds independently means asking the model to generate
all those agents' responses again even though some agents may react identically or very
similarly. These branches often produce similar inference requests but serving each request
independently can repeat decoding work even when the resulting responses overlap. However,
exact response caching can't reuse complete answers once an agent's inputs are different which
limits the amount of computation that can be shared across interventions.

We want to build a serving runtime that jointly schedules token generation and speculative
verification across different branches of simulation, using one branch's output as draft tokens
for another. This requires deciding which requests should run first, which should verify
available drafts, and which should wait or execute independently. The runtime would use
intervention relationships and current resource availability to make these decisions, accounting
for batching efficiency, queueing delays, and available GPU memory. Our goal is to reduce E2E
simulation completion time and GPU-seconds relative to ordinary batched inference with exact
response caching while preserving the outputs each branch would produce under independent greedy
decoding.

## Relevance

As models improve in their ability to simulate human behavior, agent-based simulations will play
an increasingly important role in evaluating interventions (e.g. economic and social policy,
social media regulation, etc). However, our ability to search the space of possible
interventions will be constrained by the resource and time costs of these simulations, which may
be large in model size, number of agents and time horizon. Our project aims to build an engine
for testing interventions that scales sub-linearly with the number of interventions.

## Potential Challenges

A potential challenge that might be faced in solving the problem would be whether the different
intervention branches would produce enough overlapping output for reuse to help. Small changes
in an agent's feed can change its response, and differences can accumulate as agents remember
earlier interactions. Some stronger models may respond a lot more differently to interventions,
so the assumption that savings will persist across models cannot be used.

We also need to preserve the correctness of the process as a whole. Every reused output must be
verified under the receiving branch's actual context, and tool calls must execute against that
branch's own state. We will start with the greedy decoding since preserving stochastic behavior
across branches adds complexity.

Another challenge is making verification and scheduling cheaper than regular generation. Waiting
for another branch's output, checking draft tokens, and storing shared results all introduce
overhead. Sharing may also reduce batching efficiency. The scheduler must decide when to reuse
an output and when to generate independently.

Finally, implementing token-level verification requires access to the inference engine. We will
need to keep the implementation manageable and compare against strong baselines, including exact
caching and retrieval-based speculative decoding. Our evaluation must show that
intervention-aware scheduling improves end-to-end runtime, including when inference becomes
cheaper, rather than only showing that some tokens can be reused.

## Milestones and Division of Work

We aim to accomplish these tasks by the midterm report:

1. Identify a real-world application of our simulation engine, in consultation with experts in
   those real-world domains. Some areas we plan on exploring are targeted social media
   regulation and targeted economic interventions (e.g. cash transfers). We will use this
   real-world application to determine what interventions we run and what simulation
   environment we use.
2. Stress-test our hypothesis that, for our simulation engine and types of intervention, there
   are enough agents whose behavior does not diverge across multiple worlds for a large enough
   number of time steps for our "copy-on-divergence" mechanism to meaningfully save compute and
   memory resources. In this process, we can also characterize what kinds of simulation engines
   and intervention types our hypothesis holds more strongly for.
3. Choose an open-source simulation platform to run and patch it according to our use case, or
   build our own platform if we find that pre-existing platforms are insufficient for our use
   case.
