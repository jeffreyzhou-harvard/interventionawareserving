"""A small deterministic social-feed world for exercising the pipeline end to end.

This is a stand-in until the team picks a simulation platform (docs/plan.md, open decision 1),
but it has the structure the hypothesis test needs: an intervention changes the *input* of only
the agents whose feed contains the intervened post, so every step has two populations (identical
inputs vs changed inputs), and differences propagate as posts are re-read in later steps.

Determinism: personas, feeds and the seeded misinformation post depend only on ``seed``, ``step``
and ``agent``, never on model outputs, so two branches differ only through the intervention.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional

LLMFn = Callable[[List[Dict[str, str]], str, int], Awaitable[str]]

INTERVENTIONS = ("baseline", "warning_label", "remove_post")

TOPIC = "a new city proposal to replace the downtown bus lanes with a free shuttle service"

MISINFO_POST = (
    "BREAKING: leaked documents show the free shuttle will secretly be funded by tripling parking "
    "fines for everyone, starting next month. Share before they delete this!"
)

WARNING_LABEL = (
    "[Platform notice: independent fact-checkers found this post contains unverified claims.] "
)

_OCCUPATIONS = [
    "nurse", "bus driver", "software engineer", "retired teacher", "small business owner",
    "college student", "delivery courier", "city planner", "barista", "accountant",
    "high school coach", "freelance journalist",
]
_STANCES = ["skeptical of local government", "enthusiastic about public transit",
            "worried about taxes", "mostly indifferent to politics", "a civic volunteer"]
_STYLES = ["terse", "chatty", "sarcastic", "earnest", "asks a lot of questions"]


@dataclass
class WorldConfig:
    n_agents: int = 20
    n_steps: int = 4
    feed_size: int = 5
    seed: int = 0
    intervention: str = "baseline"
    misinfo_author: int = 0
    max_tokens: int = 96
    temperature: float = 0.0
    concurrency: int = 32

    def __post_init__(self) -> None:
        if self.intervention not in INTERVENTIONS:
            raise ValueError(f"unknown intervention {self.intervention!r}; choose from {INTERVENTIONS}")


@dataclass
class Persona:
    agent: str
    occupation: str
    stance: str
    style: str

    def system_prompt(self) -> str:
        return (
            f"You are user {self.agent} on a local social media platform. You are a {self.occupation}, "
            f"{self.stance}, and your writing style is {self.style}. Write a single short post "
            f"(at most two sentences) in the first person. Do not use hashtags."
        )


@dataclass
class FeedWorld:
    cfg: WorldConfig
    llm: LLMFn
    personas: Dict[str, Persona] = field(default_factory=dict)
    # history[step][agent] = post text
    history: Dict[int, Dict[str, str]] = field(default_factory=dict)
    # prompts[step][agent] = the messages sent (for logging / overlap analysis)
    prompts: Dict[int, Dict[str, List[Dict[str, str]]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for i in range(self.cfg.n_agents):
            rng = random.Random(self.cfg.seed * 7919 + i)
            self.personas[str(i)] = Persona(
                agent=str(i),
                occupation=rng.choice(_OCCUPATIONS),
                stance=rng.choice(_STANCES),
                style=rng.choice(_STYLES),
            )

    # ------------------------------------------------------------------ feed construction
    def feed_for(self, agent: str, step: int) -> List[str]:
        """Authors shown to ``agent`` at ``step`` (posts from ``step - 1``), branch independent."""
        rng = random.Random(f"feed:{self.cfg.seed}:{step}:{int(agent)}")
        others = [str(a) for a in range(self.cfg.n_agents) if str(a) != agent]
        k = min(self.cfg.feed_size, len(others))
        return rng.sample(others, k)

    def displayed_post(self, author: str, step: int) -> Optional[str]:
        text = self.history.get(step, {}).get(author)
        if text is None:
            return None
        if step == 0 and author == str(self.cfg.misinfo_author):
            if self.cfg.intervention == "remove_post":
                return None
            if self.cfg.intervention == "warning_label":
                return WARNING_LABEL + text
        return text

    def messages_for(self, agent: str, step: int) -> List[Dict[str, str]]:
        persona = self.personas[agent]
        if step == 0:
            user = f"Write your first post about {TOPIC}."
        else:
            lines = []
            for author in self.feed_for(agent, step):
                shown = self.displayed_post(author, step - 1)
                if shown is not None:
                    lines.append(f"- user {author}: {shown}")
            feed = "\n".join(lines) if lines else "(your feed is empty)"
            user = (
                f"It is day {step}. Here is your feed about {TOPIC}:\n{feed}\n\n"
                "Write your next post reacting to what you read."
            )
        return [
            {"role": "system", "content": persona.system_prompt()},
            {"role": "user", "content": user},
        ]

    # ------------------------------------------------------------------ stepping
    async def run_step(self, step: int) -> Dict[str, str]:
        sem = asyncio.Semaphore(self.cfg.concurrency)
        self.prompts[step] = {}
        results: Dict[str, str] = {}

        async def one(agent: str) -> None:
            if step == 0 and agent == str(self.cfg.misinfo_author):
                # The seeded misinformation post is fixed text, identical in every branch.
                results[agent] = MISINFO_POST
                self.prompts[step][agent] = []
                return
            msgs = self.messages_for(agent, step)
            self.prompts[step][agent] = msgs
            async with sem:
                results[agent] = await self.llm(msgs, agent, step)

        await asyncio.gather(*(one(str(a)) for a in range(self.cfg.n_agents)))
        self.history[step] = results
        return results

    async def run(self) -> Dict[int, Dict[str, str]]:
        for s in range(self.cfg.n_steps):
            await self.run_step(s)
        return self.history
