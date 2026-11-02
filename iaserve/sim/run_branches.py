"""Run a baseline world and one or more intervention worlds against a server, logging everything.

Example (server started with ``scripts/launch_server.sh configs/server/dev_sibling_qwen2.5-1.5b.yaml``)::

    python -m iaserve.sim.run_branches --server http://localhost:8001 \
        --model Qwen/Qwen2.5-1.5B-Instruct --agents 20 --steps 4 \
        --branches baseline,warning_label --mode step-donor-first --push-lineage \
        --out runs/demo

Then ``python -m iaserve.overlap.analyze --donor runs/demo/branch_0.jsonl --receiver runs/demo/branch_1.jsonl --out runs/demo/overlap``.

Modes
-----
``sequential``       finish branch 0, then branch 1, ... (maximal draft availability).
``step-donor-first`` for each step: donor branch first, then the other branches concurrently
                     (the simplest useful scheduling policy; drafts for step s exist when s runs).
``concurrent``       all branches and steps at once (pure batching baseline, no draft guarantee).

The run records prompts, outputs, per-request latency, per-branch wall time, GPU memory
(nvidia-smi), and the engine's SIBLING counters when available.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from iaserve.overlap.schema import JsonlWriter
from iaserve.sim.client import ChatClient
from iaserve.sim.gpu_monitor import GpuMonitor
from iaserve.sim.world import INTERVENTIONS, FeedWorld, WorldConfig

MODES = ("sequential", "step-donor-first", "concurrent")


@dataclass
class ExperimentConfig:
    server: str
    model: str
    out: Path
    branches: List[str]
    agents: int = 20
    steps: int = 4
    feed_size: int = 5
    seed: int = 0
    max_tokens: int = 96
    temperature: float = 0.0
    mode: str = "step-donor-first"
    push_lineage: bool = False
    push_timesteps: bool = False
    flush_cache: bool = False
    concurrency: int = 32
    exact_cache: bool = False  # client-side exact response cache across branches (baseline)
    # SIBLING servers: by default every run starts from an empty draft registry and an explicit
    # lineage, so drafts never leak between runs against the same server process.
    keep_registry: bool = False

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        for b in self.branches:
            if b not in INTERVENTIONS:
                raise ValueError(f"unknown branch/intervention {b!r}; choose from {INTERVENTIONS}")


class ExactCache:
    """Client-side exact response cache keyed on the full prompt (the exact-caching baseline)."""

    def __init__(self) -> None:
        self.store: Dict[str, str] = {}
        self.hits = 0
        self.misses = 0

    def key(self, model: str, messages: List[Dict[str, str]], max_tokens: int, temperature: float) -> str:
        return json.dumps([model, messages, max_tokens, temperature], sort_keys=True)


def _make_llm(client: ChatClient, branch_id: str, cfg: ExperimentConfig, cache: Optional[ExactCache]):
    async def llm(messages: List[Dict[str, str]], agent: str, step: int) -> str:
        if cache is not None:
            k = cache.key(cfg.model, messages, cfg.max_tokens, cfg.temperature)
            if k in cache.store:
                cache.hits += 1
                return cache.store[k]
            cache.misses += 1
        res = await client.chat(
            messages,
            branch=branch_id,
            agent=agent,
            step=step,
            max_tokens=cfg.max_tokens,
            temperature=cfg.temperature,
            seed=cfg.seed,
        )
        if cache is not None:
            cache.store[k] = res.text
        return res.text

    return llm


def _clear_run_outputs(out: Path) -> int:
    """Remove a previous attempt's records from a run directory; returns the number of files removed.

    ``JsonlWriter`` appends (so an interrupted run keeps what it logged), but a run directory
    belongs to one run: restarting into a directory that still holds an interrupted attempt's
    records would put those records in front of the new ones and inflate every per-run count.
    """
    removed = 0
    for p in list(out.glob("branch_*.jsonl")) + [out / "summary.json"]:
        if p.exists():
            p.unlink()
            removed += 1
    return removed


async def run_experiment(cfg: ExperimentConfig) -> Dict[str, Any]:
    cfg.out.mkdir(parents=True, exist_ok=True)
    stale = _clear_run_outputs(cfg.out)
    if stale:
        print(f"removed {stale} file(s) left by an earlier attempt in {cfg.out}", file=sys.stderr)
    cache = ExactCache() if cfg.exact_cache else None
    logs: Dict[str, JsonlWriter] = {}
    clients: Dict[str, ChatClient] = {}
    worlds: Dict[str, FeedWorld] = {}
    for idx, name in enumerate(cfg.branches):
        bid = str(idx)
        logs[bid] = JsonlWriter(cfg.out / f"branch_{idx}.jsonl")
        clients[bid] = ChatClient(cfg.server, cfg.model, concurrency=cfg.concurrency, log=logs[bid])
        worlds[bid] = FeedWorld(
            WorldConfig(
                n_agents=cfg.agents,
                n_steps=cfg.steps,
                feed_size=cfg.feed_size,
                seed=cfg.seed,
                intervention=name,
                max_tokens=cfg.max_tokens,
                temperature=cfg.temperature,
                concurrency=cfg.concurrency,
            ),
            _make_llm(clients[bid], bid, cfg, cache),
        )

    control = clients["0"]
    if cfg.flush_cache:
        await control.flush_cache()
    lineage = {str(i): "0" for i in range(1, len(cfg.branches))}
    sibling_server = (await control.sibling_stats()) is not None
    if sibling_server and not cfg.keep_registry:
        await control.set_lineage({}, reset=True)
    if cfg.push_lineage and lineage:
        print(f"pushing lineage {lineage}", file=sys.stderr)
        print(await control.set_lineage(lineage, reset=not cfg.keep_registry), file=sys.stderr)
    stats_before = await control.sibling_stats()

    branch_wall: Dict[str, float] = {}
    t_all0 = time.perf_counter()
    with GpuMonitor() as mon:
        if cfg.mode == "sequential":
            for bid, world in worlds.items():
                t0 = time.perf_counter()
                for s in range(cfg.steps):
                    await _maybe_push_timesteps(control, cfg, s)
                    await world.run_step(s)
                branch_wall[bid] = time.perf_counter() - t0
        elif cfg.mode == "step-donor-first":
            acc = {bid: 0.0 for bid in worlds}
            for s in range(cfg.steps):
                await _maybe_push_timesteps(control, cfg, s)
                t0 = time.perf_counter()
                await worlds["0"].run_step(s)
                acc["0"] += time.perf_counter() - t0
                others = [bid for bid in worlds if bid != "0"]
                if others:
                    t0 = time.perf_counter()
                    await asyncio.gather(*(worlds[b].run_step(s) for b in others))
                    dt = time.perf_counter() - t0
                    for b in others:
                        acc[b] += dt
            branch_wall = acc
        else:  # concurrent
            t0 = time.perf_counter()
            await asyncio.gather(*(w.run() for w in worlds.values()))
            dt = time.perf_counter() - t0
            branch_wall = {bid: dt for bid in worlds}
    wall_total = time.perf_counter() - t_all0
    gpu = mon.summary()
    stats_after = await control.sibling_stats()

    for c in clients.values():
        await c.aclose()
    for lg in logs.values():
        lg.close()

    equality = _output_equality(worlds)
    summary: Dict[str, Any] = {
        "config": {**asdict(cfg), "out": str(cfg.out)},
        "lineage": lineage,
        "wall_total_s": wall_total,
        "branch_wall_s": branch_wall,
        "gpu": asdict(gpu),
        "sibling_stats_before": stats_before,
        "sibling_stats_after": stats_after,
        # Counters for this run only (the engine's counters accumulate over the server's life).
        "sibling_stats_delta": _stats_delta(stats_before, stats_after),
        "exact_cache": None if cache is None else {"hits": cache.hits, "misses": cache.misses},
        "output_equality_vs_branch_0": equality,
        "logs": {bid: str(lg.path) for bid, lg in logs.items()},
    }
    (cfg.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


async def _maybe_push_timesteps(control: ChatClient, cfg: ExperimentConfig, step: int) -> None:
    """ScaleSim metadata: every agent is invoked at the next step (invocation distance 0)."""
    if not cfg.push_timesteps:
        return
    agents = [str(a) for a in range(cfg.agents)]
    try:
        await control.update_agent_timesteps({a: 0 for a in agents}, {0: agents}, step)
    except Exception as e:  # pragma: no cover - server dependent
        print(f"warning: /v1/update failed: {e}", file=sys.stderr)


def _stats_delta(before: Optional[Dict[str, Any]], after: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Per-run SIBLING counters: ``after - before`` for integer counters, rates recomputed."""
    if not after:
        return None
    if not before:
        return after

    def diff(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in a.items():
            if isinstance(v, bool) or not isinstance(v, int):
                out[k] = v
            else:
                bv = b.get(k, 0)
                out[k] = v - (bv if isinstance(bv, int) and not isinstance(bv, bool) else 0)
        return out

    stats = diff(after.get("stats") or {}, before.get("stats") or {})
    registry = diff(after.get("registry") or {}, before.get("registry") or {})
    reqs = stats.get("reqs_verified") or 0
    drafted = stats.get("drafted_tokens") or 0
    accepted = stats.get("accepted_tokens") or 0
    committed = stats.get("committed_tokens") or 0
    stats["accepted_per_verified_req"] = accepted / reqs if reqs else 0.0
    stats["committed_per_verified_req"] = committed / reqs if reqs else 0.0
    stats["draft_acceptance_rate"] = accepted / drafted if drafted else 0.0
    return {"stats": stats, "registry": registry}


def _output_equality(worlds: Dict[str, FeedWorld]) -> Dict[str, Any]:
    """Per branch: fraction of (agent, step) outputs identical to branch 0, split by input identity."""
    base = worlds["0"]
    out: Dict[str, Any] = {}
    for bid, w in worlds.items():
        if bid == "0":
            continue
        same_in_same_out = same_in = diff_in_same_out = diff_in = 0
        per_step: Dict[int, Dict[str, int]] = {}
        for s, posts in w.history.items():
            ps = per_step.setdefault(s, {"identical_input": 0, "identical_input_same_output": 0, "changed_input": 0, "changed_input_same_output": 0})
            for a, text in posts.items():
                bt = base.history.get(s, {}).get(a)
                if bt is None:
                    continue
                same_prompt = w.prompts.get(s, {}).get(a) == base.prompts.get(s, {}).get(a)
                if same_prompt:
                    same_in += 1
                    ps["identical_input"] += 1
                    if text == bt:
                        same_in_same_out += 1
                        ps["identical_input_same_output"] += 1
                else:
                    diff_in += 1
                    ps["changed_input"] += 1
                    if text == bt:
                        diff_in_same_out += 1
                        ps["changed_input_same_output"] += 1
        out[bid] = {
            "identical_input_calls": same_in,
            "identical_input_same_output_frac": (same_in_same_out / same_in) if same_in else None,
            "changed_input_calls": diff_in,
            "changed_input_same_output_frac": (diff_in_same_out / diff_in) if diff_in else None,
            "per_step": per_step,
        }
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> ExperimentConfig:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8001")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--branches", default="baseline,warning_label", help=f"comma list from {INTERVENTIONS}")
    p.add_argument("--agents", type=int, default=20)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--feed-size", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--mode", choices=MODES, default="step-donor-first")
    p.add_argument("--push-lineage", action="store_true", help="POST /v1/branches (server in SIBLING mode)")
    p.add_argument("--push-timesteps", action="store_true", help="POST /v1/update each step (ScaleSim metadata)")
    p.add_argument("--flush-cache", action="store_true")
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--exact-cache", action="store_true", help="client-side exact response cache baseline")
    p.add_argument("--keep-registry", action="store_true", help="SIBLING: do not reset the draft registry before the run")
    a = p.parse_args(argv)
    return ExperimentConfig(
        server=a.server,
        model=a.model,
        out=a.out,
        branches=[b.strip() for b in a.branches.split(",") if b.strip()],
        agents=a.agents,
        steps=a.steps,
        feed_size=a.feed_size,
        seed=a.seed,
        max_tokens=a.max_tokens,
        temperature=a.temperature,
        mode=a.mode,
        push_lineage=a.push_lineage,
        push_timesteps=a.push_timesteps,
        flush_cache=a.flush_cache,
        concurrency=a.concurrency,
        exact_cache=a.exact_cache,
        keep_registry=a.keep_registry,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    cfg = parse_args(argv)
    summary = asyncio.run(run_experiment(cfg))
    print(json.dumps({k: summary[k] for k in ("wall_total_s", "branch_wall_s", "output_equality_vs_branch_0", "sibling_stats_delta")}, indent=2, default=str))
    print(f"wrote {cfg.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
