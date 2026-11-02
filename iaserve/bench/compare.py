"""Compare serving configurations on an identical workload and verify outputs match.

Client-side baselines (the server configuration is chosen by how you launch it; see
``configs/server``):

* ``independent``  plain batched inference, no reuse.
* ``exact_cache``  plus a client-side exact response cache keyed on the full prompt.
* ``sibling``      same requests with branch lineage pushed to a server running SIBLING.

Server-side baselines to launch separately and pass as ``--label``: ScaleSim (hierarchical
cache + holding), EAGLE with a draft model, or an n-gram proposer; see docs/plan.md.

Example::

    python -m iaserve.bench.compare --server http://localhost:8001 --model Qwen/Qwen2.5-1.5B-Instruct \
        --out runs/cmp --baselines independent,exact_cache,sibling --agents 50 --steps 4

Every configuration must reproduce ``independent``'s outputs exactly (greedy decoding); the
report flags any mismatch, since a faster run with different outputs does not count.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from iaserve.overlap.schema import GenRecord, read_jsonl
from iaserve.sim.run_branches import ExperimentConfig, run_experiment

BASELINES = ("independent", "exact_cache", "sibling")


def _cfg_for(name: str, base: ExperimentConfig, out: Path) -> ExperimentConfig:
    d = dict(base.__dict__)
    d.update(out=out / name, exact_cache=False, push_lineage=False)
    if name == "exact_cache":
        d["exact_cache"] = True
    elif name == "sibling":
        d["push_lineage"] = True
    return ExperimentConfig(**d)


def run_records(run_dir: Path, n_branches: int) -> Tuple[Dict[tuple, GenRecord], int]:
    """Latest record per (branch, agent, step) in a run directory, plus the number of raw lines.

    A directory that was restarted before ``run_experiment`` cleared old files can hold an
    interrupted attempt's records in front of the real ones; the last record per key wins and the
    caller can report ``lines - len(records)`` duplicates.
    """
    out: Dict[tuple, GenRecord] = {}
    lines = 0
    for i in range(n_branches):
        path = run_dir / f"branch_{i}.jsonl"
        if not path.exists():
            continue
        for r in read_jsonl(path):
            lines += 1
            out[(r.branch, r.agent, r.step)] = r
    return out, lines


def _outputs(run_dir: Path, n_branches: int) -> Dict[tuple, str]:
    records, _ = run_records(run_dir, n_branches)
    return {k: r.output for k, r in records.items()}


def run_counts(run_dir: Path, n_branches: int) -> Dict[str, Any]:
    """Token, latency and finish-reason totals over one record per (branch, agent, step)."""
    records, lines = run_records(run_dir, n_branches)
    completion = prompt = cached = 0
    latencies: List[float] = []
    finish: Dict[str, int] = {}
    for r in records.values():
        completion += r.completion_tokens or 0
        prompt += r.prompt_tokens or 0
        cached += r.cached_tokens or 0
        latencies.append(r.latency_s)
        finish[str(r.finish_reason)] = finish.get(str(r.finish_reason), 0) + 1
    return {
        "requests": len(records),
        "duplicate_records": lines - len(records),
        "completion_tokens": completion,
        "prompt_tokens": prompt,
        "cached_prompt_tokens": cached,
        "mean_latency_s": (sum(latencies) / len(latencies)) if latencies else None,
        "finish_reasons": finish,
    }


def equality_report(ref: Dict[tuple, str], other: Dict[tuple, str]) -> Dict[str, Any]:
    keys = sorted(set(ref) | set(other))
    missing = [k for k in keys if k not in other]
    extra = [k for k in keys if k not in ref]
    mism = [k for k in keys if k in ref and k in other and ref[k] != other[k]]
    return {
        "compared": len(keys),
        "mismatched": len(mism),
        "missing": len(missing),
        "extra": len(extra),
        "first_mismatches": [list(k) for k in mism[:5]],
        "identical": not mism and not missing,
    }


async def compare(base: ExperimentConfig, baselines: List[str], label: Optional[str]) -> Dict[str, Any]:
    base.out.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    outputs: Dict[str, Dict[tuple, str]] = {}
    for name in baselines:
        cfg = _cfg_for(name, base, base.out)
        print(f"=== running {name} -> {cfg.out}", file=sys.stderr)
        summary = await run_experiment(cfg)
        results[name] = {
            "wall_total_s": summary["wall_total_s"],
            "gpu_seconds": summary["gpu"]["gpu_seconds"],
            "busy_gpu_seconds": summary["gpu"]["busy_gpu_seconds"],
            "peak_mem_mib": summary["gpu"]["peak_mem_mib"],
            "sibling_stats_after": summary["sibling_stats_after"],
            "exact_cache": summary["exact_cache"],
        }
        outputs[name] = _outputs(cfg.out, len(base.branches))
    ref_name = "independent" if "independent" in outputs else baselines[0]
    for name in baselines:
        results[name]["outputs_vs_" + ref_name] = equality_report(outputs[ref_name], outputs[name])
    report = {"label": label, "reference": ref_name, "results": results}
    (base.out / "compare.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://localhost:8001")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--baselines", default="independent,exact_cache")
    p.add_argument("--label", default=None, help="free-text label for the server configuration")
    p.add_argument("--branches", default="baseline,warning_label")
    p.add_argument("--agents", type=int, default=20)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--mode", default="step-donor-first")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    baselines = [b.strip() for b in a.baselines.split(",") if b.strip()]
    for b in baselines:
        if b not in BASELINES:
            raise SystemExit(f"unknown baseline {b!r}; choose from {BASELINES}")
    base = ExperimentConfig(
        server=a.server,
        model=a.model,
        out=a.out,
        branches=[b.strip() for b in a.branches.split(",") if b.strip()],
        agents=a.agents,
        steps=a.steps,
        max_tokens=a.max_tokens,
        mode=a.mode,
        seed=a.seed,
    )
    report = asyncio.run(compare(base, baselines, a.label))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
