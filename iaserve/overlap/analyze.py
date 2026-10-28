"""Track A CLI: pair two branches' logs by (agent, step), split by whether the agent's input
changed, and report overlap plus the oracle chain-verification savings.

Example::

    python -m iaserve.overlap.analyze \
        --donor runs/exp1/branch_0.jsonl --receiver runs/exp1/branch_1.jsonl \
        --tokenizer Qwen/Qwen2.5-1.5B-Instruct --out runs/exp1/overlap

Outputs ``pairs.csv`` (one row per aligned agent call), ``summary.json`` (per population and per
step aggregates) and, with ``--plot``, PNG charts if matplotlib is installed.

Decision rule (from the plan): if, for agents whose inputs differ across branches, the mean
accepted prefix under ``prefix_k5`` is below 3-4 tokens, prefix-aligned drafting will not beat
plain decoding; look at the ``ngram`` columns (retrieval-style proposer) or pivot to KV sharing.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from iaserve.ids import pair_key
from iaserve.overlap.metrics import pair_metrics
from iaserve.overlap.schema import GenRecord, read_jsonl

Tokenizer = Callable[[str], List[Any]]


def make_tokenizer(name: Optional[str]) -> Tuple[Tokenizer, str]:
    if name:
        try:
            from transformers import AutoTokenizer  # type: ignore
        except ImportError as e:  # pragma: no cover - depends on environment
            raise SystemExit(
                "transformers is required for --tokenizer (pip install transformers)"
            ) from e
        tok = AutoTokenizer.from_pretrained(name)
        return (lambda s: tok.encode(s, add_special_tokens=False)), f"hf:{name}"
    return (lambda s: s.split()), "whitespace"


def tokens_of(rec: GenRecord, tokenizer: Tokenizer) -> List[Any]:
    if rec.output_token_ids is not None:
        return list(rec.output_token_ids)
    return tokenizer(rec.output)


def align(
    donor: Sequence[GenRecord], receiver: Sequence[GenRecord]
) -> List[Tuple[GenRecord, GenRecord]]:
    by_key = {pair_key(r.agent, r.step): r for r in donor}
    pairs = []
    for r in receiver:
        d = by_key.get(pair_key(r.agent, r.step))
        if d is not None:
            pairs.append((d, r))
    return pairs


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n": 0}
    numeric = [
        k
        for k, v in rows[0].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in ("step",)
    ]
    out: Dict[str, Any] = {"n": len(rows)}
    out["exact_match_frac"] = sum(1 for r in rows if r["exact_match"]) / len(rows)
    for k in numeric:
        out[f"mean_{k}"] = _mean([r[k] for r in rows])
    return out


def analyze(
    donor_path: Path,
    receiver_path: Path,
    out_dir: Path,
    tokenizer_name: Optional[str],
    ks: Sequence[int],
    policies: Sequence[str],
) -> Dict[str, Any]:
    tokenizer, tok_label = make_tokenizer(tokenizer_name)
    donor = read_jsonl(donor_path)
    receiver = read_jsonl(receiver_path)
    pairs = align(donor, receiver)
    if not pairs:
        raise SystemExit("no (agent, step) pairs matched between the two logs")

    rows: List[Dict[str, Any]] = []
    for d, r in pairs:
        m = pair_metrics(tokens_of(d, tokenizer), tokens_of(r, tokenizer), ks=ks, policies=policies)
        rows.append(
            {
                "agent": r.agent,
                "step": r.step,
                "input_identical": d.prompt_hash == r.prompt_hash,
                **m,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pops = {
        "all": rows,
        "input_identical": [r for r in rows if r["input_identical"]],
        "input_changed": [r for r in rows if not r["input_identical"]],
    }
    per_step: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for name, prow in pops.items():
        by_step: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in prow:
            by_step[int(r["step"])].append(r)
        per_step[name] = {s: summarize(v) for s, v in sorted(by_step.items())}

    summary = {
        "donor": str(donor_path),
        "receiver": str(receiver_path),
        "tokenizer": tok_label,
        "ks": list(ks),
        "policies": list(policies),
        "populations": {name: summarize(prow) for name, prow in pops.items()},
        "per_step": per_step,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_decision(summary: Dict[str, Any], threshold: float = 3.0) -> None:
    pops = summary["populations"]
    changed = pops.get("input_changed", {})
    ident = pops.get("input_identical", {})
    print(f"pairs: all={pops['all'].get('n')} identical_input={ident.get('n')} changed_input={changed.get('n')}")
    if changed.get("n"):
        key = "mean_prefix_k5_accepted_per_forward"
        acc = changed.get(key)
        red = changed.get("mean_prefix_k5_forward_reduction")
        ng = changed.get("mean_ngram_k5_forward_reduction")
        print(
            f"changed-input agents: accepted drafts/forward (prefix,k=5) = {acc:.2f}; "
            f"forward reduction prefix={red:.1%} ngram={ng:.1%}"
            if acc is not None and red is not None and ng is not None
            else "changed-input agents: metrics unavailable"
        )
        if acc is not None:
            verdict = "GO: prefix-aligned drafting is worth building" if acc >= threshold else (
                "PIVOT: prefix drafting is weak; compare the ngram columns, else KV-sharing-only"
            )
            print(f"decision (threshold {threshold}): {verdict}")
    if ident.get("n"):
        print(f"identical-input agents: exact-output fraction = {ident.get('exact_match_frac'):.1%} (exact cache territory)")


def maybe_plot(out_dir: Path, summary: Dict[str, Any]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots", file=sys.stderr)
        return
    for metric, fname in (
        ("mean_lcp", "lcp_by_step.png"),
        ("mean_prefix_k5_accepted_per_forward", "accepted_per_forward_by_step.png"),
        ("exact_match_frac", "exact_match_by_step.png"),
    ):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for pop in ("input_identical", "input_changed"):
            series = summary["per_step"].get(pop, {})
            xs = sorted(int(s) for s in series)
            ys = [series[s].get(metric) if isinstance(series, dict) and s in series else series[str(s)].get(metric) for s in xs]
            ax.plot(xs, ys, marker="o", label=pop)
        ax.set_xlabel("simulation step")
        ax.set_ylabel(metric)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=130)
        plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--donor", type=Path, required=True, help="JSONL log of the donor/baseline branch")
    p.add_argument("--receiver", type=Path, required=True, help="JSONL log of the intervention branch")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tokenizer", default=None, help="HF tokenizer id; default whitespace tokens")
    p.add_argument("--ks", default="3,5,8", help="chain lengths to simulate")
    p.add_argument("--policies", default="prefix,ngram")
    p.add_argument("--threshold", type=float, default=3.0, help="go/pivot threshold on accepted drafts per forward")
    p.add_argument("--plot", action="store_true")
    a = p.parse_args(argv)
    ks = [int(x) for x in a.ks.split(",") if x]
    policies = [x.strip() for x in a.policies.split(",") if x.strip()]
    summary = analyze(a.donor, a.receiver, a.out, a.tokenizer, ks, policies)
    print_decision(summary, a.threshold)
    if a.plot:
        maybe_plot(a.out, summary)
    print(f"wrote {a.out / 'pairs.csv'} and {a.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
