"""Per-step overlap between every pair of simulation branches: prompts and outputs.

Quantifies the proposal's claim that intervention branches produce overlapping work, step by
step after the fork, and gives the pairwise matrix a clustering of branches can be read from.

Two record sources:

  toy    the toy feed world (iaserve.sim), ``branch_<i>.jsonl`` GenRecord logs of one run;
  oasis  Michelle's OASIS harness, ``<arm>.r<rep>.<branch>.jsonl.gz`` call records written by
         bench/oasis_steptime/proxy.py (full request and response per call).

For every step and every ordered pair donor -> receiver, over the agents present in both:

  prompt_identical        fraction of agent-calls whose rendered prompt tokens are identical
  prompt_lcp_frac         token-weighted shared prefix of the same agent's prompt in the other
                          branch, as a fraction of the receiver prompt (what the donor's KV could
                          serve)
  prompt_best_cross_frac  best shared prefix against any donor prompt at this step or earlier
  prompt_best_within_frac the same against the receiver branch's own other prompts (what its own
                          prefix cache already has): the cross-branch gain is the excess over this
  output_identical        fraction of identical outputs
  output_lcp_frac         token-weighted shared output prefix
  ngram3_overlap          receiver trigrams after the first divergence also in the donor's tail
  prefix_k5 / ngram_k5    accepted drafts per target forward and forward reduction when the donor's
                          output is replayed as drafts for the receiver (iaserve.overlap.metrics)

Prompts are rendered the way the server tokenises them (chat template with tools for OASIS, the
flattened text for the toy world) with the model's HF tokenizer. OASIS outputs are the assistant
content plus the tool calls re-serialised in Qwen's ``<tool_call>`` format.

    python -m iaserve.overlap.branch_overlap toy --dir runs/modal/suite5/plain_seq \
        --names baseline,warning_label,remove_post --tokenizer Qwen/Qwen2.5-1.5B-Instruct --out OUT
    python -m iaserve.overlap.branch_overlap oasis --calls runs/modal/evict2/pilot/lru/calls \
        --arm iso_int --tokenizer Qwen/Qwen3-4B-Instruct-2507 --out OUT
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from iaserve.overlap.metrics import pair_metrics
from iaserve.overlap.schema import read_jsonl

Key = Tuple[int, int, int]  # (agent, step, call)


# ----------------------------------------------------------------------------- loading


def _tokenizer(name: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(name)


def load_toy(dir_: Path, names: Optional[Sequence[str]], tok) -> Dict[str, Dict[Key, Dict[str, Any]]]:
    files = sorted(dir_.glob("branch_*.jsonl"), key=lambda p: int(p.stem.split("_")[1]))
    if not files:
        raise SystemExit(f"no branch_*.jsonl in {dir_}")
    out: Dict[str, Dict[Key, Dict[str, Any]]] = {}
    for i, f in enumerate(files):
        name = names[i] if names and i < len(names) else f.stem
        recs = {}
        for r in read_jsonl(f):
            recs[(int(r.agent), int(r.step), 0)] = {
                "prompt": np.asarray(tok(r.prompt, add_special_tokens=False)["input_ids"], dtype=np.int32),
                "output": tok(r.output, add_special_tokens=False)["input_ids"],
            }
        out[name] = recs
    return out


def _oasis_output_text(msg: Dict[str, Any]) -> str:
    parts = [msg.get("content") or ""]
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):  # already a dict, or not JSON
            args = fn.get("arguments")
        parts.append("\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False) + "\n</tool_call>")
    return "".join(parts)


def _oasis_records(f: Path, tok) -> Dict[Key, Dict[str, Any]]:
    recs: Dict[Key, Dict[str, Any]] = {}
    with gzip.open(f, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("kind") != "call" or r.get("status") != 200 or r.get("agent") is None:
                continue
            req = r["request"]
            ids = tok.apply_chat_template(req["messages"], tools=req.get("tools"), tokenize=True, add_generation_prompt=True)
            if isinstance(ids, Mapping):  # BatchEncoding (a UserDict) when transformers returns a dict
                ids = ids["input_ids"]
            msg = ((r["response"].get("choices") or [{}])[0].get("message")) or {}
            recs[(int(r["agent"]), int(r["step"]), int(r.get("call") or 0))] = {
                "prompt": np.asarray(list(ids), dtype=np.int32),
                "output": tok(_oasis_output_text(msg), add_special_tokens=False)["input_ids"],
            }
    return recs


def load_oasis(
    calls: Path, arm: str, rep: int, tok, warmup: Optional[Path] = None
) -> Tuple[Dict[str, Dict[Key, Dict[str, Any]]], List[np.ndarray]]:
    """Branch records of one arm, plus the warm-up prompts (the pre-fork world every branch grew
    from), which belong in each branch's own-cache pool."""
    files = sorted(calls.glob(f"{arm}.r{rep}.*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no {arm}.r{rep}.*.jsonl.gz in {calls}")
    out: Dict[str, Dict[Key, Dict[str, Any]]] = {}
    for f in files:
        branch = f.name[len(f"{arm}.r{rep}.") : -len(".jsonl.gz")]
        out[branch] = _oasis_records(f, tok)
    shared = [v["prompt"] for v in _oasis_records(warmup, tok).values()] if warmup else []
    return out, shared


# ----------------------------------------------------------------------------- metrics


def lcp(a: np.ndarray, b: np.ndarray) -> int:
    m = min(len(a), len(b))
    if m == 0:
        return 0
    ne = a[:m] != b[:m]
    return int(ne.argmax()) if ne.any() else m


def best_lcp(x: np.ndarray, pool: List[np.ndarray]) -> int:
    best = 0
    for p in pool:
        if len(p) > best:  # cannot beat the best with a shorter candidate
            best = max(best, lcp(x, p))
    return best


def _mean(xs: List[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def pair_by_step(
    donor: Dict[Key, Dict[str, Any]],
    receiver: Dict[Key, Dict[str, Any]],
    ks: Sequence[int],
    shared: Sequence[np.ndarray] = (),
    rows_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[int, Dict[str, Any]]:
    steps = sorted({k[1] for k in receiver} & {k[1] for k in donor})
    donor_prompts_upto: Dict[int, List[np.ndarray]] = {}
    recv_prompts_upto: Dict[int, List[Tuple[Key, np.ndarray]]] = {}
    for s in steps:
        donor_prompts_upto[s] = list(shared) + [v["prompt"] for k, v in donor.items() if k[1] <= s]
        recv_prompts_upto[s] = [((-1, -1, i), p) for i, p in enumerate(shared)] + [
            (k, v["prompt"]) for k, v in receiver.items() if k[1] <= s
        ]
    out: Dict[int, Dict[str, Any]] = {}
    for s in steps:
        rows = []
        for key, rv in receiver.items():
            if key[1] != s or key not in donor:
                continue
            dv = donor[key]
            p_lcp = lcp(dv["prompt"], rv["prompt"])
            # the receiver's own cache: everything up to this step except this call and the same
            # agent's later calls at this step (they extend this prompt and do not exist yet)
            within_pool = [p for k, p in recv_prompts_upto[s] if not (k[:2] == key[:2] and k[2] >= key[2])]
            m = pair_metrics(dv["output"], rv["output"], ks=ks, policies=("prefix", "ngram"))
            rows.append(
                {
                    "agent": key[0],
                    "step": key[1],
                    "call": key[2],
                    "prompt_len": len(rv["prompt"]),
                    "prompt_identical": p_lcp == len(rv["prompt"]) == len(dv["prompt"]),
                    "prompt_lcp": p_lcp,
                    "prompt_best_cross": best_lcp(rv["prompt"], donor_prompts_upto[s]),
                    "prompt_best_within": best_lcp(rv["prompt"], within_pool),
                    "output_len": len(rv["output"]),
                    "output_identical": bool(m["exact_match"]),
                    "output_lcp": int(m["lcp"]),
                    "ngram3_overlap": m["ngram3_overlap_after_div"],
                    **{k: v for k, v in m.items() if "_k" in k},
                }
            )
        if not rows:
            continue
        if rows_out is not None:
            rows_out.extend(rows)
        n = len(rows)
        ptok = sum(r["prompt_len"] for r in rows) or 1
        otok = sum(r["output_len"] for r in rows) or 1
        agg: Dict[str, Any] = {
            "n": n,
            "prompt_tokens_mean": ptok / n,
            "prompt_identical": sum(r["prompt_identical"] for r in rows) / n,
            "prompt_lcp_frac": sum(r["prompt_lcp"] for r in rows) / ptok,
            "prompt_best_cross_frac": sum(r["prompt_best_cross"] for r in rows) / ptok,
            "prompt_best_within_frac": sum(r["prompt_best_within"] for r in rows) / ptok,
            "output_tokens_mean": otok / n,
            "output_identical": sum(r["output_identical"] for r in rows) / n,
            "output_lcp_frac": sum(r["output_lcp"] for r in rows) / otok,
            "output_lcp_mean": sum(r["output_lcp"] for r in rows) / n,
            "ngram3_overlap": _mean([r["ngram3_overlap"] for r in rows]),
        }
        for k in ks:
            for pol in ("prefix", "ngram"):
                agg[f"{pol}_k{k}_accepted_per_forward"] = _mean([r[f"{pol}_k{k}_accepted_per_forward"] for r in rows])
                agg[f"{pol}_k{k}_forward_reduction"] = _mean([r[f"{pol}_k{k}_forward_reduction"] for r in rows])
        out[s] = agg
    return out


def cluster(names: List[str], dist: np.ndarray) -> Dict[str, Any]:
    """Average-linkage hierarchical clustering of a symmetric distance matrix."""
    if len(names) < 3:
        return {"note": "clustering needs at least three branches"}
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    z = linkage(squareform(dist, checks=False), method="average")
    merges = [
        {"merge": [int(a), int(b)], "distance": float(d), "size": int(c)} for a, b, d, c in z
    ]
    cut = float(np.median(dist[np.triu_indices(len(names), 1)]))
    flat = fcluster(z, t=cut, criterion="distance")
    return {
        "linkage_average": merges,
        "leaf_order_note": "indices >= n are merged clusters in order of creation",
        "flat_clusters_at_median_distance": {names[i]: int(flat[i]) for i in range(len(names))},
        "cut": cut,
    }


# ----------------------------------------------------------------------------- report


METRICS = [
    ("prompt_identical", "prompt identical"),
    ("prompt_lcp_frac", "prompt shared prefix (same agent)"),
    ("prompt_best_cross_frac", "best prefix vs other branch"),
    ("prompt_best_within_frac", "best prefix vs own branch"),
    ("output_identical", "output identical"),
    ("output_lcp_frac", "output shared prefix"),
    ("ngram3_overlap", "trigram overlap after divergence"),
    ("prefix_k5_accepted_per_forward", "prefix drafts accepted / forward (k=5)"),
    ("ngram_k5_accepted_per_forward", "n-gram drafts accepted / forward (k=5)"),
    ("ngram_k5_forward_reduction", "n-gram forward reduction (k=5)"),
]


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def markdown(summary: Dict[str, Any]) -> str:
    lines = [f"# Branch overlap: {summary['source']}", ""]
    lines.append(f"Branches: {', '.join(summary['branches'])}. Tokenizer: {summary['tokenizer']}. "
                 f"Pairs are donor -> receiver; prompt fractions are token-weighted.")
    lines.append("")
    pairs = list(summary["pairs"].keys())
    steps = sorted({int(s) for p in pairs for s in summary["pairs"][p] if s.isdigit()})
    for key, label in METRICS:
        lines.append(f"## {label}")
        lines.append("")
        lines.append("| step | " + " | ".join(pairs) + " |")
        lines.append("|---|" + "---|" * len(pairs))
        for s in steps:
            row = [_fmt(summary["pairs"][p].get(str(s), {}).get(key)) for p in pairs]
            n = next((summary["pairs"][p].get(str(s), {}).get("n") for p in pairs if str(s) in summary["pairs"][p]), "")
            lines.append(f"| {s} (n={n}) | " + " | ".join(row) + " |")
        lines.append("")
    lines.append("## Step at which each agent's prompt first differs from the donor's (count of agents)")
    lines.append("")
    for p in pairs:
        lines.append(f"- {p}: {json.dumps(summary['pairs'][p].get('first_prompt_divergence_step_hist'))}")
    lines.append("")
    if "clustering" in summary:
        lines.append("## Clustering (average linkage on 1 - prompt shared prefix, all steps)")
        lines.append("")
        lines.append("```")
        lines.append(json.dumps(summary["clustering"], indent=1))
        lines.append("```")
    return "\n".join(lines)


def run(
    branches: Dict[str, Dict[Key, Dict[str, Any]]],
    ks: Sequence[int],
    source: str,
    tok_name: str,
    shared: Sequence[np.ndarray] = (),
) -> Dict[str, Any]:
    names = list(branches.keys())
    summary: Dict[str, Any] = {"source": source, "tokenizer": tok_name, "branches": names, "ks": list(ks),
                               "shared_prefork_prompts": len(shared), "pairs": {}}
    sym: Dict[Tuple[str, str], float] = {}
    summary["rows"] = {}
    for a, b in itertools.permutations(names, 2):
        rows: List[Dict[str, Any]] = []
        per_step = pair_by_step(branches[a], branches[b], ks, shared, rows)
        summary["pairs"][f"{a}->{b}"] = {str(s): v for s, v in per_step.items()}
        summary["rows"][f"{a}->{b}"] = rows
        # when does each agent's prompt first differ from the donor's?
        first: Dict[int, Optional[int]] = {}
        for r in sorted(rows, key=lambda r: (r["agent"], r["step"], r["call"])):
            if r["agent"] not in first:
                first[r["agent"]] = None
            if first[r["agent"]] is None and not r["prompt_identical"]:
                first[r["agent"]] = r["step"]
        hist: Dict[str, int] = defaultdict(int)
        for v in first.values():
            hist["never" if v is None else str(v)] += 1
        summary["pairs"][f"{a}->{b}"]["first_prompt_divergence_step_hist"] = dict(hist)
        tot = sum(v["n"] for v in per_step.values()) or 1
        sym[(a, b)] = sum(v["prompt_lcp_frac"] * v["n"] for v in per_step.values()) / tot
    if len(names) >= 3:
        dist = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                if i != j:
                    dist[i, j] = 1.0 - 0.5 * (sym[(a, b)] + sym[(b, a)])
        summary["distance_prompt_lcp"] = {"names": names, "matrix": dist.tolist()}
        summary["clustering"] = cluster(names, dist)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="source", required=True)
    t = sub.add_parser("toy")
    t.add_argument("--dir", type=Path, required=True)
    t.add_argument("--names", default=None, help="branch names in index order")
    o = sub.add_parser("oasis")
    o.add_argument("--calls", type=Path, required=True)
    o.add_argument("--arm", default="iso_int")
    o.add_argument("--rep", type=int, default=0)
    o.add_argument("--warmup", type=Path, default=None, help="warmup.*.jsonl.gz: pre-fork prompts, added to every branch's own-cache pool")
    for sp in (t, o):
        sp.add_argument("--tokenizer", required=True)
        sp.add_argument("--ks", default="5")
        sp.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    ks = [int(x) for x in a.ks.split(",")]
    tok = _tokenizer(a.tokenizer)
    shared: List[np.ndarray] = []
    if a.source == "toy":
        branches = load_toy(a.dir, a.names.split(",") if a.names else None, tok)
        source = str(a.dir)
    else:
        branches, shared = load_oasis(a.calls, a.arm, a.rep, tok, a.warmup)
        source = f"{a.calls} {a.arm}.r{a.rep}" + (f" (+{len(shared)} warm-up prompts)" if shared else "")
    summary = run(branches, ks, source, a.tokenizer, shared)
    a.out.mkdir(parents=True, exist_ok=True)
    import csv

    rows_by_pair = summary.pop("rows")
    for pair, rows in rows_by_pair.items():
        if rows:
            with (a.out / f"pairs_{pair.replace('->', '_to_')}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (a.out / "summary.md").write_text(markdown(summary))
    print(markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
