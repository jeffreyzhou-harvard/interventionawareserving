#!/usr/bin/env python3
"""Fit the step-time model the scheduler evaluation uses (§5.5, Appendix C), from the sequential w250 run
(job 63508559; analyze_w250_full.py outputs).

One LLM step of one branch issues ~33 calls together; its wall time is fitted as
    dur = a + b * computed_tokens + c * cached_tokens + d * max_completion_tokens
(computed = prompt tokens the server prefilled; cached = prompt tokens served from the prefix cache, which still cost
attention reads; max completion = the step's longest generation, its decode tail). Non-negative least squares (see fit); leave-one-shard-out validation.
    python branchserve/time_model.py --calls calls.csv --steps steps.csv --out time_model.json
"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np


def load(calls, steps):
    agg = defaultdict(lambda: [0, 0, 0, 0])  # computed, cached, maxcomp, ncalls
    with open(calls) as f:
        for r in csv.DictReader(f):
            k = (r["shard"], r["branch"], int(r["step"]))
            p, c = int(r["prompt_tokens"]), int(r["cached_tokens"] or 0)
            a = agg[k]
            a[0] += p - c
            a[1] += c
            a[2] = max(a[2], int(r["completion_tokens"] or 0))
            a[3] += 1
    rows = []
    with open(steps) as f:
        for r in csv.DictReader(f):
            k = (r["shard"], r["branch"], int(r["step"]))
            if int(r["n_llm"] or 0) > 0 and k in agg:
                rows.append((r["shard"], *agg[k][:3], float(r["dur_s"])))
    return rows


def fit(rows):
    """Non-negative least squares. An unconstrained fit gives a negative intercept, which would credit schedules
    with fewer group-steps (the concurrent ones) with time they never save; a >= 0 biases against concurrency."""
    from scipy.optimize import nnls
    X = np.array([[1, r[1], r[2], r[3]] for r in rows], float)
    y = np.array([r[4] for r in rows])
    sc = X.max(0)
    coef, _ = nnls(X / sc, y)
    return coef / sc


def score(coef, rows):
    X = np.array([[1, r[1], r[2], r[3]] for r in rows], float)
    y = np.array([r[4] for r in rows])
    p = X @ coef
    return {"r2": float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "mape_pct": float(100 * np.mean(np.abs(p - y) / y)),
            "total_err_pct": float(100 * (p.sum() - y.sum()) / y.sum()), "steps": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load(a.calls, a.steps)
    coef = fit(rows)
    shards = sorted({r[0] for r in rows})
    loso = {}
    for sh in shards:
        c = fit([r for r in rows if r[0] != sh])
        loso[sh] = score(c, [r for r in rows if r[0] == sh])
    out = {"model": "dur = a + b*computed + c*cached + d*max_completion", "source": [a.calls, a.steps],
           "a": float(coef[0]), "b_computed": float(coef[1]), "c_cached": float(coef[2]), "d_maxcomp": float(coef[3]),
           "in_sample": score(coef, rows), "leave_one_shard_out": loso}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
