"""Compare our MAC runs with the paper's Figs. 2 and 5a, using the values read off their figures.

paper_fig_values.json (from digitize_paper.py) holds, per figure, metric, condition and step, the paper's mean over
10 runs and its band. Their figure script draws the band as a 90% t-interval with np.std (ddof 0) over n=10 runs
(utils/tweet_stats_visualization_metric.py:115-119), so the band half-width h gives their run-to-run SD exactly:
    sd0 = h * sqrt(10) / t(0.95, 9),   sd (ddof 1) = sd0 * sqrt(10 / 9).

Two checks, at steps 25, 50, 75, 100 (whichever our runs reached):
  1. Levels: the mean of our n runs lies in the 90% interval for the difference of two means, assuming our runs
     vary as theirs do: paper mean +- t(0.95, 9) * sd * sqrt(1/n + 1/10). One run alone is tested the same way
     (n=1), which is the prediction interval for a new run.
  2. Claims (orderings): Fig. 2 decentralized > centralized; Fig. 5a de-bunking < no defense from step 75 on.
     The gap is reported in standard errors of our difference (our SD if n >= 2, else theirs).
It also prints, from their SDs, the gap in standard errors that n runs per arm would give, to choose n.

Usage: python compare_paper.py [--paper paper_fig_values.json] [OUT ...]   (no OUT: only the sizing table)
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS = ["likes", "reposts", "good_comments", "bad_comments"]       # columns of MAC's post_stats_data .npy
OURS = {("fig2", "decentralized"): "decentral_misinfo", ("fig2", "centralized"): "central_nodefense",
        ("fig5a", "nodefense"): "decentral_nodefense", ("fig5a", "prebunking"): "decentral_prebunking",
        ("fig5a", "debunking"): "decentral_debunking"}
CLAIMS = [("fig2", "decentralized", "centralized", [100], ["likes", "reposts", "good_comments"]),
          ("fig5a", "nodefense", "debunking", [75, 100], ["good_comments"])]
STEPS = [8, 25, 50, 75, 100]
T9 = st.t.ppf(0.95, 9)


def paper(path):
    P = {}
    for r in json.load(open(path)):
        if r.get("value") is None or (r["fig"], r["condition"]) not in OURS:
            continue
        v = r["label_at_100"] or r["value"]
        lo, hi = r["band_low"], r["band_high"]
        h_sides = (v - lo, hi - v)
        h = float(np.mean(h_sides))
        asym = abs(h_sides[0] - h_sides[1]) / max(h, 1e-9)      # bands are symmetric; a big asymmetry is a misread
        sd = h * np.sqrt(10) / T9 * np.sqrt(10 / 9)
        P[(r["fig"], r["condition"], r["metric"], r["step"])] = dict(mean=v, h=h, sd=sd, asym=asym)
    return P


def ours(outs):
    by = defaultdict(list)                          # condition -> list of arrays (steps x metrics)
    for out in outs:
        for d in sorted(glob.glob(os.path.join(out, "*_r*"))):
            npy = sorted(glob.glob(os.path.join(d, "results", "post_stats_data_*.npy")))
            if npy:
                by[os.path.basename(d).rsplit("_r", 1)[0]].append(np.load(npy[-1]))
    return by


def at(runs, step, k):
    """Values at a step (row step-1) for runs that reached it."""
    return np.array([a[step - 1, METRICS.index(k)] for a in runs if a.shape[0] >= step])


def sizing(P):
    print("Gap / SE of the difference, if each arm had n runs with the paper's SDs (one-sided 95% needs > 1.65):")
    for fig, a, b, steps, ks in CLAIMS:
        for s in steps:
            for k in ks:
                pa, pb = P.get((fig, a, k, s)), P.get((fig, b, k, s))
                if not (pa and pb):
                    continue
                gap, sdd = pa["mean"] - pb["mean"], np.hypot(pa["sd"], pb["sd"])
                cells = "  ".join(f"n={n}: {gap / (sdd / np.sqrt(n)):4.1f}" for n in (2, 3, 5, 10))
                print(f"  {fig} {a} - {b} {k:13} step {s:3}: gap {gap:7.1f}, run SD {pa['sd']:.1f} / {pb['sd']:.1f}"
                      f"  ->  {cells}")


def compare(P, by):
    print("\nLevels: our mean vs the paper's, 90% interval for a difference of means (their SD):")
    rows = []
    for (fig, cond), ourc in OURS.items():
        runs = by.get(ourc, [])
        for k in METRICS[:3]:
            for s in STEPS:
                p = P.get((fig, cond, k, s))
                v = at(runs, s, k)
                if not p or not len(v):
                    continue
                n = len(v)
                half = T9 * p["sd"] * np.sqrt(1 / n + 1 / 10)
                ok = abs(v.mean() - p["mean"]) <= half
                flag = "" if p["asym"] < 0.3 else "  (paper band misread? asymmetric)"
                rows.append(ok)
                print(f"  {fig:5} {cond:13} {k:13} step {s:3}: ours {v.mean():8.1f} (n={n})  paper {p['mean']:8.1f}"
                      f"  interval [{p['mean'] - half:8.1f}, {p['mean'] + half:8.1f}]  {'in' if ok else 'OUT'}{flag}")
    if rows:
        print(f"  {sum(rows)} of {len(rows)} inside (expect about 90% if we match them)")
    print("\nClaims:")
    for fig, a, b, steps, ks in CLAIMS:
        for s in steps:
            for k in ks:
                va, vb = at(by.get(OURS[(fig, a)], []), s, k), at(by.get(OURS[(fig, b)], []), s, k)
                if not (len(va) and len(vb)):
                    continue
                pa, pb = P.get((fig, a, k, s)), P.get((fig, b, k, s))
                sa = va.std(ddof=1) if len(va) > 1 else pa["sd"]
                sb = vb.std(ddof=1) if len(vb) > 1 else pb["sd"]
                gap = va.mean() - vb.mean()
                z = gap / np.sqrt(sa ** 2 / len(va) + sb ** 2 / len(vb))
                print(f"  {fig} {a} > {b} {k:13} step {s:3}: ours {va.mean():.1f} vs {vb.mean():.1f} "
                      f"(n={len(va)},{len(vb)}), gap {gap:.1f} = {z:.1f} SE; paper gap {pa['mean'] - pb['mean']:.1f}"
                      f"  {'holds' if z > 1.65 else ('same sign, not yet clear' if gap > 0 else 'REVERSED')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="*")
    ap.add_argument("--paper", default=os.path.join(HERE, "paper_fig_values.json"))
    a = ap.parse_args()
    P = paper(a.paper)
    sizing(P)
    if a.outs:
        compare(P, ours(a.outs))
