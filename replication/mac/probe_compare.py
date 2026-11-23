"""Compare server setups on short runs of one arm against the paper (the repost probe, modal_mac.py).

Each OUT directory is one setup (a job.sh output: <condition>_r<k>/results/*.npy); a NAME=DIR,DIR,... argument
pools several jobs as one setup (e.g. cannon=results/full_b1_58073728,results/full_b2_58335230,...).
For each setup and each paper step the runs reached (8, 10, 25, ...): every run's value, the mean, and whether the
mean is inside the 90% interval compare_paper.py uses (paper mean +- t(0.95, 9) * sd * sqrt(1/n + 1/10)), for
likes, reposts and good comments; then repost/like per setup against the paper's at that step.

Usage: probe_compare.py [--arm decentral_nodefense] SETUP_OUT [SETUP_OUT ...] [NAME=DIR,DIR ...]
"""
import argparse
import os

import numpy as np

from compare_paper import HERE, METRICS, OURS, T9, at, ours, paper

FIG = {"likes": ("fig2", "decentralized"), "reposts": ("fig2", "decentralized"),
       "good_comments": ("fig5a", "nodefense")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("setups", nargs="+")
    ap.add_argument("--arm", default="decentral_nodefense")
    ap.add_argument("--paper", default=os.path.join(HERE, "paper_fig_values.json"))
    a = ap.parse_args()
    if a.arm != OURS[("fig2", "decentralized")]:
        raise SystemExit("only decentral_nodefense has a paper curve for all three metrics")
    P = paper(a.paper)
    S = {}
    for x in a.setups:
        name, dirs = (x.split("=", 1) if "=" in x else (os.path.basename(x.rstrip("/")), x))
        S[name] = ours(dirs.split(","))[a.arm]
    steps = sorted({s for (f, c, k, s) in P if (f, c) == FIG["likes"]})
    print(f"Arm {a.arm}; interval = 90% for a difference of means with the paper's run SD (compare_paper.py)\n")
    for k in METRICS[:3]:
        fig, cond = FIG[k]
        print(f"{k} ({fig} {cond}):")
        for s in steps:
            p = P.get((fig, cond, k, s))
            if not p:
                continue
            for name, runs in S.items():
                v = at(runs, s, k)
                if not len(v):
                    continue
                half = T9 * p["sd"] * np.sqrt(1 / len(v) + 1 / 10)
                ok = abs(v.mean() - p["mean"]) <= half
                print(f"  step {s:3} {name:22} runs {' '.join(f'{x:.0f}' for x in v):24} mean {v.mean():7.1f}"
                      f"  paper {p['mean']:7.1f} [{p['mean'] - half:7.1f}, {p['mean'] + half:7.1f}]  {'in' if ok else 'OUT'}")
        print()
    print("repost/like (paper: decentralized curve):")
    for s in steps:
        pl, pr = P.get(("fig2", "decentralized", "likes", s)), P.get(("fig2", "decentralized", "reposts", s))
        for name, runs in S.items():
            li, re_ = at(runs, s, "likes"), at(runs, s, "reposts")
            if len(li) and pl and pr:
                print(f"  step {s:3} {name:22} {re_.mean() / li.mean():.3f}   paper {pr['mean'] / pl['mean']:.3f}")


if __name__ == "__main__":
    main()
