"""Rank branch pairs by predicted cross-branch reuse, from group_reuse.py's offline section
(Appendix D.3, Table 20).

Reads <pilot>/group_reuse.json (group_reuse.py on a run with an isolated arm and a follow graph)
and, for one block, ranks every pair of branches by the cross-branch gain: the part of each
agent's prompt that the other branch's prompt for the same agent shares beyond what the branch's
own earlier prompts already share (its own prefix cache), summed over the branch steps, as a
fraction of all prompt characters. This is an upper bound on what running the two branches
together could reuse: it assumes perfect co-scheduling and no eviction, and it measures rendered
characters, not tokens. Also prints how the ranking tracks seed distance (Spearman) and each
pair's identical-prompt share at the first branch steps (exact-cache territory).

Usage: python branchserve/rank_pairs.py <pilot dir or group_reuse.json> [--block lru] [--json OUT]
"""
import argparse
import json
import os


def spearman(xs, ys):
    """Rank correlation with average ranks for ties; None if undefined."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    if len(xs) < 3:
        return None
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return None if sxx == 0 or syy == 0 else sxy / (sxx * syy) ** 0.5


def rank(offline):
    rows = []
    for name, p in offline["pairs"].items():
        steps = sorted(p["steps"], key=int)
        gain = sum(p["steps"][s].get("gain_chars", 0) for s in steps)
        chars = sum(p["steps"][s].get("chars", 0) for s in steps)
        rows.append({
            "pair": name, "seed_dist": p.get("seed_dist"),
            "gain_frac": gain / chars if chars else 0.0, "gain_chars": gain,
            "identical_first": [p["steps"][s].get("identical") for s in steps[:3]],
            "gain_first": [p["steps"][s].get("gain") for s in steps[:3]],
        })
    rows.sort(key=lambda r: -r["gain_frac"])
    seeded = [r for r in rows if r["seed_dist"] is not None]
    rho = spearman([r["seed_dist"] for r in seeded], [r["gain_frac"] for r in seeded])
    return rows, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--block", default=None, help="block id (default: the only or first block)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    path = os.path.join(a.path, "group_reuse.json") if os.path.isdir(a.path) else a.path
    data = json.load(open(path))
    block = a.block or sorted(data)[0]
    rows, rho = rank(data[block]["offline"])
    print(f"block {block}: {len(rows)} pairs, ranked by predicted cross-branch reuse (upper bound)")
    print(f"{'pair':<12}{'seed dist':>10}{'reuse':>8}   identical prompts at +0/+1/+2   gain at +0/+1/+2")
    for r in rows:
        fmt = lambda v: "/".join("-" if x is None else f"{x:.2f}" for x in v)
        print(f"{r['pair']:<12}{str(r['seed_dist']):>10}{r['gain_frac']:>8.3f}   {fmt(r['identical_first']):<31}{fmt(r['gain_first'])}")
    print(f"Spearman(seed distance, predicted reuse) over seeded pairs: "
          f"{'n/a' if rho is None else f'{rho:+.2f}'} (negative = closer seeds share more)")
    if a.json:
        json.dump({"block": block, "pairs": rows, "spearman_seed_dist": rho}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
