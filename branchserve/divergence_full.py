"""Divergence analysis on the 251-branch A100 run (job 63508559), for paper §3.5.

Same per-pair analysis as divergence_cause.py (which ran on the four-branch MIG systems test, not used
in the paper), applied to the full run's proxy records. Pairs: every branch against the control, plus
N_RAND random branch pairs (seeded). For each pair and each (agent, step) both branches run, it finds
the first differing message of the agent's first call and classifies it (current feed vs history;
rumour vs other content), checks persistence (once an agent differs, does it differ at every later
step?), and counts per step the share of active agents whose prompt differs.

Usage: python divergence_full.py <run dir> --out <json> [--n-rand 500] [--seed 0]
Reads <run dir>/s*/lru/calls/iso_int.r0.<branch>.jsonl.
"""
import argparse, collections, glob, json, os, random, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from divergence_cause import load, first_diff, classify  # noqa: E402


def pair_stats(A, B):
    keys = sorted(set(A) & set(B), key=lambda k: (k[1], k[0]))
    per_step = collections.defaultdict(lambda: [0, 0])  # step -> [differing, active]
    first = collections.Counter()
    persist = collections.Counter()
    diverged_at = {}
    for ag, s in keys:
        ma, mb = A[(ag, s)], B[(ag, s)]
        i = first_diff(ma, mb)
        per_step[s][1] += 1
        if ag in diverged_at:
            persist["still differs" if i is not None else "same again"] += 1
        if i is None:
            continue
        per_step[s][0] += 1
        if ag not in diverged_at:
            diverged_at[ag] = s
            where, kind, _ = classify(ma, mb, i)
            first[(where, kind)] += 1
    return per_step, first, persist, len(diverged_at), len({a for a, _ in keys})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-rand", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    files = {f.split(".")[-2]: f for f in glob.glob(os.path.join(a.run, "s*", "lru", "calls", "iso_int.r0.*.jsonl"))}
    print("branches", len(files), flush=True)
    data = {b: load(f) for b, f in sorted(files.items())}
    print("loaded", flush=True)
    branches = sorted(b for b in data if b != "ctrl")
    rng = random.Random(a.seed)
    rand_pairs = set()
    while len(rand_pairs) < a.n_rand:
        x, y = rng.sample(branches, 2)
        rand_pairs.add(tuple(sorted((x, y))))
    groups = {"vs_ctrl": [(b, "ctrl") for b in branches], "random": sorted(rand_pairs)}
    out = {"run": a.run, "n_branches": len(data), "seed": a.seed, "groups": {}}
    for g, pairs in groups.items():
        step_frac = collections.defaultdict(list)
        first = collections.Counter()
        persist = collections.Counter()
        ever, active = [], []
        for x, y in pairs:
            ps, fc, pe, ev, ac = pair_stats(data[x], data[y])
            for s, (d, n) in ps.items():
                if n:
                    step_frac[s].append(d / n)
            first.update(fc)
            persist.update(pe)
            ever.append(ev)
            active.append(ac)
        tot_first = sum(first.values())
        rumour = sum(n for (w, k), n in first.items() if "(rumour)" in k)
        current = sum(n for (w, k), n in first.items() if w == "current")
        out["groups"][g] = {
            "n_pairs": len(pairs),
            "differing_share_by_step": {s: {"median": round(statistics.median(v), 3),
                                            "p10": round(sorted(v)[len(v) // 10], 3),
                                            "p90": round(sorted(v)[(9 * len(v)) // 10], 3)}
                                        for s, v in sorted(step_frac.items())},
            "first_divergence_total": tot_first,
            "first_in_current_feed_share": round(current / tot_first, 4) if tot_first else None,
            "first_via_rumour_content_share": round(rumour / tot_first, 4) if tot_first else None,
            "first_divergence_cause": {f"{w} | {k}": n for (w, k), n in first.most_common()},
            "persistence": dict(persist),
            "agents_ever_differ_median": statistics.median(ever),
            "agents_active_median": statistics.median(active),
        }
        print(g, json.dumps(out["groups"][g], default=str)[:3000], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
