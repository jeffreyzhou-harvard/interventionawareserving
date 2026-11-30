"""Where does the concurrent arm stop beating the sequential one? Per block of a pilot directory
and per arm that is not the isolated one (concurrent, staggered or warm-started sequential):
cumulative wall to finish each branch step, that arm over the isolated arm, with each arm's
per-branch cache hit at that step, and the arm walls. Reads the steps records (instrument.py) and the
per-call records (proxy.py), plain or gzipped; needs no analyze.py output.

Usage: python crossover.py PILOT_DIR [--json OUT]

Sequential time through step t = the sum of both branches' step walls, in the arm whose name
starts with "iso"; for every other arm, the same sum when its branches never overlap in time
(a warm-started sequential arm; layout "sequential"), else the latest end of step t over its
branches, measured from the earliest start of its first branch step (concurrent and staggered
arms; layout "overlapping"). An arm is one name and repeat (sims `<name>.r<rep>.<branch>`); the
warm-up is not an arm.

When the container restarts mid-run (evict1, 2026-11-07: Modal re-ran the function twice during
the first block), orchestrate appends a fresh run of the same sim to the same steps and calls
files. Only the last run counts here: a new run shows as the step number going backwards.
"""
import argparse
import collections
import glob
import gzip
import json
import os


def _rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


DROPPED = collections.Counter()  # sim -> records from earlier, restarted runs (see the module docstring)


def _last_run(path):
    rows = list(_rows(path))
    start, prev = 0, None
    for i, r in enumerate(rows):
        st = r.get("step")
        if st is None:
            continue
        if prev is not None and st < prev:
            start = i
        prev = st
    if start:
        DROPPED[os.path.basename(path).split(".jsonl")[0]] += start
    return rows[start:]


def _steps(bdir):
    """sim -> step -> (start, end) for steps with LLM calls."""
    out = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(bdir, "steps", "*.jsonl*"))):
        for r in _last_run(f):
            if r.get("n_llm", 0) and r.get("m_end") is not None:
                out[r["sim"]][r["step"]] = (r["m_start"], r["m_end"])
    return out


def _hits(bdir):
    """sim -> step -> (prompt tokens, cached tokens)."""
    out = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for f in sorted(glob.glob(os.path.join(bdir, "calls", "*.jsonl*"))):
        sim = os.path.basename(f).split(".jsonl")[0]
        for r in _last_run(f):
            st = r.get("step")
            if st is None:
                continue
            u = r.get("usage") or {}
            pt = u.get("prompt_tokens") or r.get("prompt_tokens") or 0
            ct = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or r.get("cached_tokens") or 0
            out[sim][st][0] += pt
            out[sim][st][1] += ct
    return out


def block_table(bdir):
    steps, hits = _steps(bdir), _hits(bdir)
    arms = collections.defaultdict(list)  # "<name>.r<rep>" -> sims; repeats are separate arms
    for sim in steps:
        if sim.startswith("warmup."):
            continue
        arms[sim.rsplit(".", 1)[0]].append(sim)
    seq = [a for a in arms if a.startswith("iso")]
    others = [a for a in arms if not a.startswith("iso")]
    if not seq or not others:
        return None
    sa = seq[0]

    def hit(sims, st):
        parts = []
        for s in sorted(sims):
            p, c = hits[s][st]
            parts.append(round(c / p, 2) if p else None)
        return parts

    tables = {}
    for ca in others:  # every other arm (concurrent, staggered, warm sequential) against the isolated one
        # an arm over a subset of the branches (a group, docs/branch_grouping.md) is compared with
        # the isolated runs of the same branches only
        mine = {s.split(".")[-1] for s in arms[ca]}
        ref = [s for s in arms[sa] if s.split(".")[-1] in mine] or arms[sa]
        common = sorted(set.intersection(*[set(steps[s]) for s in ref + arms[ca]]))
        if not common:
            continue
        # An arm whose branches never run at the same time (a warm-started sequential arm, say) is
        # summed like the isolated one; a concurrent or staggered arm is measured as a makespan.
        rng = [(min(v[0] for v in steps[s].values()), max(v[1] for v in steps[s].values())) for s in arms[ca]]
        rng.sort()
        sequential = all(rng[i][1] <= rng[i + 1][0] for i in range(len(rng) - 1))
        k0 = min(steps[s][common[0]][0] for s in arms[ca])
        rows, cum_seq, cum_con = [], 0.0, 0.0
        for st in common:
            cum_seq += sum(steps[s][st][1] - steps[s][st][0] for s in ref)
            if sequential:
                cum_con += sum(steps[s][st][1] - steps[s][st][0] for s in arms[ca])
            else:
                cum_con = max(steps[s][st][1] for s in arms[ca]) - k0
            rows.append({"step": st, "seq_cum_s": round(cum_seq, 1), "con_cum_s": round(cum_con, 1),
                         "ratio": round(cum_con / cum_seq, 2) if cum_seq else None,
                         "hit_seq": hit(ref, st), "hit_con": hit(arms[ca], st)})
        tables[ca] = {"sequential_arm": sa, "concurrent_arm": ca, "layout": "sequential" if sequential else "overlapping",
                      "branches": sorted(s.split(".")[-1] for s in arms[ca]), "rows": rows}
    if not tables:
        return None
    first = next(iter(tables.values()))
    return {**first, "arms": tables}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    for bdir in sorted(d for d in glob.glob(os.path.join(a.pilot, "*")) if os.path.isdir(os.path.join(d, "steps"))):
        DROPPED.clear()
        t = block_table(bdir)
        if t is None:
            continue
        if DROPPED:
            t["dropped_records_from_restarted_runs"] = dict(DROPPED)
            print(f"note: block {os.path.basename(bdir)} holds earlier, restarted runs; dropped records: {dict(DROPPED)}")
        out[os.path.basename(bdir)] = t
        for ca, ta in t["arms"].items():
            print(f"== block {os.path.basename(bdir)}: {ca} ({ta['layout']}) / {ta['sequential_arm']}, branches {ta['branches']}")
            print("step | seq cum s | arm cum s | ratio | hit seq (per branch) | hit arm (per branch)")
            for r in ta["rows"]:
                ratio = "    -" if r["ratio"] is None else f"{r['ratio']:5.2f}"
                print(f"{r['step']:4d} | {r['seq_cum_s']:9.1f} | {r['con_cum_s']:9.1f} | {ratio} | "
                      f"{' / '.join(str(x) for x in r['hit_seq']):20s} | {' / '.join(str(x) for x in r['hit_con'])}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
