"""Stage 1 screen: predicted vs measured speed-up of B40, B20K, B40K against B20 from the same campaign.

Pass/fail rule, fixed 2026-12-12 before the runs (Michelle's brief):
  For each arm (decentral_nodefense, central_nodefense) W = wall seconds from step 1's start to step N's end
  (steps.jsonl). ratio = mean(W of B20 jobs) / mean(W of the setup's jobs). spread = the larger relative range
  (max - min) / mean over the B20 jobs and over the setup's jobs. A speed-up counts only if ratio - 1 > spread
  on that arm; a setup "passes" if it counts on both arms, or on one with the other not slower than 1 - spread.
  The whole-job wall (the longer run, decentral) is also shown, as it sets A100-hours.

Usage: python screen_compare.py <dir with one <campaign>_<setup>_<jobid>/ per job> [--steps 25] [--out file]
"""
import argparse
import glob
import json
import os
import re
import statistics as st

PRED = {"B20": (1.0, 1.0, "baseline"), "B40": (1.07, 1.09, "1.07-1.09x"), "B20K": (1.03, 1.05, "1.03-1.05x"),
        "B40K": (None, 1.12, "up to ~1.12x")}
ARMS = ("decentral_nodefense", "central_nodefense")


def wall(steps_file, n):
    rows = [json.loads(l) for l in open(steps_file)]
    if len(rows) < n:
        return None
    return rows[n - 1]["t_end"] - rows[0]["t_start"]


def load(root, n):
    jobs = {}
    for d in sorted(glob.glob(os.path.join(root, "*_*"))):
        m = re.search(r"_(B\d+K?)_([^_/]+)$", d.rstrip("/"))
        if not m or not os.path.isdir(d):
            continue
        setup, job = m.groups()
        rec = {"job": job, "dir": d}
        for arm in ARMS:
            f = glob.glob(os.path.join(d, f"{arm}_r*", "steps.jsonl"))
            rec[arm] = wall(f[0], n) if f else None
        sj = os.path.join(d, "summary.json")
        if os.path.exists(sj):
            s = json.load(open(sj)).get("server", {})
            rec["server"] = {"running_mean": s.get("running", {}).get("mean"), "running_p90": s.get("running", {}).get("p90"),
                             "waiting_mean": s.get("waiting", {}).get("mean"), "waiting_max": s.get("waiting", {}).get("max"),
                             "kv_mean": s.get("kv_usage", {}).get("mean"), "kv_max": s.get("kv_usage", {}).get("max"),
                             "preemptions": s.get("preemptions"), "prefix_hit": s.get("prefix_cache_hit_rate"),
                             "gen_tok_s": s.get("gen_tok_per_s")}
        meta = os.path.join(d, "meta.json")
        rec["node"] = json.load(open(meta)).get("node") if os.path.exists(meta) else None
        jobs.setdefault(setup, []).append(rec)
    return jobs


def rel_range(xs):
    return (max(xs) - min(xs)) / st.mean(xs) if len(xs) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--out")
    a = ap.parse_args()
    jobs = load(a.root, a.steps)
    L = [f"MAC optimization screen, {a.steps} steps, from {a.root}",
         "W = wall s from step 1 start to step %d end; ratio = mean B20 W / mean setup W; spread = larger relative" % a.steps,
         "range of the B20 and setup repeats. A speed-up counts only if ratio - 1 > spread (rule fixed before the runs).", ""]
    if "B20" not in jobs:
        L.append("no B20 jobs found: no comparison possible")
    for s, recs in sorted(jobs.items()):
        L.append(f"{s}: " + "; ".join(f"job {r['job']} node {r['node']} " +
                                      ", ".join(f"{arm.split('_')[0]} {r[arm]:.0f} s" if r[arm] else f"{arm.split('_')[0]} n/a"
                                                for arm in ARMS) for r in recs))
    L += ["", f"{'setup':6} {'predicted':>13} {'arm':10} {'B20 mean W':>10} {'setup mean W':>12} {'ratio':>6} {'spread':>6}  verdict"]
    verdicts = {}
    for s in ("B40", "B20K", "B40K"):
        if s not in jobs or "B20" not in jobs:
            continue
        counts = []
        for arm in ARMS:
            b = [r[arm] for r in jobs["B20"] if r[arm]]
            x = [r[arm] for r in jobs[s] if r[arm]]
            if not b or not x:
                L.append(f"{s:6} {PRED[s][2]:>13} {arm[:10]:10} missing runs"); counts.append(None); continue
            ratio = st.mean(b) / st.mean(x)
            if len(b) < 2 or len(x) < 2:   # no spread without two repeats on both sides: never counts
                L.append(f"{s:6} {PRED[s][2]:>13} {arm[:10]:10} {st.mean(b):10.0f} {st.mean(x):12.0f} {ratio:6.3f}    n/a  "
                         f"needs 2 repeats (B20 {len(b)}, {s} {len(x)})")
                counts.append(None); continue
            spread = max(rel_range(b), rel_range(x))
            ok = ratio - 1 > spread
            counts.append((ok, ratio, spread))
            L.append(f"{s:6} {PRED[s][2]:>13} {arm[:10]:10} {st.mean(b):10.0f} {st.mean(x):12.0f} {ratio:6.3f} {spread:6.3f}  "
                     + ("speed-up counts" if ok else "within spread"))
        good = [c for c in counts if c]
        passed = good and (all(c[0] for c in good) or
                           (any(c[0] for c in good) and all(c[0] or c[1] >= 1 - c[2] for c in good)))
        verdicts[s] = bool(passed)
        L.append(f"{s:6} {'':>13} {'overall':10} {'PASS' if passed else 'no counted speed-up'}")
    L += ["", "Server load per job (summary.json 'server'; running/waiting = requests in vLLM, kv = KV pool fraction used):"]
    for s, recs in sorted(jobs.items()):
        for r in recs:
            v = r.get("server")
            if v:
                L.append(f"  {s:5} {r['job']}: running mean {v['running_mean']} p90 {v['running_p90']}, waiting mean "
                         f"{v['waiting_mean']} max {v['waiting_max']}, KV mean {v['kv_mean']} max {v['kv_max']}, "
                         f"preemptions {v['preemptions']}, prefix hit {v['prefix_hit']}, gen tok/s {v['gen_tok_s']}")
    text = "\n".join(L)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
        json.dump({"verdicts": verdicts, "jobs": jobs}, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
