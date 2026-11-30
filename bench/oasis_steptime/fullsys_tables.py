#!/usr/bin/env python3
"""Compact tables from the full optimized w250 run (job 64557587, w250_fullsys) for the comparison figures against
the sequential baseline (job 63508559, tables from analyze_w250_full.py).

Pure standard library (Cannon's /usr/bin/python3 has no numpy). Reads the run read-only, streams records. Writes to
--out (default <run>/analysis_fullsys/):
  calls.csv   one row per proxy call record (status 200, LLM calls only): shard, branch, step, agent, call, memo
              (leader | wait | hit | fallback), prompt/completion/cached tokens as the proxy saw them (for memo
              waits these are the leader's, i.e. the tokens the call did NOT send to the server), m_in, m_out, hold_s
  steps.csv   one row per (shard, step): lockstep release time and wall duration (phases.jsonl adaptive_segment)
  items.json  per shard: the adaptive item's wall time, ok flag, and the job's TRES-seconds if given
  python3 fullsys_tables.py [--run <dir>] [--out <dir>]
"""
import argparse, csv, glob, json, os


def jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_fullsys")
    ap.add_argument("--block", default="sys")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "analysis_fullsys")
    os.makedirs(out, exist_ok=True)
    shards = sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.run, "s[0-9]")) if os.path.isdir(d))

    cols = ["shard", "branch", "step", "agent", "call", "memo", "prompt_tokens", "completion_tokens", "cached_tokens",
            "m_in", "m_out", "hold_s"]
    with open(os.path.join(out, "calls.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in shards:
            for p in sorted(glob.glob(os.path.join(a.run, s, a.block, "calls", "*.jsonl"))):
                for r in jsonl(p):
                    if r.get("kind") != "call" or r.get("status") != 200 or r.get("arm") in ("warmup", "probe"):
                        continue
                    u = r.get("usage") or {}
                    w.writerow([s, r["branch"], r["step"], r["agent"], r["call"], r.get("memo") or "",
                                u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0,
                                (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                                r.get("m_in"), r.get("m_out"), r.get("hold_s")])

    items = {}
    with open(os.path.join(out, "steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["shard", "step", "m_release", "wall_release", "dur_s", "peak_used_tokens", "retractions"])
        for s in shards:
            for r in jsonl(os.path.join(a.run, s, "phases.jsonl")):
                if r.get("do") == "adaptive_segment":
                    for st in r.get("steps") or []:
                        w.writerow([s, st["step"], st.get("m_release"), st.get("wall_release"), st.get("s"),
                                    st.get("peak_used_tokens"), st.get("retractions")])
                elif r.get("do") == "adaptive" and r.get("m_end"):
                    items[s] = {"name": r.get("name"), "ok": r.get("ok"), "item_s": r["m_end"] - r["m_start"],
                                "wall_start": r.get("wall_start"), "wall_end": r.get("wall_end"),
                                "branches": len(r.get("sims") or [])}
    json.dump(items, open(os.path.join(out, "items.json"), "w"), indent=1)
    print(json.dumps(items))


if __name__ == "__main__":
    main()
