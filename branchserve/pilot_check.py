#!/usr/bin/env python3
"""Analyse the branch-scheduler validation pilot (make_w250_pilot.py, job 63714890) against its predictions
(Table 4, Fig. 5b, Appendix Table 14).

Per item (seq, all_fcfs, all_agent):
  item_s       wall time of the whole item (phases.jsonl), client start-up included
  llm_span_s   time spent in LLM steps: seq = sum over branches of each branch's first-LLM-step start to last end;
               concurrent items = first LLM step start to last end over all branches (start-up excluded alike)
  hit_pct      cached / prompt tokens over the item's calls (proxy records; SGLang's cached_tokens)
  per-step hit, retractions (server request export), dispatch hold (agent item)
and the ratios to seq, next to the predicted ratios in plan["_predictions"].
Determinism check: every call's prompt block-hash chain (kv_sim.chain of the server's input ids) against the A100
trace (chains.pkl from job 63508559) for the same (branch, step, agent, call), and across the three items.

  python branchserve/pilot_check.py --run <run dir> --chains chains.pkl --out pilot_check.json
"""
import argparse
import glob
import json
import os
import pickle
import sys
from array import array
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kv_sim as KV  # noqa: E402

ITEMS = ("seq", "all_fcfs", "all_agent")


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
    ap.add_argument("--run", required=True)
    ap.add_argument("--chains", help="A100 trace (kv_sim.py extract) for the prompt-identity check")
    ap.add_argument("--block", default="lru")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bdir = os.path.join(a.run, a.block)
    plan = json.load(open(os.path.join(a.run, "plan.json")))
    out = {"run": a.run, "predictions": plan.get("_predictions"), "items": {}}

    phases = list(jsonl(os.path.join(a.run, "phases.jsonl")))
    item_wall = {}
    for r in phases:
        if r.get("do") in ("rounds", "adaptive") and r.get("name") in ITEMS:
            item_wall[r["name"]] = {"item_s": r["m_end"] - r["m_start"], "ok": r.get("ok"),
                                    "stopped": r.get("stopped"), "client_ready_s": r.get("client_ready_s")}

    # LLM-step spans from the clients' per-step records
    steps = defaultdict(list)  # item -> [(branch, m_start, m_end)]
    for f in glob.glob(os.path.join(bdir, "steps", "*.jsonl")):
        for r in jsonl(f):
            if r.get("arm") in ITEMS and r.get("n_llm", 0) > 0:
                steps[r["arm"]].append((r["branch"], r["m_start"], r["m_end"]))
    span = {}
    for it, rows in steps.items():
        if it == "seq":
            by = defaultdict(list)
            for b, s, e in rows:
                by[b].append((s, e))
            span[it] = sum(max(e for _, e in v) - min(s for s, _ in v) for v in by.values())
        else:
            span[it] = max(e for _, _, e in rows) - min(s for _, s, _ in rows)

    # proxy call records: hit rate per item and per step, dispatch hold
    hit = defaultdict(lambda: [0, 0])
    hit_step = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    hold = defaultdict(list)
    ncalls = defaultdict(int)
    bad_status = defaultdict(int)
    for f in glob.glob(os.path.join(bdir, "calls", "*.jsonl")):
        for r in jsonl(f):
            it = r.get("arm")
            if it not in ITEMS or r.get("kind") != "call":
                continue
            ncalls[it] += 1
            if r.get("status") != 200:
                bad_status[it] += 1
                continue
            u = r.get("usage") or {}
            p = u.get("prompt_tokens") or 0
            c = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            hit[it][0] += c
            hit[it][1] += p
            hit_step[it][r["step"]][0] += c
            hit_step[it][r["step"]][1] += p
            if r.get("hold_s") is not None:
                hold[it].append(r["hold_s"])

    # server export: retractions, input ids for the identity check
    retract = defaultdict(int)
    chains = defaultdict(dict)  # (branch, step, agent, call) -> {item: chain bytes}
    for f in glob.glob(os.path.join(bdir, "server_requests", "*.log")):
        for d in jsonl(f):
            rp = d.get("request_parameters")
            if isinstance(rp, str):
                try:
                    rp = json.loads(rp)
                except ValueError:
                    rp = {}
            rid = d.get("id") or (rp or {}).get("rid") or ""
            m = KV.RID.match(rid)
            if not m or m["arm"] not in ITEMS:
                continue
            retract[m["arm"]] += d.get("total_retractions") or 0
            ids = (rp or {}).get("input_ids")
            if ids:
                key = (m["branch"], int(m["step"]), int(m["agent"]), int(m["call"]))
                chains[key][m["arm"]] = KV.chain(ids).tobytes()

    for it in ITEMS:
        h = hit.get(it, [0, 0])
        hs = hold.get(it, [])
        out["items"][it] = {**item_wall.get(it, {}), "llm_span_s": span.get(it), "calls": ncalls.get(it, 0),
                            "non_200": bad_status.get(it, 0),
                            "hit_pct": round(100 * h[0] / h[1], 2) if h[1] else None,
                            "per_step_hit_pct": {s: round(100 * c / p, 2) for s, (c, p) in
                                                 sorted(hit_step.get(it, {}).items()) if p},
                            "retractions": retract.get(it, 0),
                            "hold_s_max": max(hs) if hs else None,
                            "hold_s_mean": sum(hs) / len(hs) if hs else None}
    seq = out["items"]["seq"]
    for it in ITEMS:
        r = out["items"][it]
        for k in ("item_s", "llm_span_s"):
            if r.get(k) and seq.get(k):
                r[f"{k}_vs_seq"] = round(r[k] / seq[k], 4)

    # identity across items, and against the A100 trace
    ident = {"keys": len(chains), "all_three_present": 0, "same_across_items": 0}
    for v in chains.values():
        if len(v) == 3:
            ident["all_three_present"] += 1
            ident["same_across_items"] += len(set(v.values())) == 1
    if a.chains and chains:
        ref = pickle.load(open(a.chains, "rb"))["calls"]
        for it in ITEMS:
            n = same = missing = 0
            for k, v in chains.items():
                if it not in v:
                    continue
                n += 1
                if k not in ref:
                    missing += 1
                elif ref[k]["chain"] == v[it]:
                    same += 1
            ident[f"{it}_vs_a100"] = {"calls": n, "identical": same, "not_in_trace": missing}
    out["identity"] = ident
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({it: {k: out["items"][it].get(k) for k in ("item_s", "llm_span_s", "llm_span_s_vs_seq",
                                                                 "hit_pct", "retractions", "calls")}
                      for it in ITEMS}, indent=1))
    print(json.dumps(ident))


if __name__ == "__main__":
    main()
