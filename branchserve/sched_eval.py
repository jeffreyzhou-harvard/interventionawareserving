#!/usr/bin/env python3
"""Evaluate branch schedules on the recorded w250 trace: calibrate the cache model, then sweep policies
(§5.5, Fig. 5a, Appendix C).

Inputs (from the sequential run, job 63508559): chains.pkl (kv_sim.py extract), the step profile
(adaptive_sched.py profile) and the step-time model (time_model.py).

  calibrate  fit the cache's effective capacity C_eff (single-tier LRU, tokens) on one shard so the simulated
             sequential schedule reproduces the measured hit rate; report per-step error on every shard for
             C_eff and for the nominal models (GPU pool only; GPU pool + host tier, two-tier LRU).
  sweep      every (cache model, arrival order, policy, shard): hit rate, computed tokens, predicted makespan.

Policies (per worker = one shard's 63 branches, one server):
  seq_flush        one branch at a time, cache flushed between branches (what the recorded run did)
  seq              one branch at a time, no flush (cross-branch reuse only through what survives in cache)
  fixedK           groups of K branches run the whole horizon together, groups one after another
  adaptive_dfs/bfs split tree from adaptive_sched.plan, capacity = fill x C_eff
  adaptive_gpu     split tree planned against the GPU pool alone (fill x pool), DFS
Cache models: fit (single tier, C_eff), twotier (GPU pool + host 1.5x pool, LRU, write-through), gpu (pool only).
Arrival: 'branch' (each client's step requests arrive together, client after client: the conservative case once
>128 requests wait and SGLang falls back to FCFS) or 'agent' (agent-major).

    python branchserve/sched_eval.py calibrate --chains chains.pkl --out calib.json
    python branchserve/sched_eval.py sweep --chains chains.pkl --profile profile.json --time-model tm.json --calib calib.json --out sweep.json
"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adaptive_sched as AS  # noqa: E402
import kv_sim as K  # noqa: E402

POOL = 431283          # A100-80GB GPU KV pool of the recorded run (SGLang max_total_num_tokens)
HOST_RATIO = 1.5       # HiCache host tier of the recorded run
G = {}                 # per-process globals (forked)


def shard_calls(sh):
    calls = {k: v for k, v in G["calls"].items() if v["shard"] == sh}
    # the recorded run's order on this worker: control first, then ascending seed id
    brs = sorted({k[0] for k in calls}, key=lambda b: (b != "ctrl", int(b[1:]) if b[1:].isdigit() else 0))
    if G.get("nbr"):  # --branches N: the first N of this worker's branches (a pilot's subset)
        brs = brs[:G["nbr"]]
        calls = {k: v for k, v in calls.items() if k[0] in brs}
    steps = sorted({k[1] for k in calls})
    return calls, brs, steps


def measured(calls):
    by = {}
    for k, v in calls.items():
        a = by.setdefault(k[1], [0, 0])
        a[0] += v["cached"]
        a[1] += v["n"]
    tot = 100 * sum(a for a, _ in by.values()) / sum(b for _, b in by.values())
    return {s: 100 * a / b for s, (a, b) in sorted(by.items())}, tot


def per_step_hit(r):
    return {s: 100 * (v["gpu_hit"] + v["host_hit"]) / v["prompt"] for s, v in r["per_step"].items()}


def cache_sizes(model, c_eff):
    """'fit' | 'twotier' | 'gpu' | 'c<tokens>' (single tier of that many tokens, for the cache-size sweep) |
    't<gpu>+<host>' (two-tier LRU of those sizes, e.g. a MIG slice's pool plus its 1.5x HiCache host tier)."""
    if model.startswith("t") and "+" in model:
        g, h = model[1:].split("+")
        return int(g), int(h)
    if model.startswith("c"):
        return int(model[1:]), 0
    return {"fit": (c_eff, 0), "twotier": (POOL, POOL * HOST_RATIO), "gpu": (POOL, 0)}[model]


def calibrate(a):
    G["calls"] = pickle.load(open(a.chains, "rb"))["calls"]
    block = pickle.load(open(a.chains, "rb"))["block"]
    calls, brs, steps = shard_calls(a.fit_shard)
    ms, mt = measured(calls)
    sch = AS.fixed_k_plan(brs, steps, 1)
    lo, hi = POOL // 2, POOL * 4
    for _ in range(14):
        mid = (lo + hi) // 2
        r = K.simulate(calls, block, sch, mid, 0, "each", "lpm", "branch")
        if K.summarize(r)["hit_pct"] < mt:
            lo = mid
        else:
            hi = mid
    c_eff = (lo + hi) // 2
    out = {"fit_shard": a.fit_shard, "c_eff_tokens": c_eff, "pool_tokens": POOL, "c_eff_over_pool": c_eff / POOL,
           "host_ratio": HOST_RATIO, "shards": {}}
    for sh in sorted({v["shard"] for v in G["calls"].values()}):
        calls, brs, steps = shard_calls(sh)
        ms, mt = measured(calls)
        sch = AS.fixed_k_plan(brs, steps, 1)
        row = {"measured_hit_pct": mt, "measured_per_step": ms, "held_out": sh != a.fit_shard}
        for model in ("fit", "twotier", "gpu"):
            g, h = cache_sizes(model, c_eff)
            r = K.simulate(calls, block, sch, g, h, "each", "lpm", "branch")
            ps = per_step_hit(r)
            row[model] = {"hit_pct": K.summarize(r)["hit_pct"], "per_step": ps,
                          "step_mae_pp": sum(abs(ps[s] - ms[s]) for s in ms) / len(ms)}
        out["shards"][sh] = row
        print(sh, {m: round(row[m]["step_mae_pp"], 2) for m in ("fit", "twotier", "gpu")}, file=sys.stderr, flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("C_eff", c_eff, round(c_eff / POOL, 3), file=sys.stderr)


def schedule(pol, brs, steps, prof, c_eff, fill, model="fit"):
    if pol in ("seq_flush", "seq"):
        return AS.fixed_k_plan(brs, steps, 1)
    if pol.startswith("fixed"):
        return AS.fixed_k_plan(brs, steps, int(pol[5:]))
    if pol.startswith("adaptive"):
        how = "bfs" if pol.endswith("bfs") else "dfs"
        base = cache_sizes(model, c_eff)[0] if model.startswith(("c", "t")) else c_eff
        cap = fill * (POOL if pol.endswith("gpu") else base)
        if "@" in pol:  # adaptive_dfs@1.5: capacity multiplier for the sensitivity sweep
            cap = fill * base * float(pol.split("@")[1])
        return AS.plan(prof, brs, POOL, how=how, capacity_tokens=cap)
    raise ValueError(pol)


def task(t):
    model, arrival, pol, sh = t
    calls, brs, steps = shard_calls(sh)
    sch = schedule(pol, brs, steps, G["prof"], G["c_eff"], G["fill"], model)
    AS.check(sch, brs, steps)
    g, h = cache_sizes(model, G["c_eff"])
    t0 = time.time()
    r = K.simulate(calls, G["block"], sch, g, h, "each" if pol == "seq_flush" else "start", "lpm", arrival)
    sm = K.summarize(r)
    tot = r["total"]
    res = {"cache": model, "arrival": arrival, "policy": pol, "shard": sh, **sm,
           "prompt_tokens": tot["prompt"], "makespan_s": K.makespan(r, G["tm"]),
           "group_steps": sum(len(s["steps"]) for s in r["segments"]),
           "sizes": sch.get("sizes"), "max_group": max(len(s["branches"]) for s in sch["segments"]),
           "per_step": per_step_hit(r),
           "segments": [{k: s[k] for k in ("k", "start", "n", "depth", "prompt", "computed")} for s in r["segments"]],
           "sim_s": round(time.time() - t0, 1)}
    print(model, arrival, pol, sh, sm["hit_pct"], round(res["makespan_s"] / 3600, 2), "h", res["sim_s"], "s",
          file=sys.stderr, flush=True)
    return res


def sweep(a):
    D = pickle.load(open(a.chains, "rb"))
    G.update(calls=D["calls"], block=D["block"], prof=AS.load_profile(a.profile), tm=json.load(open(a.time_model)),
             c_eff=json.load(open(a.calib))["c_eff_tokens"], fill=a.fill, nbr=a.branches)
    shards = a.shards.split(",")
    tasks = [(m, ar, p, sh) for m in a.caches.split(",") for ar in a.arrivals.split(",")
             for p in a.policies.split(",") for sh in shards]
    tasks += [("fit", "branch", f"adaptive_dfs@{x}", sh) for x in a.cap_sweep.split(",") if x for sh in shards]
    with Pool(a.procs) as pool:
        rows = pool.map(task, tasks, chunksize=1)
    json.dump({"c_eff_tokens": G["c_eff"], "pool_tokens": POOL, "fill": a.fill, "time_model": G["tm"], "branches": a.branches,
               "profile": a.profile, "rows": rows}, open(a.out, "w"), default=str)
    print("wrote", a.out, len(rows), file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--chains", required=True)
    c.add_argument("--fit-shard", default="s0")
    c.add_argument("--out", required=True)
    s = sub.add_parser("sweep")
    s.add_argument("--chains", required=True)
    s.add_argument("--profile", required=True)
    s.add_argument("--time-model", required=True)
    s.add_argument("--calib", required=True)
    s.add_argument("--fill", type=float, default=0.9)
    s.add_argument("--shards", default="s0,s1,s2,s3")
    s.add_argument("--caches", default="fit,twotier,gpu")
    s.add_argument("--arrivals", default="branch,agent")
    s.add_argument("--policies", default="seq_flush,seq,fixed2,fixed4,fixed8,fixed16,fixed32,fixed63,"
                                         "adaptive_dfs,adaptive_bfs,adaptive_gpu")
    s.add_argument("--cap-sweep", default="0.25,0.5,0.75,1.25,1.5,2,3")
    s.add_argument("--procs", type=int, default=4)
    s.add_argument("--branches", type=int, help="use only the first N branches of each shard (pilot predictions)")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    calibrate(a) if a.cmd == "calibrate" else sweep(a)


if __name__ == "__main__":
    main()
