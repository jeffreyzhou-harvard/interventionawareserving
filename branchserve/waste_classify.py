#!/usr/bin/env python3
"""Classify every prompt token of a w250 run by what happened to it (32-token blocks, per GPU shard).

Categories per block occurrence:
  hit       served from the server's prefix cache (SGLang cached_tokens, rounded down to whole blocks)
  own_miss  recomputed although this branch had the block earlier (an earlier step, or an earlier call)
  cross     recomputed although another branch on this GPU already had it (same or earlier step)
  new       first time the block appears on this GPU: even a perfect shared cache must compute it once
  memo      (optimized run only) the call was answered by the proxy memo, so it never reached the server

  seq      the sequential baseline (job 63508559), from kv_sim.py's chains.pkl and analysis_full/calls.csv.
           Same logic as the first version of this analysis (2026-12-01), which the explainer page's Figure M2b uses.
  fullsys  the optimized run (job 64557587): chains from s*/sys/server_requests/*.log (prompt token ids and the
           server's cached_tokens), memo labels and dispatch times from the proxy records s*/sys/calls/*.jsonl.
           Calls are taken in the order the proxy sent them upstream (m_up_send). A memo 'hit'/'wait' call is
           counted as memo; its blocks (the leader's) still count as this branch's history.

    python waste_classify.py seq --analysis <w250_full_seq>/analysis_full --out waste_seq.json
    python waste_classify.py fullsys --run <w250_fullsys> --out waste_fullsys.json
"""
import argparse
import collections
import csv
import glob
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kv_sim import RID, chain  # noqa: E402

L = 8          # bytes per block hash in a chain
BLK = 32       # tokens per block
CATS = ["memo", "hit", "own_miss", "cross", "new"]


def report(res, out, extra=None):
    o = {"by_shard_step": {}, "by_step": {}, "total": {}}
    tot = collections.Counter()
    for (sh, s), c in sorted(res.items()):
        o["by_shard_step"].setdefault(sh, {})[s] = dict(c)
        tot.update(c)
    for s in sorted({s for _, s in res}):
        c = collections.Counter()
        for (sh, s2), v in res.items():
            if s2 == s:
                c.update(v)
        o["by_step"][s] = dict(c)
        t = sum(c.values())
        print(s, t, {k: round(100 * c[k] / t, 1) for k in CATS if k in c})
    o["total"] = dict(tot)
    T = sum(tot.values())
    print("total", T, {k: (v, round(100 * v / T, 1)) for k, v in tot.items()})
    if extra:
        o.update(extra)
    json.dump(o, open(out, "w"), indent=1)


def run_seq(a):
    A = a.analysis.rstrip("/") + "/"
    chains = pickle.load(open(A + "chains.pkl", "rb"))["calls"]
    cached, order = {}, {}
    for r in csv.DictReader(open(A + "calls.csv")):
        k = (r["branch"], int(r["step"]), int(r["agent"]), int(r["call"]))
        cached[k] = int(r["cached_tokens"])
        order[k] = float(r["received_ts"])
    res = collections.defaultdict(collections.Counter)
    for shard in ["s0", "s1", "s2", "s3"]:
        calls = [(k, v) for k, v in chains.items() if v["shard"] == shard]
        calls.sort(key=lambda kv: order.get(kv[0], 0))
        seen_by_step = collections.defaultdict(lambda: collections.defaultdict(set))
        for (b, s, ag, c), v in calls:
            ch = v["chain"]
            for i in range(0, len(ch), L):
                seen_by_step[s][ch[i:i + L]].add(b)
        branch_rank = {}
        for (b, s, ag, c), v in calls:
            branch_rank.setdefault(b, len(branch_rank))
        first_owner = {}
        for s in sorted(seen_by_step):
            for h, bs in seen_by_step[s].items():
                if h not in first_owner:
                    first_owner[h] = (s, min(bs, key=lambda x: branch_rank[x]))
        own = collections.defaultdict(set)
        for (b, s, ag, c), v in sorted(calls, key=lambda kv: (kv[0][1], branch_rank[kv[0][0]], order.get(kv[0], 0))):
            ch = v["chain"]
            hs = [ch[i:i + L] for i in range(0, len(ch), L)]
            hitb = cached.get((b, s, ag, c), 0) // BLK
            for j, h in enumerate(hs):
                if j < hitb:
                    cat = "hit"
                elif h in own[b]:
                    cat = "own_miss"
                elif first_owner[h] != (s, b):
                    cat = "cross"
                else:
                    cat = "new"
                res[(shard, s)][cat] += BLK
            own[b].update(hs)
    report(res, a.out, {"run": "seq", "analysis": a.analysis})


def proxy_records(path):
    """Yield the proxy's call records without parsing the (large) request/response bodies."""
    for line in open(path):
        i = line.find('"request":')
        head = line[:i].rstrip().rstrip(",") + "}" if i > 0 else line
        try:
            yield json.loads(head)
        except ValueError:
            continue


def run_fullsys(a):
    res = collections.defaultdict(collections.Counter)
    stats = collections.Counter()
    shards = sorted(glob.glob(os.path.join(a.run, "s[0-9]")))
    for sd in shards:
        shard = os.path.basename(sd)
        t0 = time.time()
        srv = {}  # rid -> (chain bytes, cached tokens); the last record wins (a retried rid has a suffix)
        for f in sorted(glob.glob(os.path.join(sd, "sys", "server_requests", "*.log"))):
            for line in open(f):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                rp = d.get("request_parameters")
                if isinstance(rp, str):
                    rp = json.loads(rp)
                rid = d.get("id") or (rp or {}).get("rid") or ""
                m = RID.match(rid)
                if not m:
                    continue
                ids = (rp or {}).get("input_ids") or []
                key = (m["branch"], int(m["step"]), int(m["agent"]), int(m["call"]))
                srv[key] = (chain(ids, BLK).tobytes(), d.get("cached_tokens") or 0)
        t1 = time.time()
        recs = []
        for f in sorted(glob.glob(os.path.join(sd, "sys", "calls", "*.jsonl"))):
            for r in proxy_records(f):
                if r.get("kind") != "call" or r.get("status") != 200:
                    continue
                key = (r["branch"], int(r["step"]), int(r["agent"]), int(r["call"]))
                t = r.get("m_up_send") or r.get("m_released") or r.get("m_in") or 0
                recs.append((t, r.get("rid") or "", key, r.get("memo"), r.get("memo_of"),
                             (r.get("usage") or {}).get("prompt_tokens") or 0))
        recs.sort()
        rid2key = {rid: key for _, rid, key, *_ in recs}
        print(shard, "server records", len(srv), "proxy records", len(recs),
              "parse", round(t1 - t0), "+", round(time.time() - t1), "s", file=sys.stderr, flush=True)
        own = collections.defaultdict(set)
        seen = set()
        for t, rid, key, memo, memo_of, ptok in recs:
            b, s = key[0], key[1]
            if memo in ("hit", "wait"):
                res[(shard, s)]["memo"] += ptok // BLK * BLK
                stats["memo_calls"] += 1
                lead = srv.get(rid2key.get(memo_of))
                if lead is None:
                    stats["memo_leader_chain_missing"] += 1
                else:
                    ch = lead[0]
                    own[b].update(ch[i:i + L] for i in range(0, len(ch), L))
                continue
            v = srv.get(key)
            if v is None:
                stats["server_chain_missing"] += 1
                continue
            stats["server_calls"] += 1
            ch, cached = v
            hs = [ch[i:i + L] for i in range(0, len(ch), L)]
            hitb = cached // BLK
            for j, h in enumerate(hs):
                if j < hitb:
                    cat = "hit"
                elif h in own[b]:
                    cat = "own_miss"
                elif h in seen:
                    cat = "cross"
                else:
                    cat = "new"
                res[(shard, s)][cat] += BLK
            own[b].update(hs)
            seen.update(hs)
    print(dict(stats), file=sys.stderr)
    report(res, a.out, {"run": "fullsys", "run_dir": a.run, "stats": dict(stats)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("seq")
    q.add_argument("--analysis", required=True)
    q.add_argument("--out", required=True)
    q = sub.add_parser("fullsys")
    q.add_argument("--run", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args()
    {"seq": run_seq, "fullsys": run_fullsys}[a.mode](a)
