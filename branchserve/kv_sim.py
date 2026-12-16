#!/usr/bin/env python3
"""Trace-driven KV-cache simulator for branch schedules (sequential, fixed-K, adaptive); used for §5.5 and
Appendix C.

Replays the real prompts of a recorded run (token ids from SGLang's per-request export) through a two-tier prefix
cache, in the order a schedule would issue them, and reports the tokens served from GPU, from host and computed.
Prompts are identical under any schedule (deterministic inference, branch-keyed RNG), so the trace is valid for
every policy; only the cache state each request finds changes.

Cache model (SGLang radix cache + HiCache, write-through, LRU):
  - a prompt is a chain of fixed-size token blocks; block i's key hashes block i's tokens and block i-1's key, so
    a block can only match under its exact prefix (radix semantics). The partial tail block is always computed.
  - lookup walks the chain: blocks resident on GPU are GPU hits; then blocks resident on host are host hits
    (loaded back to GPU); the rest are computed.
  - computed and loaded blocks are inserted on GPU (LRU, capacity C_gpu); computed blocks are also written to host
    (LRU, capacity C_host) - write-through. A GPU eviction leaves the host copy.
  - requests of one step of a group arrive together; the simulator serves them agent-major (all branches' calls
    for agent a, then agent a'), the order SGLang's longest-prefix-match scheduler tends toward. In-flight KV is
    not modelled: it is approximated by planning against a fill target below the full pool.

    python branchserve/kv_sim.py extract --run <w250_full_seq> --out chains.pkl    (needs the server request export)
    python branchserve/kv_sim.py run --chains chains.pkl --profile profile.json --out sim.json
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import re
import sys
import time
from array import array
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adaptive_sched as AS  # noqa: E402

RID = re.compile(r"^(?P<arm>[^.]+)\.r(?P<rep>\d+)\.(?P<branch>[^.]+)\.s(?P<step>\d+)\.a(?P<agent>\d+)\.c(?P<call>\d+)\.")
BLOCK = 32


def chain(ids, block=BLOCK):
    b = array("i", ids).tobytes()
    out, h = array("q"), b""
    w = 4 * block
    for i in range(0, len(b) - w + 1, w):
        h = hashlib.blake2b(h + b[i:i + w], digest_size=8).digest()
        out.append(int.from_bytes(h, "little", signed=True))
    return out


def extract(run, out, block=BLOCK):
    calls = {}
    for shard_dir in sorted(glob.glob(os.path.join(run, "s[0-9]"))):
        shard = os.path.basename(shard_dir)
        t = time.time()
        for f in sorted(glob.glob(os.path.join(shard_dir, "lru", "server_requests", "*.log"))):
            for line in open(f):
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                rp = d.get("request_parameters")
                if isinstance(rp, str):
                    rp = json.loads(rp)
                m = RID.match(d.get("id") or (rp or {}).get("rid") or "")
                if not m:
                    continue
                ids = (rp or {}).get("input_ids") or []
                key = (m["branch"], int(m["step"]), int(m["agent"]), int(m["call"]))
                calls[key] = {"shard": shard, "n": len(ids), "chain": chain(ids, block).tobytes(),
                              "cached": d.get("cached_tokens") or 0,
                              "cached_host": (d.get("cached_tokens_details") or {}).get("host") or 0,
                              "completion": d.get("completion_tokens") or 0}
        print(shard, len(calls), round(time.time() - t), "s", file=sys.stderr, flush=True)
    pickle.dump({"block": block, "calls": calls}, open(out, "wb"), protocol=5)


class TwoTier:
    def __init__(self, gpu_blocks, host_blocks):
        self.cg, self.ch = gpu_blocks, host_blocks
        self.g, self.h = OrderedDict(), OrderedDict()

    def flush(self):
        self.g.clear()
        self.h.clear()

    def _put_g(self, k):
        self.g[k] = None
        self.g.move_to_end(k)
        while len(self.g) > self.cg:
            self.g.popitem(last=False)

    def _put_h(self, k):
        if self.ch <= 0:
            return
        self.h[k] = None
        self.h.move_to_end(k)
        while len(self.h) > self.ch:
            self.h.popitem(last=False)

    def match(self, ch):
        """Leading blocks resident on GPU (what SGLang's longest-prefix-match policy ranks by), no side effects."""
        i, n = 0, len(ch)
        while i < n and ch[i] in self.g:
            i += 1
        return i

    def serve(self, ch):
        """Returns (gpu_hit_blocks, host_hit_blocks, computed_blocks)."""
        g = h = 0
        n = len(ch)
        i = 0
        while i < n and ch[i] in self.g:
            self.g.move_to_end(ch[i])
            g += 1
            i += 1
        while i < n and ch[i] in self.h:
            self.h.move_to_end(ch[i])
            self._put_g(ch[i])
            h += 1
            i += 1
        for k in ch[i:]:
            self._put_g(k)
            self._put_h(k)
        # blocks matched on GPU stay most recent (touched above); loaded blocks were re-inserted
        return g, h, n - i


def requests_for(calls_by_bs, branches, step, arrival="branch"):
    """Calls of `branches` at `step` in arrival order: 'branch' (each client sends its step's calls together,
    clients one after another) or 'agent' (agent-major across branches)."""
    reqs = []
    for b in branches:
        reqs += sorted(calls_by_bs.get((b, step), []), key=lambda k: (k[2], k[3]))
    if arrival == "agent":
        pos = {b: i for i, b in enumerate(branches)}
        reqs.sort(key=lambda k: (k[2], k[3], pos[k[0]]))
    return reqs


def schedule_step(cache, reqs, chains, sizes, policy="lpm", chunk=4096, lpm_max=128, block=BLOCK):
    """Order in which SGLang admits one step's requests (all arrive together). policy 'fcfs': arrival order.
    'lpm' (SGLang's longest-prefix-match): each prefill round ranks the waiting requests by their GPU-resident
    prefix and admits from the top until the round's new (uncached) tokens reach the chunked-prefill budget; like
    SGLang, it falls back to FCFS while more than `lpm_max` requests wait. Yields request keys; the caller
    serves each before the next is chosen (so later rounds see the KV earlier ones inserted)."""
    waiting = list(reqs)
    while waiting:
        if policy != "lpm" or len(waiting) > lpm_max:
            k = waiting.pop(0)
            yield k
            continue
        m = {k: cache.match(chains[k]) for k in waiting}
        ranked = sorted(waiting, key=lambda k: -m[k])  # stable: ties keep arrival order
        budget, admit = 0, []
        for k in ranked:
            admit.append(k)
            budget += sizes[k] - block * m[k]
            if budget >= chunk:
                break
        for k in admit:
            waiting.remove(k)
            yield k


def simulate(calls, block, schedule, gpu_tokens, host_tokens, flush="start", policy="lpm", arrival="branch",
             chunk=4096, lpm_max=128):
    """flush: 'start' (once), or 'each' (before every segment: the sequential baseline flushes per branch).
    policy/arrival: the server's waiting-queue policy and the order a step's requests arrive (schedule_step)."""
    by_bs = defaultdict(list)
    for k in calls:
        by_bs[(k[0], k[1])].append(k)
    cache = TwoTier(int(gpu_tokens // block), int(host_tokens // block))
    chains = {}
    for k, c in calls.items():
        a = array("q")
        a.frombytes(c["chain"])
        chains[k] = a
    tot = defaultdict(int)
    per_step = defaultdict(lambda: defaultdict(int))
    per_seg = []
    for seg in schedule["segments"]:
        if flush == "each":
            cache.flush()
        sg = defaultdict(int)
        seg_steps = []
        for s in range(seg["start"], seg["start"] + seg["n"]):
            st = defaultdict(int)
            reqs = requests_for(by_bs, seg["branches"], s, arrival)
            sizes = {k: calls[k]["n"] for k in reqs}
            for k in schedule_step(cache, reqs, chains, sizes, policy, chunk, lpm_max, block):
                c = calls[k]
                g, h, comp = cache.serve(chains[k])
                n = c["n"]
                gt, ht = g * block, h * block
                ct = n - gt - ht
                for d in (tot, per_step[s], sg, st):
                    d["prompt"] += n
                    d["gpu_hit"] += gt
                    d["host_hit"] += ht
                    d["computed"] += ct
                    d["calls"] += 1
                    d["completion"] += c["completion"]
                    d["prompt_x_completion"] += n * c["completion"]
                st["maxcomp"] = max(st["maxcomp"], c["completion"])
            seg_steps.append({"step": s, **st})
        per_seg.append({"k": len(seg["branches"]), "start": seg["start"], "n": seg["n"], "depth": seg.get("depth", 0),
                        **sg, "steps": seg_steps})
    return {"total": dict(tot), "per_step": {s: dict(v) for s, v in sorted(per_step.items())}, "segments": per_seg}


def summarize(r):
    t = r["total"]
    return {"hit_pct": round(100 * (t["gpu_hit"] + t["host_hit"]) / t["prompt"], 2),
            "gpu_hit_pct": round(100 * t["gpu_hit"] / t["prompt"], 2),
            "host_hit_pct": round(100 * t["host_hit"] / t["prompt"], 2),
            "computed_tokens": t["computed"], "computed_pct": round(100 * t["computed"] / t["prompt"], 2),
            "segments": len(r["segments"])}


def makespan(result, tm):
    """Predicted wall time (s) of a simulated schedule under a fitted step-time model tm (time_model.py):
    each group-step costs a + b*computed + c*cached + d*max_completion, the group's tokens summed (the GPU is
    already saturated at one branch per step: SM active ~89%), one decode tail per group-step."""
    t = 0.0
    for seg in result["segments"]:
        for st in seg["steps"]:
            t += tm["a"] + tm["b_computed"] * st["computed"] + tm["c_cached"] * (st["prompt"] - st["computed"]) \
                + tm["d_maxcomp"] * st["maxcomp"]
    return t


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--run", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--block", type=int, default=BLOCK)
    r = sub.add_parser("run")
    r.add_argument("--chains", required=True)
    r.add_argument("--profile", required=True)
    r.add_argument("--pool", type=int, default=431283)
    r.add_argument("--host-ratio", type=float, default=1.5)
    r.add_argument("--fill", type=float, default=0.9)
    r.add_argument("--shards", default="s0,s1,s2,s3")
    r.add_argument("--policies", default="seq_flush,seq,fixed2,fixed4,fixed8,adaptive_dfs,adaptive_bfs,adaptive_gpu_only")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.run, a.out, a.block)
        return
    D = pickle.load(open(a.chains, "rb"))
    block, calls = D["block"], D["calls"]
    prof = AS.load_profile(a.profile)
    steps = sorted(p.step for p in prof)
    host = a.pool * a.host_ratio
    out = {"pool": a.pool, "host_ratio": a.host_ratio, "fill": a.fill, "block": block, "policies": {}}
    for shard in a.shards.split(","):
        cs = {k: v for k, v in calls.items() if v["shard"] == shard}
        # branches in the order the recorded run ran them on this worker (ctrl first, then ascending seed id)
        brs = sorted({k[0] for k in cs}, key=lambda b: (b != "ctrl", int(b[1:]) if b[1:].isdigit() else 0))
        meas = {"hit_pct": round(100 * sum(v["cached"] for v in cs.values()) / sum(v["n"] for v in cs.values()), 2),
                "host_hit_pct": round(100 * sum(v["cached_host"] for v in cs.values()) / sum(v["n"] for v in cs.values()), 2)}
        out.setdefault("measured", {})[shard] = meas
        for pol in a.policies.split(","):
            fl = "start"
            if pol == "seq_flush":
                sch, fl = AS.fixed_k_plan(brs, steps, 1), "each"
            elif pol == "seq":
                sch = AS.fixed_k_plan(brs, steps, 1)
            elif pol.startswith("fixed"):
                sch = AS.fixed_k_plan(brs, steps, int(pol[5:]))
            elif pol.startswith("adaptive"):
                hr = 0.0 if pol.endswith("gpu_only") else a.host_ratio
                sch = AS.plan(prof, brs, a.pool, a.fill, hr, 1.0, None, "bfs" if pol.endswith("bfs") else "dfs")
            else:
                raise SystemExit(pol)
            AS.check(sch, brs, steps)
            t = time.time()
            res = simulate(cs, block, sch, a.pool, host, fl)
            sm = summarize(res)
            out["policies"].setdefault(pol, {})[shard] = {**sm, "result": res,
                                                          "sizes": sch.get("sizes"), "seconds": round(time.time() - t, 1)}
            print(shard, pol, sm, "measured" if pol == "seq_flush" else "", meas if pol == "seq_flush" else "",
                  file=sys.stderr, flush=True)
    json.dump(out, open(a.out, "w"), default=str)


if __name__ == "__main__":
    main()
