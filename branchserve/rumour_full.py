#!/usr/bin/env python3
"""Rumour diffusion in every branch of the sequential w250 run (job 63508559): one row per seeded branch.

Runs rumour_check.sim_check on each branch and joins the seed agent's position in the network from the fork
snapshot (followers, core/regular). Per branch: exposure (agents whose feed showed the seed post or a repost/quote
of it) and engagement (likes, reposts, quotes, comments, follows of the seed agent) by step, final reach, posts and
comments mentioning the rumour's keywords, and the seed agent's own activity after the fork. Pure standard library.

Usage: python3 branchserve/rumour_full.py --run <w250_full_seq> [--out <run>/analysis_full/rumour_full.json]
"""
import argparse, glob, json, os, sqlite3, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rumour_check import sim_check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "analysis_full", "rumour_full.json")
    snap = os.path.join(a.run, "s0", "worlds", "w250", "snap", "sim.db")
    con = sqlite3.connect(f"file:{snap}?mode=ro", uri=True)
    followers = Counter(r[0] for r in con.execute("select followee_id from follow"))
    following = Counter(r[0] for r in con.execute("select follower_id from follow"))
    posts_before = Counter(r[0] for r in con.execute("select user_id from post"))
    meta0 = None
    rows = []
    for bdir in sorted(glob.glob(os.path.join(a.run, "s[0-9]", "lru"))):
        shard = os.path.basename(os.path.dirname(bdir))
        for mf in sorted(glob.glob(os.path.join(bdir, "sim_meta", "iso_int.*.json"))):
            sim = os.path.basename(mf)[:-5]
            m = json.load(open(mf))
            meta0 = meta0 or m.get("snapshot_meta")
            t = time.time()
            r = sim_check(bdir, sim, None)
            seed = m.get("seed_agent", -1)
            steps, kinds = [], {}
            for s in r["steps"]:
                for k, v in (s.get("engaged") or {}).items():
                    kinds.setdefault(k, set()).update(v)
                steps.append({"step": s["step"], "exposed_so_far": s.get("exposed_so_far"),
                              "feeds_with_rumour": s.get("feeds_with_rumour"),
                              "engaged_so_far": s.get("engaged_so_far"),
                              "engaged": {k: len(v) for k, v in (s.get("engaged") or {}).items()},
                              "agent_steps": s.get("agent_steps")})
            reach = r.get("reach") or {}
            rows.append({
                "shard": shard, "sim": sim, "branch": m["branch"], "seed_agent": seed,
                "core": (0 <= seed < (meta0 or {}).get("core_agents", 36)) if seed is not None and seed >= 0 else None,
                "followers": followers.get(seed, 0) if seed is not None and seed >= 0 else None,
                "following": following.get(seed, 0) if seed is not None and seed >= 0 else None,
                "posts_before_fork": posts_before.get(seed, 0) if seed is not None and seed >= 0 else None,
                "seed_post_id": r.get("seed_post_id"),
                "exposed": reach.get("agents_exposed"), "engaged": reach.get("agents_engaged"),
                "reposts_quotes": reach.get("reposts_and_quotes"),
                "mentions": len(reach.get("mentions") or []),
                "mention_samples": [{"step": x.get("step"), "agent": x.get("agent"), "action": x.get("action"),
                                     "text": (x.get("text") or "")[:240]} for x in (reach.get("mentions") or [])[:3]],
                "engaged_by_kind": {k: len(v) for k, v in kinds.items()},
                "family": [{k: f.get(k) for k in ("user_id", "kind", "step", "num_likes", "num_shares")}
                           for f in reach.get("family") or []],
                "steps": steps, "seconds": round(time.time() - t, 1)})
            print(shard, sim, rows[-1]["exposed"], rows[-1]["engaged"], rows[-1]["seconds"], file=sys.stderr, flush=True)
    json.dump({"run": a.run, "snapshot_meta": meta0, "n_agents": 250, "branches": rows,
               "reach_keys": sorted({k for r in rows for k in (r.get("engaged_by_kind") or {})})},
              open(out, "w"), indent=1)
    print("wrote", out, len(rows), file=sys.stderr)


if __name__ == "__main__":
    main()
