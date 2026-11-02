"""R4.6: CPU cost of feed speculation, measured on a run's DB snapshots. Speculating agent
i's next feed needs a copy of the DB as it stands, a recsys update on the copy, and agent
i's refresh; speculation would do this up to once per agent per step.

For each snapshot s<t>_pre_rec.db (the DB at a step boundary): time a sqlite backup into a
fresh file, OASIS's update_rec_table on that copy, and refresh for --agents agents.
Prints one line per step and writes <block dir>/spec_cost_<sim>.jsonl.

Usage: python spec_cost.py <block dir> <sim> [--agents 5] [--reps 3]
"""
import argparse
import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
import time

os.makedirs("log", exist_ok=True)  # OASIS writes ./log/*.log at import

from oasis import Platform  # noqa: E402
from oasis.social_platform.channel import Channel  # noqa: E402
from oasis.social_platform.typing import RecsysType  # noqa: E402

import world  # noqa: E402,F401  applies OASIS_PATCHES, as the live run does


async def one(src, clock, params, agents):
    tmp = tempfile.mkdtemp()
    dst_path = os.path.join(tmp, "spec.db")
    t0 = time.perf_counter()
    s, d = sqlite3.connect(src), sqlite3.connect(dst_path)
    s.backup(d)
    s.close()
    d.close()
    t1 = time.perf_counter()
    p = params
    pl = Platform(db_path=dst_path, channel=Channel(), recsys_type=RecsysType(p["recsys_type"]),
                  refresh_rec_post_count=p["refresh_rec_post_count"],
                  max_rec_post_len=p["max_rec_post_len"],
                  following_post_count=p["following_post_count"])
    pl.sandbox_clock.time_step = clock
    t2 = time.perf_counter()
    await pl.update_rec_table()
    t3 = time.perf_counter()
    for aid in agents:
        await pl.refresh(aid)
    t4 = time.perf_counter()
    pl.db.close()
    shutil.rmtree(tmp)
    return {"backup_s": t1 - t0, "platform_init_s": t2 - t1, "rec_s": t3 - t2,
            "refresh_s_per_agent": (t4 - t3) / max(1, len(agents)),
            "db_bytes": os.path.getsize(src)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bdir")
    ap.add_argument("sim")
    ap.add_argument("--agents", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.bdir, "sim_meta", f"{a.sim}.json")))
    steps = {}
    with open(os.path.join(a.bdir, "steps", f"{a.sim}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            steps[r["step"]] = r
    snap = os.path.join(a.bdir, "db_snaps", a.sim)
    out = open(os.path.join(a.bdir, f"spec_cost_{a.sim}.jsonl"), "w")
    for t in sorted(steps):
        src = os.path.join(snap, f"s{t}_pre_rec.db")
        if not os.path.exists(src):
            continue
        reps = [await one(src, steps[t]["clock_time_step"] - 1, meta["platform"],
                          list(range(a.agents))) for _ in range(a.reps)]
        best = {k: min(r[k] for r in reps) for k in reps[0]}
        per_agent = best["backup_s"] + best["platform_init_s"] + best["rec_s"] + \
            best["refresh_s_per_agent"]
        rec = {"step": t, **{k: round(v, 5) for k, v in best.items()},
               "per_speculation_s": round(per_agent, 5),
               "per_step_all_agents_s": round(per_agent * meta["n_agents"], 3)}
        out.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))


if __name__ == "__main__":
    asyncio.run(main())
