"""R1.3: replaying the ordered platform action log onto the snapshot taken after step t's
recsys update must reproduce the snapshot taken at step t+1's start (every table, every
column), and each replayed action must return the result that was logged. Run before any
speculation analysis. Needs a run with --db-snapshots, and --log-rng when the RNG is global.

Usage: python replay_check.py <block dir> <sim>   (prints one line per step, exits 1 on a mismatch)
"""
import asyncio
import gzip
import json
import os
import pickle
import random
import shutil
import sqlite3
import sys
import tempfile

os.makedirs("log", exist_ok=True)  # OASIS writes ./log/*.log at import

import oasis.social_platform.platform as pmod  # noqa: E402
from oasis import Platform  # noqa: E402
from oasis.social_platform.channel import Channel  # noqa: E402
from oasis.social_platform.typing import RecsysType  # noqa: E402

import instrument  # noqa: E402
import world  # noqa: E402,F401  applies OASIS_PATCHES, as the live run does

TABLES = ["user", "post", "follow", "mute", "like", "dislike", "report", "trace", "rec",
          "comment", "comment_like", "comment_dislike", "product", "chat_group",
          "group_members", "group_messages"]


def load_jsonl(path):
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"  # job.sh compresses the bulky records
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def rows(path):
    con = sqlite3.connect(path)
    out = {}
    for t in TABLES:
        try:
            out[t] = sorted(map(repr, con.execute(f'SELECT * FROM "{t}"').fetchall()))
        except sqlite3.OperationalError:
            out[t] = None
    con.close()
    return out


def norm(x):
    return json.loads(json.dumps(x, default=str))


async def replay_step(snap, t, actions, clock, meta, rng_states, platform_params):
    tmp = tempfile.mkdtemp()
    db = os.path.join(tmp, "replay.db")
    shutil.copy(os.path.join(snap, f"s{t}_post_rec.db"), db)
    p = platform_params
    pl = Platform(db_path=db, channel=Channel(), recsys_type=RecsysType(p["recsys_type"]),
                  refresh_rec_post_count=p["refresh_rec_post_count"],
                  max_rec_post_len=p["max_rec_post_len"],
                  following_post_count=p["following_post_count"])
    pl.sandbox_clock.time_step = clock
    keyed = None
    if meta["rng"] == "keyed":
        keyed = instrument.KeyedRandom("platform", (meta["world_seed"], meta["rng_key"]),
                                       instrument.DrawCounter())
        pmod.random = keyed
    bad = []
    for a in actions:
        if a["action"] == "refresh" and keyed is None:
            st = rng_states.get(a["seq"])
            if st is None:
                bad.append((a["seq"], "no RNG state logged for this refresh"))
                continue
            random.setstate(st)
        if keyed is not None:
            keyed.set_ctx([a["action"], a["agent"], t])
        fn = getattr(pl, a["action"])
        names = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        kw = {}
        if len(names) >= 2:
            kw["agent_id"] = a["agent"]
        if len(names) == 3:
            kw[names[2]] = tuple(a["args"]) if isinstance(a["args"], list) else a["args"]
        res = await fn(**kw)
        if norm(res) != norm(a["result"]):
            bad.append((a["seq"], f"{a['action']} result differs"))
    pl.db.commit()
    pl.db.close()
    return db, bad, tmp


async def main(bdir, sim):
    meta = json.load(open(os.path.join(bdir, "sim_meta", f"{sim}.json")))
    snap = os.path.join(bdir, "db_snaps", sim)
    steps = {r["step"]: r for r in load_jsonl(os.path.join(bdir, "steps", f"{sim}.jsonl"))}
    acts = load_jsonl(os.path.join(bdir, "platform_actions", f"{sim}.jsonl"))
    rng_states = {}
    pk = os.path.join(bdir, f"rng_states_{sim}.pkl")
    if os.path.exists(pk):
        with open(pk, "rb") as f:
            while True:
                try:
                    r = pickle.load(f)
                except EOFError:
                    break
                if r["seq"] is not None:
                    rng_states[r["seq"]] = r["state"]
    failed = False
    for t in sorted(steps):
        if t + 1 not in steps or not os.path.exists(os.path.join(snap, f"s{t}_post_rec.db")):
            continue
        clock = steps[t]["clock_time_step"] - 1  # the clock ticks once at the end of a step
        step_acts = sorted((a for a in acts if a["step"] == t), key=lambda a: a["seq"])
        db, bad, tmp = await replay_step(snap, t, step_acts, clock, meta, rng_states,
                                         meta["platform"])
        want = rows(os.path.join(snap, f"s{t + 1}_pre_rec.db"))
        got = rows(db)
        diff = [k for k in TABLES if want[k] != got[k]]
        shutil.rmtree(tmp)
        ok = not diff and not bad
        failed |= not ok
        print(json.dumps({"step": t, "actions": len(step_acts), "ok": ok,
                          "tables_differ": diff, "result_mismatches": bad[:5]}))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
