"""Plans for the full w250 water-rumour run (Michelle, 2026-11-24): ctrl + one branch per seed
agent (0..249), 10 LLM steps each, sequential only (one branch at a time per server, cache
flushed before each), forked from job 62879616's warm-up snapshot. Server = the systems test's
lru block (HiCache LRU, write_through, ratio 1.5, lpm), so a later concurrent run on the same
settings compares like for like.

The 251 branches are split round-robin over K shards, one per GPU in the job (w250_full_job.sh
starts one orchestrate.py per shard, each with its own server, ports and run directory). Each
shard is a `rounds` item (round_steps = max_steps = 10): per-step checkpoints, so a job that hits
its time limit resumes where it stopped (rerun with the same run directory).

Usage: python make_w250_full.py [--shards 4] [--stub] -> plans/w250/full_s<i>.json (or full_stub_s<i>.json)
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--stub", action="store_true", help="VM stub check: 3 branches per shard, 2 steps")
    a = ap.parse_args()
    base = json.load(open(os.path.join(HERE, "plans/w250/systems.json")))
    lru = next(b for b in base["blocks"] if b["id"] == "lru")
    names = ["ctrl"] + [f"b{k}" for k in range(250)]
    branches = {"ctrl": {"seed_agent": -1, "rng_key": "crn", "workload": "intervention"}}
    branches.update({f"b{k}": {"seed_agent": k, "rng_key": "crn", "workload": "intervention"}
                     for k in range(250)})
    steps = 2 if a.stub else 10
    for i in range(a.shards):
        mine = names[i::a.shards]
        if a.stub:
            mine = mine[:3]
        p = copy.deepcopy(base)
        p["name"] = f"w250_full{'_stub' if a.stub else ''}_s{i}"
        p["_doc"] = (__doc__.split("\n\n")[0] + f" Shard {i} of {a.shards}: {len(mine)} branches"
                     + (" (stub)." if a.stub else "."))
        p["steps"] = steps
        p["branches"] = {b: branches[b] for b in mine}
        p["blocks"] = [{
            "id": "lru",
            "server": dict(lru["server"]),
            "items": [
                {"do": "probe"},
                {"do": "warmup", "world": "w250"},
                {"do": "rounds", "name": "iso_int", "family": "iso", "workload": "intervention",
                 "world": "w250", "branches": mine, "round_steps": steps, "max_steps": steps,
                 "repeat": 0},
            ],
        }]
        if a.stub:
            p["warmup_steps"] = 2
        out = os.path.join(HERE, "plans/w250", f"full{'_stub' if a.stub else ''}_s{i}.json")
        with open(out, "w") as f:
            json.dump(p, f, indent=1)
        print(out, len(mine), "branches")


if __name__ == "__main__":
    main()
