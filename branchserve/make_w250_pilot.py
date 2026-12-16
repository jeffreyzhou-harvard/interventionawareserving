"""Validation pilot for the branch scheduler (docs/adaptive_scheduler.md, section 7), on one gpu_test MIG 3g.20gb
slice (GPU KV pool 63,210 tokens): the cache size where request order matters most in the simulation.

The 8 branches are the first 8 of shard 0 of the full sequential run (job 63508559): ctrl, b3, b7, ..., b27. The
recorded A100 trace therefore holds their exact prompts, so the pilot also checks that the MIG run produces the
same prompts as the A100 run did (deterministic inference). Each runs 10 LLM steps from job 62879616's warm-up
snapshot, under three items on the same server, one after another (concurrent items first, since `seq` is
resumable if the job hits its time limit):
  seq        `rounds`: one branch at a time, cache flushed before each (what the full run did)
  all_fcfs   `adaptive`, all 8 together in lockstep, the proxy forwards calls as they arrive
  all_agent  the same with agent-major dispatch (the proxy releases each step's calls sorted by agent)
The retraction guard is off, so the items measure the policies as specified (retractions are still recorded).
Predictions (sched_eval.py sweep --branches 8, written before the run) go into the plan's "_predictions".

Usage: python make_w250_pilot.py [--stub]  -> plans/w250/pilot8.json (or pilot8_stub.json: 3 branches, 2 steps)
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "..", "..", "outputs", "w250_full_seq", "analysis_full", "pilot8_pred_v1.json")


def predictions():
    if not os.path.exists(PRED):
        return None
    d = json.load(open(PRED))
    out = {"source": "outputs/w250_full_seq/analysis_full/pilot8_pred_v1.json (sched_eval.py sweep --shards s0 "
                     "--branches 8); makespan in A100 time-model hours (the MIG slice is ~3x slower; compare ratios)"}
    for r in d["rows"]:
        if r["policy"] in ("seq_flush", "fixed8"):
            out[f"{r['cache']}/{r['arrival']}/{r['policy']}"] = {"hit_pct": r["hit_pct"],
                                                                 "makespan_a100_h": round(r["makespan_s"] / 3600, 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    base = json.load(open(os.path.join(HERE, "plans/w250/full_s0.json")))
    mine = list(base["branches"])[:3 if a.stub else 8]
    steps = 2 if a.stub else 10
    p = copy.deepcopy(base)
    p["name"] = "w250_pilot8" + ("_stub" if a.stub else "")
    p["_doc"] = __doc__.split("\n\nUsage")[0]
    p["_predictions"] = predictions()
    p["steps"] = steps
    p["branches"] = {b: base["branches"][b] for b in mine}
    if a.stub:
        p["warmup_steps"] = 2
    common = {"family": "iso", "workload": "intervention", "world": "w250", "branches": mine, "repeat": 0}
    p["blocks"] = [{
        "id": "lru",
        "server": dict(base["blocks"][0]["server"]),
        "items": [
            {"do": "probe"},
            {"do": "warmup", "world": "w250"},
            # concurrent items first: `seq` (rounds) checkpoints per step and resumes if the job hits its limit
            {"do": "adaptive", "name": "all_agent", **common, "groups": "all", "dispatch": "agent", "guard": False},
            {"do": "adaptive", "name": "all_fcfs", **common, "groups": "all", "dispatch": "fcfs", "guard": False},
            {"do": "rounds", "name": "seq", **common, "round_steps": steps, "max_steps": steps},
        ],
    }]
    out = os.path.join(HERE, "plans/w250", f"pilot8{'_stub' if a.stub else ''}.json")
    json.dump(p, open(out, "w"), indent=1)
    print(out, mine)


if __name__ == "__main__":
    main()
