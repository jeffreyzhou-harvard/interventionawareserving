"""GPU test of two changes from the adversarial review (docs/reviews/2026-11-27-systems-review.md), on one gpu_test
MIG 3g.20gb slice with the same 8 branches, server and snapshot as the scheduler pilot (job 63714890, pilot8.json):

1. HiCache load-back race. In the pilot, all 8 branches together with fcfs dispatch drifted from the A100 run at
   step 7 (7 of 312 step-7 calls not bit-exact, all from host load-backs). Block `nofix` reruns that (steps 7-8,
   twice) on the pilot's server to see whether it reproduces; block `fix` does the same with `mw-load-wait-forward`
   (sglang_hooks/sitecustomize.py: load-back copies wait for the forward stream). Pass = every fix call bit-exact
   (content and logprobs) against the pilot's seq/all_agent records, with nofix showing drift.
2. Memo (proxy.py --memo): all 8 branches, agent dispatch, 10 steps, identical calls served once (block `fix`).
   Pass = all 2,640 answers identical to the pilot's all_agent; compare its LLM-step span with all_agent's 5,404 s.

The server block is the pilot's (cuda-graph-max-bs stays 64 so the KV pool, 63,210 tokens, matches; the A100 plans
use 256). Each item starts with a flush, which also clears the host tier.

Usage: python make_w250_fixtest.py [--stub]  -> plans/w250/fixtest8.json (or fixtest8_stub.json)
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    base = json.load(open(os.path.join(HERE, "plans/w250", "pilot8_stub.json" if a.stub else "pilot8.json")))
    p = copy.deepcopy(base)
    p["name"] = "w250_fixtest8" + ("_stub" if a.stub else "")
    p["_doc"] = __doc__.split("\n\nUsage")[0]
    p.pop("_predictions", None)
    mine = list(p["branches"])
    short = 1 if a.stub else 2
    common = {"family": "iso", "workload": "intervention", "world": "w250", "branches": mine, "repeat": 0,
              "groups": "all", "guard": False}
    srv = dict(base["blocks"][0]["server"])
    fcfs = [{"do": "adaptive", "name": f"fcfs_{r}", **common, "dispatch": "fcfs", "steps": short} for r in "ab"]
    p["blocks"] = [
        {"id": "nofix", "server": srv, "items": [{"do": "probe"}, {"do": "warmup", "world": "w250"}, *fcfs]},
        {"id": "fix", "server": {**srv, "mw-load-wait-forward": True},
         "items": [{"do": "probe"}, {"do": "warmup", "world": "w250"}, *copy.deepcopy(fcfs),
                   {"do": "adaptive", "name": "agent_memo", **common, "dispatch": "agent", "memo": "on"}]},
    ]
    out = os.path.join(HERE, "plans/w250", f"fixtest8{'_stub' if a.stub else ''}.json")
    json.dump(p, open(out, "w"), indent=1)
    print(out, mine)


if __name__ == "__main__":
    main()
