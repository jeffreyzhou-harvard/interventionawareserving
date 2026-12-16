"""Plan to check whether the BranchServe speed-up survives on a normal (non-deterministic) SGLang server.

Same MIG 3g.20gb slice, 8 branches (ctrl, b3, ..., b27 of shard 0), 10 LLM steps and job 62879616's warm-up
snapshot as the scheduler pilot (job 63714890), with deterministic inference off on both sides. Only
`enable-deterministic-inference` changes: triton attention, chunked prefill 4096, cuda-graph-max-bs 64 and
MW_SGL_NO_OUTPUT_INSERT=1 stay, so the comparison with the deterministic runs isolates that flag.

SGLang 0.5.10 uses the request seed only with deterministic inference, so in normal mode every call is sampled
from the server's global RNG and branches drift apart from the first step after the fork. The proxy memo then
gives every branch with the same prompt the same sample, i.e. it imposes common random numbers at the proxy.

Blocks (concurrent items first; `seq` items are `rounds`, resumable if the job hits its limit):
  opt  the evpf test's server (lpm, HiCache write-through ratio 1.5, schedule eviction + prefetch, load-wait fix):
         agent_a, agent_b   all 8 branches together, agent-major dispatch, memo off (every call sampled
                            independently, as a stock server would)
         agent_memo         the same with memo on (compare with evpf job 64480993)
  seq  the pilot's server (lpm, HiCache LRU write-through ratio 1.5, prefetch observe), as in the full sequential
       run: seq_a, seq_b one branch at a time, cache flushed before each
Two repeats of the headline pair measure the run-to-run spread that normal mode adds.

Deterministic references on this slice type (LLM-step spans): seq 7,859 s, all_agent 5,404 s (pilot 63714890),
agent_memo with evpf 5,121 s (64480993).

Usage: python branchserve/make_w250_normal.py [--stub]  -> plans/w250/normal8.json (or normal8_stub.json: 3 branches, 2 steps)
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NORMAL = {"enable-deterministic-inference": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true")
    a = ap.parse_args()
    w = os.path.join(HERE, "plans/w250")
    pilot = json.load(open(os.path.join(w, "pilot8_stub.json" if a.stub else "pilot8.json")))
    evpf = json.load(open(os.path.join(w, "evpftest8.json")))
    p = copy.deepcopy(pilot)
    p["name"] = "w250_normal8" + ("_stub" if a.stub else "")
    p["_doc"] = __doc__.split("\n\nUsage")[0]
    p.pop("_predictions", None)
    p["server"].update(NORMAL)  # the top-level server is merged under every block's
    mine = list(p["branches"])
    steps = p["steps"]
    common = {"family": "iso", "workload": "intervention", "world": "w250", "branches": mine, "repeat": 0}
    conc = {**common, "groups": "all", "guard": False, "dispatch": "agent"}
    seq_srv = {**pilot["blocks"][0]["server"], **NORMAL}
    opt_srv = {**evpf["blocks"][0]["server"], **NORMAL}
    head = [{"do": "probe"}, {"do": "warmup", "world": "w250"}]
    p["blocks"] = [
        {"id": "opt", "server": opt_srv, "items": [
            *copy.deepcopy(head),
            {"do": "adaptive", "name": "agent_a", **conc, "memo": "off"},
            {"do": "adaptive", "name": "agent_memo", **conc, "memo": "on"},
            {"do": "adaptive", "name": "agent_b", **conc, "memo": "off"},
        ]},
        {"id": "seq", "server": seq_srv, "items": [
            *copy.deepcopy(head),
            *({"do": "rounds", "name": f"seq_{r}", **common, "round_steps": steps, "max_steps": steps}
              for r in "ab"),
        ]},
    ]
    out = os.path.join(w, f"normal8{'_stub' if a.stub else ''}.json")
    json.dump(p, open(out, "w"), indent=1)
    print(out, mine)


if __name__ == "__main__":
    main()
