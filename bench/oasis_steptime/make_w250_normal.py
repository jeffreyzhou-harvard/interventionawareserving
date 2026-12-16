"""Does the branch-serving speed-up survive on a normal (non-deterministic) SGLang server?

Every speed-up measured so far on the w250 rumour workload ran with --enable-deterministic-inference: the scheduler
pilot (job 63714890), the fix and evpf tests (64480100, 64480993) and the full runs (63508559 vs 64557587, 2.0x per
GPU). The planned normal-server realism block (cross_job1, w30) never ran: job 56956530 was cancelled before it.
This plan measures the speed-up on the same gpu_test MIG 3g.20gb slice, 8 branches (ctrl, b3, ..., b27 of shard 0),
10 LLM steps and job 62879616's warm-up snapshot as the pilot, with deterministic inference off on both sides.

Only `enable-deterministic-inference` changes (decision 4 in README.md): triton attention, chunked prefill 4096,
cuda-graph-max-bs 64 and job.sh's MW_SGL_NO_OUTPUT_INSERT=1 stay, so the comparison with the deterministic runs on
the same slice type isolates that flag. (A stock deployment would likely use flashinfer and insert outputs into the
radix cache; neither is tested here.)

What changes in normal mode (SGLang 0.5.10 uses the request seed only with deterministic inference): every call is
sampled from the server's global RNG, so the same prompt gets different answers in different branches and in
repeats, and branches drift apart from the first step after the fork. Cross-branch prefix sharing should fall, and
with it the gain. The proxy's memo (serve byte-identical keyed calls once) then stops being a pure dedupe: it gives
every branch with the same prompt the same sample, i.e. it imposes common random numbers at the proxy.

Blocks (concurrent items first; `seq` items are `rounds`, resumable if the job hits its limit):
  opt  the evpf test's server (lpm, HiCache write-through ratio 1.5, schedule eviction + prefetch, load-wait fix):
         agent_a, agent_b   all 8 branches together, agent-major dispatch, memo off (the headline: every call
                            sampled independently, as a stock server would)
         agent_memo         the same with memo on (proxy-level common random numbers; compare with evpf 64480993)
  seq  the pilot's server (lpm, HiCache LRU write-through ratio 1.5, prefetch observe), what the full sequential
       run used: seq_a, seq_b one branch at a time, cache flushed before each
Two repeats of the headline pair measure the run-to-run spread that normal mode adds.

Deterministic references on this slice type: seq 7,859 s, all_agent 5,404 s (pilot 63714890), agent_memo with
evpf 5,121 s (64480993), LLM-step spans.

Usage: python make_w250_normal.py [--stub]  -> plans/w250/normal8.json (or normal8_stub.json: 3 branches, 2 steps)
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
