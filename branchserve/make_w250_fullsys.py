"""Plans for the full w250 run with every systems optimization (Michelle, 2026-11-28: "the goal of the full run is to
produce figures to compare against our baseline sequential run figures for a systems optimization paper").

Same workload, branches, shards, snapshot, node type and telemetry as the sequential baseline (job 63508559,
make_w250_full.py, full_s*.json): ctrl + one branch per seed agent (0..249), 10 LLM steps each, round-robin over 4
shards (one SGLang server per A100). Same server block (deterministic triton, lpm, chunked prefill 4096, HiCache
LRU write_through ratio 1.5, MW_SGL_NO_OUTPUT_INSERT), plus:
  - all of a shard's ~63 branches run together in step lockstep (orchestrate do=adaptive, groups "all"; retraction
    guard off, so the policy stays fixed), with agent-major dispatch in the proxy (docs/adaptive_scheduler.md);
  - proxy memo: byte-identical calls across branches served once (proxy.py --memo; review 2026-11-27);
  - mw-load-wait-forward: HiCache load-backs wait for the forward stream (determinism fix, job 64480100);
  - cuda-graph-max-bs 256 (the baseline's 64 would decode batches above 64 without CUDA graphs);
  - with --evpf: schedule-aware eviction + host prefetch (mw-evict schedule, mw-prefetch both).
Not resumable: an adaptive item has no per-step checkpoints (each step has a 4 h barrier timeout).

Usage: python make_w250_fullsys.py [--evpf] [--shards 4] [--stub] -> plans/w250/fullsys_s<i>.json
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--evpf", action="store_true")
    ap.add_argument("--stub", action="store_true", help="VM stub check: 3 branches per shard, 2 steps")
    a = ap.parse_args()
    tag = "fullsys" + ("_stub" if a.stub else "")
    for i in range(a.shards):
        base = json.load(open(os.path.join(HERE, "plans/w250", f"full{'_stub' if a.stub else ''}_s{i}.json")))
        p = copy.deepcopy(base)
        mine = list(base["branches"])
        p["name"] = f"w250_{tag}_s{i}"
        p["_doc"] = __doc__.split("\n\nUsage")[0] + f" Shard {i} of {a.shards}: {len(mine)} branches."
        p["server"] = {**p["server"], "cuda-graph-max-bs": 256}
        srv = {**base["blocks"][0]["server"], "mw-load-wait-forward": True}
        if a.evpf:
            srv.update({"mw-prefetch": "both", "mw-evict": "schedule"})
        p["blocks"] = [{
            "id": "sys",
            "server": srv,
            "items": [
                {"do": "probe"},
                {"do": "warmup", "world": "w250"},
                {"do": "adaptive", "name": "allsys", "family": "iso", "workload": "intervention", "world": "w250",
                 "branches": mine, "repeat": 0, "groups": "all", "dispatch": "agent", "memo": "on",
                 "guard": False, "step_timeout_s": 4 * 3600},
            ],
        }]
        out = os.path.join(HERE, "plans/w250", f"{tag}_s{i}.json")
        json.dump(p, open(out, "w"), indent=1)
        print(out, len(mine), "branches", srv)


if __name__ == "__main__":
    main()
