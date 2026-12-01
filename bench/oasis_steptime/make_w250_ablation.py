"""Plans that split the full optimized w250 run's speed-up into its parts (2026-11-30; not run yet).

The optimized run (job 64557587, fullsys_s*.json) was 1.97x faster than the sequential baseline (job 63508559,
full_s*.json), but it turned everything on at once and the baseline flushed the cache before every branch. These
plans run eight configurations on the same 63 branches (shard 0 of both runs), one per GPU, four per node job, on
the node type and snapshot of both runs, so each one's time and answers compare with shard 0 of either.

  set a   s0 seq_keep        the baseline with the cache kept between branches (rounds, flush "first")
          s1 all_stock       all branches together; no memo, arrival-order dispatch, LRU
          s2 all_agent       all_stock + agent-order dispatch
          s3 all_memo        all_stock + memo
  set b   s0 all_evpf        all_stock + schedule-aware eviction and host prefetch
          s1 all_agent_memo  agent-order dispatch + memo (the optimized run without eviction and prefetch)
          s2 all_sys         the optimized run again (now with the proxy's retry of dropped connections)
          s3 all_sys         the same once more, for run-to-run spread

seq_keep is full_s0.json plus the flush setting. The others are fullsys_s0.json with the three mechanisms set as
listed, so they keep its server settings (cuda-graph-max-bs 256 and the load-back wait fix, which is a
correctness fix).

Usage: python make_w250_ablation.py [--stub] -> plans/w250/abl_{a,b}[_stub]_s<i>.json
"""
import argparse
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {  # label -> (dispatch, memo, eviction and prefetch); None is seq_keep
    "a": [("seq_keep", None), ("all_stock", ("fcfs", "off", False)), ("all_agent", ("agent", "off", False)),
          ("all_memo", ("fcfs", "on", False))],
    "b": [("all_evpf", ("fcfs", "off", True)), ("all_agent_memo", ("agent", "on", False)),
          ("all_sys", ("agent", "on", True)), ("all_sys", ("agent", "on", True))],
}


def plan(label, cfg, seq, fullsys):
    """One configuration's plan from the baseline's (seq) or the optimized run's (fullsys) shard-0 plan."""
    p = copy.deepcopy(seq if cfg is None else fullsys)
    block = p["blocks"][0]
    item = block["items"][-1]
    if cfg is None:
        item["flush"] = "first"
    else:
        item["dispatch"], item["memo"], evpf = cfg
        if not evpf:
            block["server"].pop("mw-evict")
            block["server"]["mw-prefetch"] = seq["blocks"][0]["server"]["mw-prefetch"]
    p["_doc"] = f"{label}: see make_w250_ablation.py. {len(item['branches'])} branches."
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true", help="VM stub check: 3 branches, 2 steps")
    a = ap.parse_args()
    stub = "_stub" if a.stub else ""
    load = lambda name: json.load(open(os.path.join(HERE, "plans/w250", f"{name}{stub}_s0.json")))
    seq, fullsys = load("full"), load("fullsys")
    for s, configs in SETS.items():
        for i, (label, cfg) in enumerate(configs):
            p = plan(label, cfg, seq, fullsys)
            p["name"] = f"w250_abl_{s}{stub}_s{i}_{label}"
            out = os.path.join(HERE, "plans/w250", f"abl_{s}{stub}_s{i}.json")
            with open(out, "w") as f:
                json.dump(p, f, indent=1)
            item = p["blocks"][0]["items"][-1]
            print(out, label, item["do"], {k: item.get(k) for k in ("flush", "dispatch", "memo")}, p["blocks"][0]["server"])


if __name__ == "__main__":
    main()
