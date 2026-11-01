"""Writes the pilot plans (plans/*.json) from the requirements in docs/cross_branch_pilot_telemetry.md
and docs/speculation_pilot_telemetry.md. Each plan is one gpu_test job; every compared pair
sits inside one job (cross-branch "Budget and job split").

  timing_pilot  1-2 steps: seconds per branch-step, and probe.py on the fcfs, priority and
                lpm servers (step 1 of the job split)
  cross_job1    fcfs: isolated baseline (a) for all 8 branches, sequential no-flush baseline
                (b), concurrent K = 2, 4, 8, repeats of (a) and K = 4 in ABBA order,
                calibration sweep
  cross_job2    fcfs vs lpm (ABBA), half KV pool, 30-agent world, barrier priority vs
                control, deterministic fidelity pair, logprob-overhead replay, optional
                staggered start
  speculation   stock apply order and global RNG, one 111-agent world, 10 LLM steps, DB
                snapshots, platform log, RNG states, contexts, live pre-prefill on alternate
                steps (R4.4)
Paths use $HOME and $OASIS_DIR, expanded on the node by orchestrate.py.

Usage: python make_plans.py [--steps 8] [--context-length 32768]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
BRANCHES = {**{f"b{k}": {"seed_agent": k} for k in range(1, 8)},
            "rep": {"seed_agent": -1}}  # no intervention; its RNG key differs ("rep")
K2, K4 = ["b1", "rep"], ["b1", "b2", "b3", "rep"]
K8 = ["b1", "b2", "b3", "b4", "b5", "b6", "b7", "rep"]
CROSS_CLIENT = {"apply-order": "fixed", "rng": "keyed"}
SPEC_CLIENT = {"apply-order": "stock", "rng": "global", "log-rng": True, "db-snapshots": True,
               "log-contexts": True, "preprefill": "alt"}


def base(name, a):
    return {
        "name": name,
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "server_python": "$HOME/envs/mw-smallville/bin/python",
        "proxy_python": "$HOME/envs/mw-smallville/bin/python",
        "client_python": "$HOME/envs/oasis-client/bin/python",
        "profiles": "$OASIS_DIR/data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
        "steps": a.steps, "warmup_steps": 3,
        "worlds": {"w111": {"n_agents": 111, "seed": 7},
                   "w30": {"n_agents": 30, "seed": 7}},
        "branches": BRANCHES,
        "client": CROSS_CLIENT,
        "cpu": {"server": 2, "proxy": 1},
        "server": {
            # triton: the deterministic-capable backend that keeps the radix cache on the A100
            # MIG slice; flashinfer's workspace OOMs there (ManyWorldSim BUILD_LOG 2026-09-30)
            "attention-backend": "triton", "mem-fraction-static": 0.88,
            "context-length": a.context_length,
            "chunked-prefill-size": 4096,  # deterministic triton needs a multiple of 4096
            "cuda-graph-max-bs": 64, "tool-call-parser": "qwen25", "random-seed": 0,
            "enable-metrics": True, "enable-cache-report": True, "decode-log-interval": 1,
            "schedule-policy": "fcfs"},
        "deadline_margin_s": 900,
    }


def arm(name, branches, layout, flush, repeat=0, world="w111", **kw):
    return {"do": "arm", "name": name, "world": world, "branches": branches, "layout": layout,
            "flush": flush, "repeat": repeat, **kw}


def timing_pilot(a):
    p = base("timing_pilot", a)
    p["worlds"]["w111"]["warmup_steps"] = 1
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "probe"},
            {"do": "warmup", "world": "w111"},
            arm("iso", ["b1"], "sequential", "each", steps=2),
            arm("k2", K2, "concurrent", "before", steps=2),
            {"do": "calibrate", "args": ["--lengths", "1024,4096", "--fractions", "0,0.9",
                                         "--batches", "1,16", "--contexts", "2048",
                                         "--reps", "1"]}]},
        {"id": "prio", "server": {"enable-priority-scheduling": True},
         "proxy_priority": "barrier", "items": [
            {"do": "probe"}, arm("k2_prio", K2, "concurrent", "before", steps=1)]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            {"do": "probe"}, arm("k2_lpm", K2, "concurrent", "before", steps=1)]},
    ]
    return p


def cross_job1(a):
    p = base("cross_job1", a)
    rest = [b for b in K8 if b not in K4]
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "warmup", "world": "w111"},
        arm("iso", K4, "sequential", "each", repeat=0),        # A  (baseline a)
        arm("k4", K4, "concurrent", "before", repeat=0),       # B
        arm("k2", K2, "concurrent", "before"),
        arm("k8", K8, "concurrent", "before"),
        arm("iso_rest", rest, "sequential", "each"),           # baseline a for K = 8
        arm("seq_noflush", K4, "sequential", "before"),        # baseline b
        arm("k4", K4, "concurrent", "before", repeat=1),       # B
        arm("iso", K4, "sequential", "each", repeat=1),        # A
        {"do": "calibrate"},
    ]}]
    return p


def cross_job2(a):
    p = base("cross_job2", a)
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "warmup", "world": "w111"},
            {"do": "warmup", "world": "w30"},
            arm("k4_fcfs", K4, "concurrent", "before", repeat=0),     # A
            {"do": "replay", "n": 200},
            arm("iso30", K4, "sequential", "each", world="w30"),
            arm("k4_30", K4, "concurrent", "before", world="w30")]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            arm("k4_lpm", K4, "concurrent", "before", repeat=0),      # B
            arm("k4_lpm", K4, "concurrent", "before", repeat=1)]},    # B
        {"id": "fcfs2", "items": [
            arm("k4_fcfs", K4, "concurrent", "before", repeat=1)]},   # A
        {"id": "halfkv", "server": {"max_total_tokens_frac": 0.5}, "items": [
            arm("k4_halfkv", K4, "concurrent", "before")]},
        {"id": "prio", "server": {"enable-priority-scheduling": True}, "items": [
            {"do": "proxy_config", "name": "priority_barrier", "config": {"priority": "barrier"}},
            arm("k4_prio", K4, "concurrent", "before"),
            {"do": "proxy_config", "name": "priority_none", "config": {"priority": "none"}},
            arm("k4_prio_control", K4, "concurrent", "before")]},
        {"id": "det", "server": {"enable-deterministic-inference": True}, "items": [
            arm("det_iso", ["b1"], "sequential", "each"),
            arm("det_k4", K4, "concurrent", "before")]},
        {"id": "fcfs3", "items": [  # optional (X1.8): dropped first by the deadline guard
            arm("k4_stagger", K4, "staggered", "before", stagger_steps=1)]},
    ]
    return p


def speculation(a):
    p = base("speculation", a)
    p["client"] = SPEC_CLIENT
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "probe"},
        arm("spec", ["b0"], "sequential", "before", stock=True, steps=10),
        {"do": "replay", "n": 200}]}]
    p["branches"] = {**BRANCHES, "b0": {"seed_agent": 0}}
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--context-length", type=int, default=32768)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "plans"), exist_ok=True)
    for f in (timing_pilot, cross_job1, cross_job2, speculation):
        with open(os.path.join(HERE, "plans", f"{f.__name__}.json"), "w") as fh:
            json.dump(f(a), fh, indent=1)
        print("wrote", f"plans/{f.__name__}.json")


if __name__ == "__main__":
    main()
