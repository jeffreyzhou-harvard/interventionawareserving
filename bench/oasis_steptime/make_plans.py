"""Writes the pilot plans (plans/*.json) from the requirements in docs/cross_branch_pilot_telemetry.md
and docs/speculation_pilot_telemetry.md. Each plan is one job on the `gpu` partition (one full
A100 80 GB, 3-day limit); every compared pair sits inside one job.

Two workloads, each run and reported on its own (Michelle, 2026-11-01):
  intervention  the no-intervention control `ctrl` and interventions b1..b7, all on one shared
                RNG key ("crn": common random numbers), so branches differ only by intervention
  replicate     one intervention (agent R posts at t*) x K replicates r0..r7, each on its own
                RNG key, so branches differ only by sampling noise
Every cross-branch arm family runs on both workloads unless --replicate-arms narrows it; arm
names carry the workload (`k4_int`, `k4_rep`).

  timing_pilot  1-2 steps per arm: seconds per branch-step on the full A100 for both workloads
                and at K = 8, probe.py on the fcfs, priority and lpm servers, and one
                flashinfer arm to price the triton choice
  cross_job1    fcfs: isolated baseline (a), sequential no-flush baseline (b), concurrent
                K = 2, 4, 8, repeats of (a) and K = 4 in ABBA order, calibration sweep
  cross_job2    fcfs vs lpm (ABBA), world-size axis (30, 111 and, once --big-agents and
                --big-profiles are set, a bigger world), barrier priority vs control,
                deterministic fidelity pair, logprob-overhead replay, staggered start
  speculation   stock apply order and global RNG, one 111-agent world, 10 LLM steps, DB
                snapshots, platform log, RNG states, contexts, live pre-prefill on alternate
                steps (R4.4)
Paths use $HOME and $OASIS_DIR, expanded on the node by orchestrate.py.

Usage: python make_plans.py [--steps 8] [--context-length 32768] [--replicate-arms all]
                            [--replicate-intervention 1] [--big-agents N --big-profiles CSV]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
WORKLOADS = ("int", "rep")


def branch_sets(a):
    """Branch specs and the K = 1, 2, 4, 8 sets of each workload."""
    br = {"ctrl": {"seed_agent": -1, "rng_key": "crn", "workload": "intervention"},
          **{f"b{k}": {"seed_agent": k, "rng_key": "crn", "workload": "intervention"}
             for k in range(1, 8)},
          **{f"r{j}": {"seed_agent": a.replicate_intervention, "rng_key": f"rep{j}",
                       "workload": "replicate"} for j in range(8)}}
    order = {"int": ["ctrl"] + [f"b{k}" for k in range(1, 8)],
             "rep": [f"r{j}" for j in range(8)]}
    sets = {w: {k: order[w][:k] for k in (1, 2, 4, 8)} for w in WORKLOADS}
    return br, sets


def worlds(a):
    """World-size axis (X1.4): 30 and 111 agents from the same profile file, plus a bigger
    world of distinct profiles. OASIS's bundled files hold at most 111 distinct people (the two
    196-row group_polarization files are the same 184 users with different stances), and
    duplicated profiles would inflate cross-branch prefix sharing, so the big world needs its own
    profile file (generated or external) and is left out until one is given."""
    w = {"w111": {"n_agents": 111, "seed": 7}, "w30": {"n_agents": 30, "seed": 7}}
    if a.big_agents:
        if not a.big_profiles:
            raise SystemExit("--big-agents needs --big-profiles (distinct profiles, no duplicates)")
        w[f"w{a.big_agents}"] = {"n_agents": a.big_agents, "seed": 7, "profiles": a.big_profiles}
    return w


CROSS_CLIENT = {"apply-order": "fixed", "rng": "keyed"}
SPEC_CLIENT = {"apply-order": "stock", "rng": "global", "log-rng": True, "db-snapshots": True,
               "log-contexts": True, "preprefill": "alt"}


def base(name, a):
    br, _ = branch_sets(a)
    return {
        "name": name,
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "server_python": "$HOME/envs/mw-smallville/bin/python",
        "proxy_python": "$HOME/envs/mw-smallville/bin/python",
        "client_python": "$HOME/envs/oasis-client/bin/python",
        "profiles": "$OASIS_DIR/data/twitter_dataset/anonymous_topic_200_1h/False_Business_0.csv",
        "steps": a.steps, "warmup_steps": 3,
        "worlds": worlds(a),
        "branches": br,
        "client": CROSS_CLIENT,
        # job.sh asks for 16 cores: 3 for SGLang (tokenizer, scheduler, detokenizer), 1 for
        # the proxy, 12 for up to 8 OASIS clients
        "cpu": {"server": 3, "proxy": 1},
        "server": {
            # triton on every arm: of the deterministic backends only triton and fa3 keep the
            # radix cache (server_args.py RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND), and
            # the fidelity pair may differ from the timing arms only by the deterministic flag.
            # flashinfer fits on the full A100 but would turn the radix cache off in the det
            # block; timing_pilot prices the difference.
            "attention-backend": "triton", "mem-fraction-static": 0.88,  # ~420k KV tokens
            "context-length": a.context_length,
            "chunked-prefill-size": 4096,  # deterministic triton needs a multiple of 4096
            "cuda-graph-max-bs": 256,  # SGLang's A100-80GB default; K = 8 runs ~900 calls
            "tool-call-parser": "qwen25", "random-seed": 0,
            "enable-metrics": True, "enable-cache-report": True, "decode-log-interval": 1,
            "schedule-policy": "fcfs"},
        "deadline_margin_s": 900,
    }


class Arms:
    """Emits one arm per workload; --replicate-arms limits which families get a replicate copy."""

    def __init__(self, a):
        _, self.sets = branch_sets(a)
        self.rep = None if a.replicate_arms == "all" else set(a.replicate_arms.split(","))

    def __call__(self, fam, k, layout, flush, repeat=0, world="w111", wl=WORKLOADS, **kw):
        out = []
        for w in wl:
            if w == "rep" and self.rep is not None and fam not in self.rep:
                continue
            branches = self.sets[w][k] if isinstance(k, int) else [self.sets[w][8][i] for i in k]
            out.append({"do": "arm", "name": f"{fam}_{w}", "family": fam,
                        "workload": {"int": "intervention", "rep": "replicate"}[w],
                        "world": world, "branches": branches, "layout": layout,
                        "flush": flush, "repeat": repeat, **kw})
        return out


def timing_pilot(a):
    p, A = base("timing_pilot", a), Arms(a)
    p["worlds"]["w111"]["warmup_steps"] = 1
    big = f"w{a.big_agents}" if a.big_agents else None
    if big:
        p["worlds"][big]["warmup_steps"] = 1
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "probe"},
            {"do": "warmup", "world": "w111"},
            *A("iso", 1, "sequential", "each", steps=2),
            *A("k2", 2, "concurrent", "before", steps=2),
            *A("k8", 8, "concurrent", "before", steps=1, wl=("int",)),
            {"do": "calibrate", "args": ["--lengths", "1024,4096", "--fractions", "0,0.9",
                                         "--batches", "1,16", "--contexts", "2048",
                                         "--reps", "1"]}]},
        # big world: seconds per branch-step and whether its client binds (client_bound)
        *([{"id": "big", "items": [
            {"do": "warmup", "world": big},
            *A("iso_big", 1, "sequential", "each", steps=1, world=big, wl=("int",)),
            *A("k2_big", 2, "concurrent", "before", steps=1, world=big, wl=("int",))]}]
          if big else []),
        {"id": "prio", "server": {"enable-priority-scheduling": True},
         "proxy_priority": "barrier", "items": [
            {"do": "probe"}, *A("k2_prio", 2, "concurrent", "before", steps=1, wl=("int",))]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            {"do": "probe"}, *A("k2_lpm", 2, "concurrent", "before", steps=1, wl=("int",))]},
        {"id": "flashinfer", "server": {"attention-backend": "flashinfer"}, "items": [
            *A("k2_fi", 2, "concurrent", "before", steps=1, wl=("int",))]},
    ]
    return p


def cross_job1(a):
    p, A = base("cross_job1", a), Arms(a)
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "warmup", "world": "w111"},
        *A("iso", 4, "sequential", "each", repeat=0),        # A  (baseline a)
        *A("k4", 4, "concurrent", "before", repeat=0),       # B
        *A("k2", 2, "concurrent", "before"),
        *A("k8", 8, "concurrent", "before"),
        *A("iso_rest", [4, 5, 6, 7], "sequential", "each"),  # baseline a for K = 8
        *A("seq_noflush", 4, "sequential", "before"),        # baseline b
        *A("k4", 4, "concurrent", "before", repeat=1),       # B
        *A("iso", 4, "sequential", "each", repeat=1),        # A
        {"do": "calibrate"},
    ]}]
    return p


def cross_job2(a):
    p, A = base("cross_job2", a), Arms(a)
    big = f"w{a.big_agents}" if a.big_agents else None
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "warmup", "world": "w111"},
            {"do": "warmup", "world": "w30"},
            *A("k4_fcfs", 4, "concurrent", "before", repeat=0),     # A
            {"do": "replay", "n": 200},
            # world-size axis (X1.4): 30, 111 and the big world
            *A("iso30", 4, "sequential", "each", world="w30"),
            *A("k4_30", 4, "concurrent", "before", world="w30")]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            *A("k4_lpm", 4, "concurrent", "before", repeat=0),      # B
            *A("k4_lpm", 4, "concurrent", "before", repeat=1)]},    # B
        {"id": "fcfs2", "items": [
            *A("k4_fcfs", 4, "concurrent", "before", repeat=1)]},   # A
        # the big world's client (one asyncio loop, sqlite, 100 ms polling) may bind before the
        # GPU; analyze.py flags client_bound per arm
        *([{"id": "big", "items": [
            {"do": "warmup", "world": big},
            *A(f"iso{a.big_agents}", 4, "sequential", "each", world=big),
            *A(f"k4_{a.big_agents}", 4, "concurrent", "before", world=big)]}] if big else []),
        {"id": "prio", "server": {"enable-priority-scheduling": True}, "items": [
            {"do": "proxy_config", "name": "priority_barrier", "config": {"priority": "barrier"}},
            *A("k4_prio", 4, "concurrent", "before"),
            {"do": "proxy_config", "name": "priority_none", "config": {"priority": "none"}},
            *A("k4_prio_control", 4, "concurrent", "before")]},
        {"id": "det", "server": {"enable-deterministic-inference": True}, "items": [
            *A("det_iso", 1, "sequential", "each"),
            *A("det_k4", 4, "concurrent", "before")]},
        {"id": "fcfs3", "items": [  # optional (X1.8): dropped first by the deadline guard
            *A("k4_stagger", 4, "staggered", "before", stagger_steps=1)]},
    ]
    return p


def speculation(a):
    p = base("speculation", a)
    p["client"] = SPEC_CLIENT
    p["branches"]["b0"] = {"seed_agent": 0}
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "probe"},
        {"do": "arm", "name": "spec", "world": "w111", "branches": ["b0"],
         "layout": "sequential", "flush": "before", "repeat": 0, "stock": True, "steps": 10},
        {"do": "replay", "n": 200}]}]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--context-length", type=int, default=32768)
    ap.add_argument("--replicate-arms", default="all",
                    help="arm families that also run on the replicate workload, comma-separated "
                         "(e.g. iso,k2,k4,k8,iso_rest,seq_noflush), or 'all'")
    ap.add_argument("--replicate-intervention", type=int, default=1,
                    help="the agent whose seed post the replicates share")
    ap.add_argument("--big-agents", type=int,
                    help="agents in the big world of the world-size axis (set after timing_pilot)")
    ap.add_argument("--big-profiles",
                    help="profile CSV with at least --big-agents distinct profiles")
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "plans"), exist_ok=True)
    for f in (timing_pilot, cross_job1, cross_job2, speculation):
        with open(os.path.join(HERE, "plans", f"{f.__name__}.json"), "w") as fh:
            json.dump(f(a), fh, indent=1)
        print("wrote", f"plans/{f.__name__}.json")


if __name__ == "__main__":
    main()
