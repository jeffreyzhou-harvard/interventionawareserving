"""Writes the pilot plans from the requirements in docs/cross_branch_pilot_telemetry.md and
docs/speculation_pilot_telemetry.md. Each plan is one job on the `gpu` partition (one full
A100 80 GB, 3-day limit); every compared pair sits inside one job.

Two workloads, each run and reported on its own (Michelle, 2026-11-01):
  intervention  the no-intervention control `ctrl` and interventions b1..b7, all on one shared
                RNG key ("crn": common random numbers), so branches differ only by intervention
  replicate     one intervention (agent R posts at t*) x K replicates r0..r7, each on its own
                RNG key, so branches differ only by sampling noise
Every arm family runs on both workloads (--replicate-arms all); arm names carry the workload
(`k4_int`, `k4_rep`).

Deterministic inference (Michelle, 2026-11-01, README decision 4): SGLang 0.5.10 uses the request
seed only with --enable-deterministic-inference, so every cross-branch server runs deterministic
(base()): seeds take effect, a branch does the same work alone and alongside others (analyze.py's
same_work must show no divergence; any is a bug), and the shared "crn" key covers the model's
sampling too. Normal-mode servers appear only where named: timing_pilot's k2_normal (the
deterministic slowdown at K = 2) and flashinfer arm, cross_job1's realism block (iso vs K = 4 on a
normal server, both workloads), and the speculation run (stock order and global RNG, so its
content depends on timing anyway).

Priority arms are deferred (Michelle, 2026-11-01, README decision 5): the proxy's admission-time
rule (1000 - calls in flight) favours new bursts over stragglers, so it is not run. analyze.py
gives instead an offline upper bound on what a perfect barrier-aware priority could save (gain 2).

Stages (Michelle, 2026-11-01): every arm runs on the 30-agent world first, then on the larger
ones. `--world N` sets the world of the stage's suite, written to plans/w<N>/:
  timing_pilot  1-2 steps per arm: seconds per branch-step for both workloads and at K = 8,
                K = 2 in normal mode (the deterministic slowdown), probe.py on the fcfs and
                lpm servers, one normal-mode flashinfer arm to price triton
  cross_job1    fcfs: isolated baseline (a), sequential no-flush baseline (b), concurrent
                K = 2, 4, 8, repeats of (a) and K = 4 in ABBA order, calibration sweep; then
                the realism block: iso and K = 4 on a normal (non-deterministic) server
  cross_job2    fcfs vs lpm (ABBA), logprob-overhead replay, staggered start. (The separate deterministic fidelity pair is gone: every
                cross-branch arm is deterministic now, and cross_job1 holds the normal pair.)
  speculation   stock apply order and global RNG, 10 LLM steps, DB snapshots, platform log,
                RNG states, contexts, live pre-prefill on alternate steps (R4.4)
and plans/size_axis.json (stage 2) runs iso and K = 4 on every world size in one job (X1.4).

Every world is cut from one generated persona set (gen_profiles.py): world n reads
$PROFILES_DIR/profiles_<n>.csv. Paths use $HOME, $OASIS_DIR and $PROFILES_DIR, expanded on the
node by orchestrate.py.

Usage: python make_plans.py [--world 30] [--sizes 30,111] [--big-agents N] [--steps 8]
                            [--context-length 32768] [--replicate-arms all]
                            [--replicate-intervention 1]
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


def sizes(a):
    s = {a.world, *(int(x) for x in a.sizes.split(",") if x)}
    if a.big_agents:
        s.add(a.big_agents)
    return sorted(s)


def worlds(a):
    """One world per size, each the first n personas of the generated set (nested worlds, so
    persona content does not change with size). The seed agents b1..b7 and the replicates'
    agent must exist in the smallest world."""
    return {f"w{n}": {"n_agents": n, "seed": 7, "profiles": f"$PROFILES_DIR/profiles_{n}.csv"}
            for n in sizes(a)}


NORMAL = {"enable-deterministic-inference": False}
# stable-ids / stable-sample (2026-11-01): the seed post shifted every later id agents see
# (posts, comments, like_ids, ...) and reshuffled every user's random recsys draw, so branches
# stopped sharing prompts after one step; README decision 3
CROSS_CLIENT = {"apply-order": "fixed", "rng": "keyed", "stable-ids": True, "stable-sample": True}
SPEC_CLIENT = {"apply-order": "stock", "rng": "global", "log-rng": True, "db-snapshots": True,
               "log-contexts": True, "preprefill": "alt"}


def base(name, a):
    br, _ = branch_sets(a)
    return {
        "name": name,
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        # node-local copies or the NFS envs, chosen by job.sh (pack_stage.sh)
        "server_python": "$MW_SGL_ENV/bin/python",
        "proxy_python": "$MW_SGL_ENV/bin/python",
        "client_python": "$MW_CLIENT_ENV/bin/python",
        "profiles": f"$PROFILES_DIR/profiles_{a.world}.csv",
        "steps": a.steps, "warmup_steps": 3,
        "worlds": worlds(a),
        "branches": br,
        "client": CROSS_CLIENT,
        # job.sh asks for 16 cores: 3 for SGLang (tokenizer, scheduler, detokenizer), 1 for
        # the proxy, 12 for up to 8 OASIS clients
        "cpu": {"server": 3, "proxy": 1},
        "server": {
            # deterministic everywhere (see the module docstring); normal-mode blocks set it
            # False. It switches the sampler to pytorch (the seed then counts), uses
            # batch-invariant triton kernels and turns piecewise CUDA graphs off.
            "enable-deterministic-inference": True,
            # triton on every arm: of the deterministic backends only triton and fa3 keep the
            # radix cache (server_args.py RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND), and
            # normal-mode arms may differ from the others only by the deterministic flag.
            # flashinfer would turn the radix cache off in deterministic mode; timing_pilot
            # prices it in normal mode.
            "attention-backend": "triton", "mem-fraction-static": 0.88,  # ~420k KV tokens
            "context-length": a.context_length,
            "chunked-prefill-size": 4096,  # deterministic triton needs a multiple of 4096
            "cuda-graph-max-bs": 256,  # SGLang's A100-80GB default; K = 8 x 111 agents ~900
            "tool-call-parser": "qwen25", "random-seed": 0,
            "enable-metrics": True, "enable-cache-report": True, "decode-log-interval": 1,
            "schedule-policy": "fcfs"},
        "deadline_margin_s": 900,
    }


class Arms:
    """Emits one arm per workload; --replicate-arms limits which families get a replicate copy."""

    def __init__(self, a):
        _, self.sets = branch_sets(a)
        self.world = f"w{a.world}"
        self.rep = None if a.replicate_arms == "all" else set(a.replicate_arms.split(","))

    def __call__(self, fam, k, layout, flush, repeat=0, world=None, wl=WORKLOADS, **kw):
        out = []
        for w in wl:
            if w == "rep" and self.rep is not None and fam not in self.rep:
                continue
            branches = self.sets[w][k] if isinstance(k, int) else [self.sets[w][8][i] for i in k]
            out.append({"do": "arm", "name": f"{fam}_{w}", "family": fam,
                        "workload": {"int": "intervention", "rep": "replicate"}[w],
                        "world": world or self.world, "branches": branches, "layout": layout,
                        "flush": flush, "repeat": repeat, **kw})
        return out


def timing_pilot(a):
    p, A, W = base("timing_pilot", a), Arms(a), f"w{a.world}"
    p["worlds"][W]["warmup_steps"] = 1
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "probe"},
            {"do": "warmup", "world": W},
            *A("iso", 1, "sequential", "each", steps=2),
            *A("k2", 2, "concurrent", "before", steps=2),
            *A("k8", 8, "concurrent", "before", steps=1, wl=("int",)),
            {"do": "calibrate", "args": ["--lengths", "1024,4096", "--fractions", "0,0.9",
                                         "--batches", "1,16", "--contexts", "2048",
                                         "--reps", "1"]}]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            {"do": "probe"}, *A("k2_lpm", 2, "concurrent", "before", steps=1, wl=("int",))]},
        # the deterministic slowdown: k2 above against the same arm on a normal server
        {"id": "normal", "server": NORMAL, "items": [
            *A("k2_normal", 2, "concurrent", "before", steps=2)]},
        {"id": "flashinfer", "server": {**NORMAL, "attention-backend": "flashinfer"}, "items": [
            *A("k2_fi", 2, "concurrent", "before", steps=1, wl=("int",))]},
    ]
    return p


def cross_job1(a):
    p, A = base("cross_job1", a), Arms(a)
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "warmup", "world": f"w{a.world}"},
        *A("iso", 4, "sequential", "each", repeat=0),        # A  (baseline a)
        *A("k4", 4, "concurrent", "before", repeat=0),       # B
        *A("k2", 2, "concurrent", "before"),
        *A("k8", 8, "concurrent", "before"),
        *A("iso_rest", [4, 5, 6, 7], "sequential", "each"),  # baseline a for K = 8
        *A("seq_noflush", 4, "sequential", "before"),        # baseline b
        *A("k4", 4, "concurrent", "before", repeat=1),       # B
        *A("iso", 4, "sequential", "each", repeat=1),        # A
        {"do": "calibrate"},
    ]}, {"id": "normal", "server": NORMAL, "items": [  # realism: does the gain survive?
        *A("iso_normal", 4, "sequential", "each"),
        *A("k4_normal", 4, "concurrent", "before"),
    ]}]
    return p


def cross_job2(a):
    p, A = base("cross_job2", a), Arms(a)
    p["blocks"] = [
        {"id": "fcfs", "items": [
            {"do": "warmup", "world": f"w{a.world}"},
            *A("k4_fcfs", 4, "concurrent", "before", repeat=0),     # A
            {"do": "replay", "n": 200}]},
        {"id": "lpm", "server": {"schedule-policy": "lpm"}, "items": [
            *A("k4_lpm", 4, "concurrent", "before", repeat=0),      # B
            *A("k4_lpm", 4, "concurrent", "before", repeat=1)]},    # B
        {"id": "fcfs2", "items": [
            *A("k4_fcfs", 4, "concurrent", "before", repeat=1)]},   # A
        {"id": "fcfs3", "items": [  # optional (X1.8): dropped first by the deadline guard
            *A("k4_stagger", 4, "staggered", "before", stagger_steps=1)]},
    ]
    return p


def speculation(a):
    p = base("speculation", a)
    p["server"].update(NORMAL)  # stock order and global RNG: timing sets content regardless
    p["client"] = SPEC_CLIENT
    p["branches"]["b0"] = {"seed_agent": 0}
    p["blocks"] = [{"id": "fcfs", "items": [
        {"do": "probe"},
        {"do": "arm", "name": "spec", "world": f"w{a.world}", "branches": ["b0"],
         "layout": "sequential", "flush": "before", "repeat": 0, "stock": True, "steps": 10},
        {"do": "replay", "n": 200}]}]
    return p


def size_axis(a):
    """Stage 2 (X1.4): iso and K = 4 on every world size, smallest first, in one job; the
    biggest world's client may bind before the GPU (analyze.py flags client_bound)."""
    p, A = base("size_axis", a), Arms(a)
    items = []
    for n in sizes(a):
        items += [{"do": "warmup", "world": f"w{n}"},
                  *A(f"iso{n}", 4, "sequential", "each", world=f"w{n}"),
                  *A(f"k4_{n}", 4, "concurrent", "before", world=f"w{n}")]
    p["blocks"] = [{"id": "fcfs", "items": items}]
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=30, help="world of this stage's suite")
    ap.add_argument("--sizes", default="30,111", help="world sizes of the size-axis plan")
    ap.add_argument("--big-agents", type=int,
                    help="the big world of the size axis (set after the 30- and 111-agent stages)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--context-length", type=int, default=32768)
    ap.add_argument("--replicate-arms", default="all",
                    help="arm families that also run on the replicate workload, comma-separated "
                         "(e.g. iso,k2,k4,k8,iso_rest,seq_noflush), or 'all'")
    ap.add_argument("--replicate-intervention", type=int, default=1,
                    help="the agent whose seed post the replicates share")
    a = ap.parse_args()
    if min(sizes(a)) <= 7:
        raise SystemExit("worlds need more than 7 agents (seed agents b1..b7)")
    d = os.path.join(HERE, "plans", f"w{a.world}")
    os.makedirs(d, exist_ok=True)
    for f in (timing_pilot, cross_job1, cross_job2, speculation):
        with open(os.path.join(d, f"{f.__name__}.json"), "w") as fh:
            json.dump(f(a), fh, indent=1)
        print("wrote", os.path.relpath(os.path.join(d, f"{f.__name__}.json"), HERE))
    with open(os.path.join(HERE, "plans", "size_axis.json"), "w") as fh:
        json.dump(size_axis(a), fh, indent=1)
    print("wrote plans/size_axis.json")


if __name__ == "__main__":
    main()
