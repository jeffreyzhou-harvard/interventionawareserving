#!/usr/bin/env python3
"""Adaptive branch scheduler: capacity-aware group sizing for a forked multi-agent simulation.

Problem. A worker (one SGLang server on one GPU) must run B counterfactual branches of the same simulation from a
shared fork point for S steps. Within a step every branch issues one LLM call per active agent; the same agents act
at the same step in every branch (seeded activation). An agent's prompt is [system | profile | memory | feed]: the
part built before the fork (the "trunk") is identical across branches, the rest diverges as branches drift apart.
Running branches concurrently lets the prefix cache serve the trunk once for the whole group; running them one at
a time (the baseline) recomputes it per branch. But a group's KV working set grows with group size and with the
step (prompts grow with memory), so a group that fits early overflows late and the cache thrashes.

Model. For step s let W_s be one branch's prompt tokens at that step (sum over its calls) and T_s the part shared
with every other branch (the trunk; per call, the longest common prefix with the same agent's prompt in another
branch). A group of K branches running step s together needs about
        M_s(K) = T_s + K * (W_s - T_s)                                     (tokens of KV)
to keep every prefix it will reuse resident. With capacity C (the GPU KV pool times a fill target, plus optionally
the host tier, which a load-back serves far faster than recomputing), the largest group that fits is
        K*_s = max(1, floor((C - T_s) / (W_s - T_s)))          (K*_s = B when W_s - T_s <= 0).

Policy. Groups only split, never merge (merging would need parked branches to catch up): the planned size is the
running minimum k_s = min(K_max, K*_{s0}, ..., K*_s). The schedule is a split tree. The root runs all B branches
together from the fork; when k_s drops below the current group size the group is cut, at that step boundary, into
ceil(size / k_s) near-equal children. Children of one parent run one after another; their members are checkpointed
at the boundary (run_sim --checkpoint-dir) and resume from it (--mode continue). Order:
  dfs  run a child's whole subtree before starting its sibling: the running branches keep their own KV (their
       within-branch reuse) until they finish; a parked sibling resumes with its private prefixes evicted.
  bfs  run every child for one step-segment before any child goes deeper: keeps the step's trunk warm across
       siblings but evicts every branch's private prefixes between its segments.
The trace-driven simulator (kv_sim.py) compares the two, and fixed-K and sequential baselines, on recorded prompts.

Profiles. W_s and T_s come from a profile: per-step means measured on an earlier run of the same workload
(`profile_from_calls`, from analyze_w250_full.py's calls.csv), optionally scaled online by the ratio of observed to
predicted KV use (`replan`).

    python adaptive_sched.py profile --calls calls.csv --out profile.json
    python adaptive_sched.py plan --profile profile.json --branches 63 --pool 431283 --host-ratio 1.5
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field, asdict


# ----------------------------------------------------------------------------- capacity model

@dataclass
class StepProfile:
    step: int
    W: float          # one branch's prompt tokens at this step (sum over its calls)
    T: float          # of which shared with other branches (trunk)
    calls: float = 0  # calls per branch at this step

    @property
    def D(self):
        return max(self.W - self.T, 0.0)


def capacity(pool_tokens, fill=0.9, host_ratio=0.0, host_weight=1.0):
    """Tokens of KV the scheduler may plan for: the GPU pool times a fill target (headroom for in-flight decode
    and fragmentation), plus the host tier (HiCache keeps `host_ratio` x the GPU pool) weighted by `host_weight`
    (1 = treat a host hit like a GPU hit; 0 = ignore the host tier)."""
    return pool_tokens * fill + pool_tokens * host_ratio * host_weight


def k_star(p: StepProfile, C, k_max):
    if p.D <= 0:
        return k_max
    return max(1, min(k_max, int((C - p.T) // p.D) if C > p.T else 1))


def group_sizes(profile, C, k_max):
    """Planned group size per step: running minimum of K*_s (split-only)."""
    out, k = {}, k_max
    for p in sorted(profile, key=lambda p: p.step):
        k = min(k, k_star(p, C, k_max))
        out[p.step] = k
    return out


# ----------------------------------------------------------------------------- split tree

@dataclass
class Segment:
    """One unit of execution: `branches` run concurrently from step `start` (inclusive) for `n` steps."""
    branches: list
    start: int
    n: int
    depth: int = 0
    children: list = field(default_factory=list)

    @property
    def end(self):
        return self.start + self.n  # exclusive


def chunk(xs, parts):
    """Split xs into `parts` contiguous near-equal pieces (sizes differ by at most one)."""
    q, r = divmod(len(xs), parts)
    out, i = [], 0
    for j in range(parts):
        n = q + (1 if j < r else 0)
        out.append(xs[i:i + n])
        i += n
    return out


def split(branches, steps, sizes):
    """One scheduling decision for a group about to run `steps` (ascending): how many leading steps it can run
    together (while the planned size >= the group's size), and, if it cannot finish together, the partition of
    its branches for the rest. Returns (n, children, rest_steps); children is [] when the group finishes."""
    n = 0
    while n < len(steps) and sizes[steps[n]] >= len(branches):
        n += 1
    rest = steps[n:]
    if not rest:
        return n, [], []
    parts = max(2, math.ceil(len(branches) / sizes[rest[0]])) if len(branches) > 1 else 1
    return n, chunk(list(branches), min(parts, len(branches))), rest


def build_tree(branches, steps, sizes, depth=0):
    """branches: ordered list (adjacent = grouped together first); steps: the LLM steps to run, ascending;
    sizes: step -> planned group size. Returns the root Segment (n may be 0 when it must split at once)."""
    if not steps:
        return None
    n, children, rest = split(branches, steps, sizes)
    seg = Segment(list(branches), steps[0], n, depth)
    if len(branches) == 1 and rest:  # a single branch always runs (size 1 is the floor)
        seg.n, rest, children = len(steps), [], []
    seg.children = [build_tree(c, rest, sizes, depth + 1) for c in children]
    return seg


def order(root, how="dfs"):
    """Flatten the tree into the execution order of non-empty segments."""
    if root is None:
        return []
    if how == "dfs":
        out = [root] if root.n else []
        for c in root.children:
            out += order(c, "dfs")
        return out
    if how == "bfs":  # level by level: every sibling runs its segment before any goes deeper
        out, level = [], [root]
        while level:
            out += [s for s in level if s.n]
            level = [c for s in level for c in s.children]
        return out
    raise ValueError(how)


def plan(profile, branches, pool_tokens, fill=0.9, host_ratio=0.0, host_weight=1.0, k_max=None, how="dfs",
         capacity_tokens=None):
    """Full schedule for one worker. Returns {sizes, capacity, segments: [{branches, start, n, depth}]}.
    capacity_tokens overrides the capacity model (e.g. a capacity calibrated by kv_sim against a measured run)."""
    C = capacity_tokens if capacity_tokens is not None else capacity(pool_tokens, fill, host_ratio, host_weight)
    k_max = k_max or len(branches)
    sizes = group_sizes(profile, C, k_max)
    steps = sorted(sizes)
    root = build_tree(list(branches), steps, sizes)
    segs = order(root, how)
    return {"capacity_tokens": C, "k_max": k_max, "order": how, "sizes": sizes,
            "segments": [{"branches": s.branches, "start": s.start, "n": s.n, "depth": s.depth} for s in segs]}


def fixed_k_plan(branches, steps, k):
    """Baseline: groups of k run the whole horizon one group after another (k=1: sequential)."""
    return {"order": "fixed", "k": k, "segments": [{"branches": g, "start": steps[0], "n": len(steps), "depth": 0}
                                                    for g in chunk(list(branches), math.ceil(len(branches) / k))]}


def check(schedule, branches, steps):
    """Every branch runs every step exactly once, in step order, and segments respect their dependencies
    (a branch's segment starts where its previous one ended)."""
    nxt = {b: steps[0] for b in branches}
    for s in schedule["segments"]:
        for b in s["branches"]:
            if nxt[b] != s["start"]:
                raise AssertionError(f"branch {b}: segment starts at {s['start']}, expected {nxt[b]}")
            nxt[b] = s["start"] + s["n"]
    end = steps[-1] + 1
    bad = {b: v for b, v in nxt.items() if v != end}
    if bad:
        raise AssertionError(f"branches not run to the end: {bad}")
    return True


def replan(profile, observed_peak_tokens, predicted_peak_tokens, from_step):
    """Online correction: scale W and T for steps >= from_step by observed/predicted KV use of the last segment
    (e.g. peak num_used_tokens from the server's metrics against M_s(K))."""
    f = observed_peak_tokens / max(predicted_peak_tokens, 1)
    return [StepProfile(p.step, p.W * f, p.T * f, p.calls) if p.step >= from_step else p for p in profile]


# ----------------------------------------------------------------------------- profiles

def profile_from_calls(path, trunk_col="lcp_ctrl"):
    """Per-step W and T from analyze_w250_full.py's calls.csv: W = mean over branches of the branch's prompt tokens
    at the step; T = mean over branches of the tokens shared with the control branch (trunk_col=lcp_ctrl) or with
    the most similar other branch (lcp_other, an upper bound)."""
    per = defaultdict(lambda: [0, 0, 0])  # (step, branch) -> [prompt tokens, shared tokens, calls]
    with open(path) as f:
        for r in csv.DictReader(f):
            k = (int(r["step"]), r["branch"])
            per[k][0] += int(r["prompt_tokens"] or 0)
            per[k][1] += int(float(r[trunk_col])) if r.get(trunk_col) not in (None, "") else int(r["prompt_tokens"] or 0) if r["branch"] == "ctrl" else 0
            per[k][2] += 1
    by_step = defaultdict(list)
    for (s, b), v in per.items():
        by_step[s].append(v)
    return [StepProfile(s, sum(v[0] for v in vs) / len(vs), sum(v[1] for v in vs) / len(vs),
                        sum(v[2] for v in vs) / len(vs)) for s, vs in sorted(by_step.items())]


def load_profile(path):
    return [StepProfile(**p) for p in json.load(open(path))["steps"]]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("--calls", required=True)
    p.add_argument("--trunk", default="lcp_ctrl", choices=["lcp_ctrl", "lcp_other"])
    p.add_argument("--out", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--profile", required=True)
    q.add_argument("--branches", type=int, required=True)
    q.add_argument("--pool", type=int, required=True, help="GPU KV pool, tokens (SGLang max_total_num_tokens)")
    q.add_argument("--fill", type=float, default=0.9)
    q.add_argument("--host-ratio", type=float, default=0.0)
    q.add_argument("--host-weight", type=float, default=1.0)
    q.add_argument("--k-max", type=int)
    q.add_argument("--order", default="dfs", choices=["dfs", "bfs"])
    q.add_argument("--capacity-tokens", type=float, help="override the capacity model (calibrated capacity)")
    a = ap.parse_args()
    if a.cmd == "profile":
        prof = profile_from_calls(a.calls, a.trunk)
        json.dump({"source": a.calls, "trunk": a.trunk, "steps": [asdict(x) for x in prof]}, open(a.out, "w"),
                  indent=1)
        for x in prof:
            print(f"step {x.step}: W {x.W:9.0f}  T {x.T:9.0f}  D {x.D:9.0f}  calls {x.calls:.1f}")
    else:
        prof = load_profile(a.profile)
        br = [f"b{i}" for i in range(a.branches)]
        sch = plan(prof, br, a.pool, a.fill, a.host_ratio, a.host_weight, a.k_max, a.order, a.capacity_tokens)
        check(sch, br, sorted(sch["sizes"]))
        print(f"capacity {sch['capacity_tokens']:.0f} tokens; group size by step: {sch['sizes']}")
        for s in sch["segments"]:
            print(f"{'  ' * s['depth']}{len(s['branches']):3d} branches  steps {s['start']}..{s['start'] + s['n'] - 1}")


if __name__ == "__main__":
    main()
