"""Does grouping branches by seed distance raise reuse across branches? (Appendix D.3, Table 20)

Reads one pilot directory (orchestrate.py output) whose world has a follow graph
(run_sim.py --follow-graph) and whose arms are the isolated reference `iso*` over every branch
plus concurrent group arms `<grouping><i>_int` (follow_graph.py plan: `near0_int`, `far1_int`,
...). Per block, three answers:

  spread    does the follow graph steer the rumour at all? In the isolated arm, per seeder
            branch b<k> against ctrl: the step at which each agent's prompt first differs from
            ctrl's, by the agent's exposure distance from k (follow_graph.exposure_dist). If
            distance 1 diverges before distance 3, the graph sets who is touched first, and
            seeds close together touch the same agents.
  offline   pairwise cross-branch overlap in the isolated arm, by seed distance and step
            (no server effects): identical prompts (exact-cache territory) and the cross-branch
            gain, the shared prefix with the other branch's prompt for the same agent beyond
            what the branch's own previous prompt already shares (its own cache), in characters
            of the rendered messages as a fraction of the prompt. Then summed over the pairs that
            each grouping puts together.
  online    what the server got: for every grouping, per step, the cached prompt tokens of the
            group arms minus the cached tokens of the same branches in the isolated arm (each
            branch alone: own cache only). That excess is reuse across branches. Also the walls
            (group makespans summed, against the same branches' isolated spans) and same work
            (every prompt identical to the isolated arm's, else the comparison is void).

Usage: python branchserve/group_reuse.py <pilot dir> [--json OUT] (default <pilot>/group_reuse.json)
"""
import argparse
import collections
import glob
import gzip
import hashlib
import itertools
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import follow_graph  # noqa: E402

GROUP_ARM = re.compile(r"^(?P<grouping>[a-z]+?)(?P<i>\d+)_int$")
INF = float("inf")


# ----------------------------------------------------------------------------- loading

def _rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", errors="replace") as f:
        for line in f:
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _last_run(rows):
    """Only the last run of a sim counts (a container restart appends a fresh run: the step
    number goes backwards), as in crossover.py."""
    rows = list(rows)
    start, prev = 0, None
    for i, r in enumerate(rows):
        st = r.get("step")
        if st is None:
            continue
        if prev is not None and st < prev:
            start = i
        prev = st
    return rows[start:]


def _by_sim(bdir, sub):
    out = {}
    paths = glob.glob(os.path.join(bdir, sub, "*.jsonl.gz")) + glob.glob(os.path.join(bdir, sub, "*.jsonl"))
    for p in sorted(paths):  # a plain file after its .gz (orchestrate appends after a restart)
        sim = os.path.basename(p).split(".jsonl")[0]
        out[sim] = _last_run(itertools.chain(out.get(sim, []), _rows(p)))
    return out


def render(messages):
    """The prompt as one string, message by message (a stand-in for the token sequence: two
    prompts share a prefix here iff their messages do)."""
    return "\n".join(json.dumps(m, sort_keys=True, ensure_ascii=False) for m in messages or [])


def lcp(a, b):
    """Longest common prefix length, by binary search on slice equality (C-speed compares)."""
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


class Block:
    def __init__(self, bdir):
        self.dir = bdir
        self.calls = {}  # sim -> {(agent, step, call): {"text", "sha", "pt", "ct"}}
        for sim, rows in _by_sim(bdir, "calls").items():
            d = {}
            for r in rows:
                if r.get("kind") != "call" or r.get("status") != 200 or r.get("agent") is None:
                    continue
                text = render((r.get("request") or {}).get("messages"))
                u = r.get("usage") or {}
                d[(int(r["agent"]), int(r["step"]), int(r.get("call") or 0))] = {
                    "text": text, "sha": hashlib.sha256(text.encode()).hexdigest()[:16],
                    "pt": u.get("prompt_tokens") or 0,
                    "ct": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}
            self.calls[sim] = d
        self.steps = {}  # sim -> step -> (start, end), LLM steps only
        for sim, rows in _by_sim(bdir, "steps").items():
            self.steps[sim] = {r["step"]: (r["m_start"], r["m_end"]) for r in rows
                               if r.get("n_llm", 0) and r.get("m_end") is not None}
        self.meta = {}
        for p in glob.glob(os.path.join(bdir, "sim_meta", "*.json")):
            with open(p) as f:
                self.meta[os.path.basename(p)[:-5]] = json.load(f)

    def arms(self):
        """'<name>.r<rep>' -> {branch: sim}, warm-up excluded."""
        out = collections.defaultdict(dict)
        for sim in set(self.calls) | set(self.steps):
            if sim.startswith("warmup."):
                continue
            arm, _, br = sim.rpartition(".")
            out[arm][br] = sim
        return dict(out)

    def graph(self, pilot):
        """(n, edges, spec) from the warm-up's sim meta (this block's, else any block's)."""
        metas = [m for s, m in self.meta.items() if s.startswith("warmup.")]
        if not metas:
            for p in glob.glob(os.path.join(pilot, "*", "sim_meta", "warmup.*.json")):
                with open(p) as f:
                    metas.append(json.load(f))
        for m in metas:
            fo = m.get("follows")
            if fo and fo.get("list") is not None:
                return m["n_agents"], [tuple(e) for e in fo["list"]], fo.get("spec")
        return None

    def seeds(self):
        """branch -> seed agent, from any sim's meta (-1: no intervention)."""
        out = {}
        for s, m in self.meta.items():
            if not s.startswith("warmup.") and m.get("seed_agent") is not None:
                out[s.rpartition(".")[2]] = int(m["seed_agent"])
        return out

    def warmup_last(self):
        """agent -> the warm-up's last-step prompt text (each branch's own cache at the fork)."""
        out = {}
        for sim, d in self.calls.items():
            if sim.startswith("warmup."):
                last = {}
                for (a, st, c), v in d.items():
                    if a not in last or (st, c) > last[a][0]:
                        last[a] = ((st, c), v["text"])
                out = {a: t for a, (_, t) in last.items()}
        return out


# ----------------------------------------------------------------------------- the three answers

def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def spread(blk, iso, seeds, expo, fork):
    """Per exposure distance from the seed: agents, mean first-divergence step after the fork,
    share diverged by fork+0, +1, +2 (fork = the first LLM step after the intervention)."""
    ctrl = blk.calls.get(iso.get("ctrl"))
    if not ctrl:
        return None
    rows = collections.defaultdict(list)  # distance -> [first divergence offset or None]
    for br, sim in iso.items():
        k = seeds.get(br, -1)
        if k < 0 or sim not in blk.calls:
            continue
        mine = blk.calls[sim]
        first = {}
        for key in sorted(set(mine) & set(ctrl), key=lambda x: (x[1], x[0], x[2])):
            a, st, _ = key
            if a not in first:
                first[a] = None
            if first[a] is None and mine[key]["sha"] != ctrl[key]["sha"]:
                first[a] = st - fork
        for a, off in first.items():
            d = expo[k][a] if a < len(expo[k]) else INF
            rows["unreachable" if d == INF else str(int(d))].append(off)
    out = {}
    for d in sorted(rows, key=lambda x: (x == "unreachable", int(x) if x.isdigit() else 0)):
        offs = rows[d]
        out[d] = {"agent_branches": len(offs),
                  "mean_first_divergence": _mean([o for o in offs if o is not None]),
                  "never_diverged": sum(o is None for o in offs),
                  **{f"diverged_by_+{t}": round(sum(o is not None and o <= t for o in offs) / len(offs), 3)
                     for t in range(3)}}
    return out


def pair_overlap(blk, sim_r, sim_d, warm):
    """Receiver sim_r, donor sim_d, per step: identical prompts and cross-branch gain (chars)."""
    r, d = blk.calls[sim_r], blk.calls[sim_d]
    prev = {}  # agent -> the receiver's previous prompt (own cache)
    per = collections.defaultdict(lambda: {"n": 0, "identical": 0, "chars": 0, "cross": 0, "own": 0, "gain": 0})
    for key in sorted(r, key=lambda x: (x[1], x[2], x[0])):
        a, st, _ = key
        p = r[key]["text"]
        own = lcp(p, prev.get(a, warm.get(a, "")))
        prev[a] = p
        if key not in d:
            continue
        q = d[key]["text"]
        cross = lcp(p, q)
        s = per[st]
        s["n"] += 1
        s["identical"] += p == q
        s["chars"] += len(p)
        s["cross"] += cross
        s["own"] += own
        s["gain"] += max(0, cross - own)
    return per


def offline(blk, iso, seeds, und, warm, groupings):
    seeders = sorted(b for b in iso if seeds.get(b, -1) >= 0 and iso[b] in blk.calls)
    pairs = {}
    for j, k in itertools.combinations(seeders, 2):
        tot = collections.defaultdict(lambda: collections.Counter())
        for rcv, don in ((j, k), (k, j)):
            for st, s in pair_overlap(blk, iso[rcv], iso[don], warm).items():
                tot[st].update(s)
        steps = {}
        for st in sorted(tot):
            s = tot[st]
            steps[st] = {"identical": round(s["identical"] / s["n"], 3) if s["n"] else None,
                         "cross_prefix": round(s["cross"] / s["chars"], 3) if s["chars"] else None,
                         "own_prefix": round(s["own"] / s["chars"], 3) if s["chars"] else None,
                         "gain": round(s["gain"] / s["chars"], 3) if s["chars"] else None,
                         "gain_chars": s["gain"], "chars": s["chars"]}
        dist = und[seeds[j]][seeds[k]]
        pairs[f"{j}-{k}"] = {"seed_dist": None if dist == INF else int(dist), "steps": steps,
                             "gain_total": round(sum(v["gain_chars"] for v in steps.values())
                                                 / max(1, sum(v["chars"] for v in steps.values())), 4)}
    by_dist = collections.defaultdict(lambda: collections.defaultdict(list))
    for p in pairs.values():
        for st, v in p["steps"].items():
            by_dist[p["seed_dist"]][st].append(v)
    table = {}
    for dist in sorted(by_dist, key=lambda x: INF if x is None else x):
        table[str(dist)] = {str(st): {"pairs": len(vs), "identical": _mean([v["identical"] for v in vs]),
                                      "gain": _mean([v["gain"] for v in vs])}
                            for st, vs in sorted(by_dist[dist].items())}
    per_grouping = {}
    for g, groups in groupings.items():
        gain = chars = 0
        for grp in groups:
            for j, k in itertools.combinations(sorted(grp), 2):
                p = pairs.get(f"{j}-{k}") or pairs.get(f"{k}-{j}")
                if p:
                    gain += sum(v["gain_chars"] for v in p["steps"].values())
                    chars += sum(v["chars"] for v in p["steps"].values())
        per_grouping[g] = {"pairs_inside_groups": sum(len(grp) * (len(grp) - 1) // 2 for grp in groups),
                           "gain": round(gain / chars, 4) if chars else None}
    return {"pairs": pairs, "by_seed_distance": table, "per_grouping": per_grouping}


def _span(blk, sims):
    st = [v for s in sims for v in blk.steps.get(s, {}).values()]
    return (max(e for _, e in st) - min(s for s, _ in st)) if st else None


def online(blk, arms, iso_name):
    iso = arms[iso_name]
    groupings = collections.defaultdict(list)  # grouping -> [arm name]
    for name in arms:
        m = GROUP_ARM.match(name.rsplit(".", 1)[0])
        if m and not name.startswith("iso"):
            groupings[m["grouping"]].append(name)
    out = {}
    for g, names in sorted(groupings.items()):
        by_step = collections.defaultdict(lambda: collections.Counter())
        same = compared = 0
        wall = iso_wall = 0.0
        groups = []
        for name in sorted(names):
            brs = sorted(arms[name])
            groups.append(brs)
            w = _span(blk, arms[name].values())
            wall += w or 0
            for br in brs:
                gs, isim = arms[name][br], iso.get(br)
                if isim:
                    iso_wall += _span(blk, [isim]) or 0
                gc, ic = blk.calls.get(gs, {}), blk.calls.get(isim, {})
                for key, v in gc.items():
                    st = key[1]
                    by_step[st]["prompt"] += v["pt"]
                    by_step[st]["cached"] += v["ct"]
                    if key in ic:
                        compared += 1
                        same += v["sha"] == ic[key]["sha"]
                        by_step[st]["iso_cached"] += ic[key]["ct"]
        steps = {}
        for st in sorted(by_step):
            c = by_step[st]
            steps[str(st)] = {"prompt_tokens": c["prompt"], "cached": c["cached"], "iso_cached": c["iso_cached"],
                              "cross_branch_tokens": c["cached"] - c["iso_cached"],
                              "hit": round(c["cached"] / c["prompt"], 3) if c["prompt"] else None,
                              "iso_hit": round(c["iso_cached"] / c["prompt"], 3) if c["prompt"] else None}
        cross = sum(v["cross_branch_tokens"] for v in steps.values())
        prompt = sum(v["prompt_tokens"] for v in steps.values())
        out[g] = {"arms": sorted(names), "groups": groups,
                  "same_work": round(same / compared, 4) if compared else None, "compared": compared,
                  "wall_s": round(wall, 1), "iso_wall_s": round(iso_wall, 1),
                  "wall_vs_iso": round(wall / iso_wall, 3) if iso_wall else None,
                  "cross_branch_tokens": cross, "prompt_tokens": prompt,
                  "cross_branch_share": round(cross / prompt, 4) if prompt else None,
                  "steps": steps}
    return out


def block_report(bdir, pilot):
    blk = Block(bdir)
    arms = blk.arms()
    isos = sorted(a for a in arms if a.startswith("iso"))
    if not isos:
        return None
    iso = arms[isos[0]]
    seeds = blk.seeds()
    g = blk.graph(pilot)
    res = {"iso_arm": isos[0], "seeds": {b: seeds.get(b) for b in sorted(iso)}}
    if g:
        n, edges, spec = g
        und, expo = follow_graph.undirected_dist(edges, n), follow_graph.exposure_dist(edges, n)
        res["graph"] = {"spec": spec, "n": n, "edges": len(edges), "sha": follow_graph.sha(edges)}
    else:  # no follow graph: distances undefined, the online numbers still stand
        n = max([m.get("n_agents", 0) for m in blk.meta.values()] or [0])
        und = expo = [[INF] * n for _ in range(n)]
        res["graph"] = None
    firsts = [m.get("first_step") for s, m in blk.meta.items() if not s.startswith("warmup.")]
    fork = (min(f for f in firsts if f is not None) + 1) if any(f is not None for f in firsts) else None
    res["online"] = online(blk, arms, isos[0])
    groupings = {gname: [[seeds[b] for b in grp if b in seeds] for grp in v["groups"]]
                 for gname, v in res["online"].items()}
    groupings_br = {gname: [[b for b in grp] for grp in v["groups"]] for gname, v in res["online"].items()}
    if g and fork is not None:
        res["spread"] = spread(blk, iso, seeds, expo, fork)
    res["offline"] = offline(blk, iso, seeds, und, blk.warmup_last(), groupings_br)
    for gname, groups in groupings.items():
        if g:
            res["online"][gname]["seed_dist_sum"] = follow_graph.cost(groups, und)
    return res


def print_report(name, r):
    print(f"== block {name}: isolated arm {r['iso_arm']}, graph {r['graph']}")
    if r.get("spread"):
        print("  spread (seeder vs ctrl, by exposure distance from the seed):")
        for d, v in r["spread"].items():
            print(f"    dist {d:>11}: {v['agent_branches']:4} agent-branches, first divergence "
                  f"+{v['mean_first_divergence']}, diverged by +0/+1/+2: {v['diverged_by_+0']}/"
                  f"{v['diverged_by_+1']}/{v['diverged_by_+2']}, never {v['never_diverged']}")
    off = r["offline"]
    if off["by_seed_distance"]:
        print("  offline, isolated arm (pairs by seed distance; identical prompts / cross-branch gain per step):")
        for d, steps in off["by_seed_distance"].items():
            cells = "  ".join(f"{st}: {v['identical']}/{v['gain']}" for st, v in steps.items())
            print(f"    seed dist {d}: {cells}")
        for gname, v in off["per_grouping"].items():
            print(f"    grouping {gname}: cross-branch gain inside groups {v['gain']} ({v['pairs_inside_groups']} pairs)")
    for gname, v in r["online"].items():
        steps = "  ".join(f"{st}: {s['iso_hit']}->{s['hit']}" for st, s in v["steps"].items())
        print(f"  online {gname}: groups {v['groups']} (seed distance sum {v.get('seed_dist_sum')}), same work "
              f"{v['same_work']}, cross-branch tokens {v['cross_branch_tokens']} ({v['cross_branch_share']} of prompt), "
              f"wall {v['wall_s']} s vs isolated {v['iso_wall_s']} s ({v['wall_vs_iso']})")
        print(f"    hit per step, isolated -> grouped: {steps}")
    on = r["online"]
    if "near" in on and "far" in on:
        a, b = on["near"], on["far"]
        print(f"  near vs far: cross-branch tokens {a['cross_branch_tokens']} vs {b['cross_branch_tokens']}, "
              f"wall {a['wall_s']} vs {b['wall_s']} s"
              + ("" if a["same_work"] == 1 and b["same_work"] == 1 else "  (same work below 1: walls not comparable)"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pilot")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    out = {}
    for bdir in sorted(glob.glob(os.path.join(a.pilot, "*", "calls"))):
        bdir = os.path.dirname(bdir)
        r = block_report(bdir, a.pilot)
        if r:
            out[os.path.basename(bdir)] = r
            print_report(os.path.basename(bdir), r)
    if not out:
        print(f"no block with an iso* arm under {a.pilot}")
    with open(a.json or os.path.join(a.pilot, "group_reuse.json"), "w") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
