"""Follow graph for the OASIS rumour workload, and grouping of seeder branches by graph distance.

Why: branch b<k> is "agent k posts the rumour at t*". Two branches send identical prompts for an
agent only until that agent sees something either seed touched, so how much two branches can
share depends on how much their seeds' audiences overlap. With a follow graph, a post reaches the
poster's followers first, then the followers of whoever reposts or quotes it, so seeds that are
close in the graph should have overlapping audiences, and branches whose seeds are close should
share more when run together. Before 2026-11-21 every world had no follow graph at all:
OASIS ca8caa5's generate_twitter_agent_graph ignores the profiles' following_agentid_list, so
the only channels were the random recommender and comments, and "which agent seeds it" barely
mattered (docs/midterm_report_sections.md §3). run_sim.py --follow-graph seeds one.

Graph specs (run_sim.py --follow-graph, modal_oasis.py --follow-graph):
  none                      no follows (the behaviour of every earlier run)
  profile                   the profiles' following_agentid_list (gen_profiles.py: uniform random,
                            mean out-degree 7), restricted to the world's agents
  ring:k=4,p=0.1,seed=7     directed Watts-Strogatz: agent i follows its k nearest ring neighbours
                            (k/2 on each side); each edge is rewired to a uniform random followee
                            with probability p. Ring distance gives near and far seeds in a small
                            world; p adds the shortcuts real graphs have
Edges are (follower, followee) pairs of agent ids (OASIS user_id = agent_id).

Distances:
  exposure distance  from seed s to agent a: shortest path from s along followee -> follower
                     edges. 1 = a follows s and sees s's post in its in-network feed.
  seed distance      between branches b<j> and b<k>: undirected hop distance between j and k.
  audience overlap   Jaccard of the agents within exposure distance r of j and of k, r = 1, 2.

Grouping: partition the seeder branches into groups of `size`, run each group concurrently
(groups one after another, cache flushed before each). "near" minimises the summed seed distance
inside groups, "far" maximises it; same branches, same group sizes, so the two groupings differ
only in which branches share the server. Exhaustive over partitions when there are at most
MAX_PARTITIONS, greedy otherwise.

    python follow_graph.py plan --n 30 --graph ring:k=4,p=0.1,seed=7 --groups 4 --size 2
    python follow_graph.py plan --n 30 --graph ring:k=4,p=0.1,seed=7 --seeds 1,2,9,10 --size 2

prints the graph's distances, the seeds and both groupings, and the --branches / --arms strings
for scripts/modal_oasis.py.
"""
import argparse
import ast
import csv
import hashlib
import itertools
import json
import random
from collections import deque

MAX_PARTITIONS = 200_000
INF = float("inf")


# ----------------------------------------------------------------------------- graphs

def parse_spec(spec):
    """'ring:k=4,p=0.1,seed=7' -> ('ring', {'k': 4, 'p': 0.1, 'seed': 7})."""
    spec = (spec or "none").strip()
    kind, _, rest = spec.partition(":")
    opts = {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        k, _, v = item.partition("=")
        if not v:
            raise ValueError(f"follow graph {spec!r}: option {item!r} needs a value")
        opts[k] = float(v) if k == "p" else int(v)
    if kind not in ("none", "profile", "ring", "core"):
        raise ValueError(f"follow graph {spec!r}: kind must be none, profile, ring or core")
    if kind not in ("ring", "core") and opts:
        raise ValueError(f"follow graph {spec!r}: {kind} takes no options")
    if kind in ("ring", "core"):
        unknown = set(opts) - ({"k", "p", "seed"} if kind == "ring" else {"c", "p", "seed"})
        if unknown:
            raise ValueError(f"follow graph {spec!r}: unknown options {sorted(unknown)}")
    return kind, opts


def build(spec, n, profiles=None):
    """Sorted, de-duplicated (follower, followee) edges of an n-agent world."""
    kind, o = parse_spec(spec)
    if kind == "none":
        return []
    if kind == "profile":
        if not profiles:
            raise ValueError("follow graph 'profile' needs the profiles CSV")
        edges = set()
        with open(profiles, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                i = int(row.get("user_id") or row.get("") or 0)
                if i >= n:
                    continue
                for e in ast.literal_eval(row.get("following_agentid_list") or "[]") or []:
                    if 0 <= int(e) < n and int(e) != i:
                        edges.add((i, int(e)))
        return sorted(edges)
    if kind == "core":
        return build_core(n, profiles, o.get("c", 196), o.get("p", 0.1), o.get("seed", 7))
    k, p, seed = o.get("k", 4), o.get("p", 0.1), o.get("seed", 7)
    if k % 2 or not 0 < k < n:
        raise ValueError(f"ring: k must be even and 0 < k < n (k={k}, n={n})")
    if not 0 <= p <= 1:
        raise ValueError(f"ring: p must be in [0, 1] (p={p})")
    rng = random.Random(f"follow_graph:ring:{n}:{k}:{p}:{seed}")
    edges = set()
    for i in range(n):
        for d in range(1, k // 2 + 1):
            for e in ((i + d) % n, (i - d) % n):
                if rng.random() < p:
                    choices = [x for x in range(n) if x != i and (i, x) not in edges]
                    e = rng.choice(choices) if choices else e
                edges.add((i, e))
    return sorted(edges)


def read_topics(profiles, n):
    """Agent id -> set of its interest topics (the profiles CSV's `topics` column, a JSON list;
    gen_profiles.py writes it since 2026-11-22)."""
    if not profiles:
        raise ValueError("follow graph 'core' needs the profiles CSV")
    topics = {}
    with open(profiles, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "topics" not in row:
                raise ValueError(f"{profiles} has no topics column (re-cut it with gen_profiles.py worlds)")
            i = int(row.get("user_id") or row.get("") or 0)
            if i < n:
                topics[i] = set(json.loads(row["topics"] or "[]"))
    return topics


def build_core(n, profiles, c, p, seed):
    """OASIS paper (Yang et al. 2024, arXiv 2411.11581, App. E.2): agents 0..c-1 are core users;
    every other agent follows each core user that shares one of its two interest topics, with
    probability p (0.1 in E.2; Sec. 2.6 says 0.2). No other follows: the paper states none, so
    core users follow nobody and regular users follow no regular user."""
    if not 0 < c < n:
        raise ValueError(f"core: c must be in (0, n) (c={c}, n={n})")
    if not 0 <= p <= 1:
        raise ValueError(f"core: p must be in [0, 1] (p={p})")
    topics = read_topics(profiles, n)
    rng = random.Random(f"follow_graph:core:{n}:{c}:{p}:{seed}")
    edges = []
    for i in range(c, n):
        for j in range(c):  # one draw per (regular, core) pair, matching or not: stable under c
            u = rng.random()
            if topics.get(i, set()) & topics.get(j, set()) and u < p:
                edges.append((i, j))
    return sorted(edges)


def sha(edges):
    return hashlib.sha256(json.dumps(sorted(map(list, edges))).encode()).hexdigest()[:16]


def _bfs(adj, s, n):
    d = [INF] * n
    d[s] = 0
    q = deque([s])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if d[v] == INF:
                d[v] = d[u] + 1
                q.append(v)
    return d


def exposure_dist(edges, n):
    """dist[s][a]: hops for a post by s to reach a's in-network feed (followee -> follower)."""
    followers = [[] for _ in range(n)]
    for f, e in edges:
        followers[e].append(f)
    return [_bfs(followers, s, n) for s in range(n)]


def undirected_dist(edges, n):
    adj = [set() for _ in range(n)]
    for f, e in edges:
        adj[f].add(e)
        adj[e].add(f)
    return [_bfs([sorted(a) for a in adj], s, n) for s in range(n)]


def audience_overlap(expo, j, k, r):
    a = {x for x, d in enumerate(expo[j]) if d <= r}
    b = {x for x, d in enumerate(expo[k]) if d <= r}
    return len(a & b) / len(a | b) if a | b else 0.0


# ----------------------------------------------------------------------------- seeds and groups

def pick_seeds(dist, n_groups, size, exclude=(0,)):
    """n_groups tight clusters of `size` seeds, clusters spread over the graph: anchors by
    farthest-point traversal (first anchor: lowest id not excluded), each joined by its size - 1
    nearest unused agents (ties: lowest id). Agent 0 is excluded by default: it posts the
    warm-up's step-0 message, so its audience is already primed."""
    n = len(dist)
    pool = [a for a in range(n) if a not in set(exclude)]
    if n_groups * size > len(pool):
        raise ValueError(f"{n_groups} x {size} seeds from {len(pool)} candidate agents")
    used, groups = set(), []
    for _ in range(n_groups):
        free = [a for a in pool if a not in used]
        if not groups:
            anchor = free[0]
        else:
            chosen = [x for g in groups for x in g]
            anchor = max(free, key=lambda a: (min(dist[a][c] for c in chosen), -a))
        g = [anchor]
        used.add(anchor)
        for _ in range(size - 1):
            nxt = min((a for a in pool if a not in used), key=lambda a: (dist[anchor][a], a))
            g.append(nxt)
            used.add(nxt)
        groups.append(sorted(g))
    return groups


def _partitions(items, size):
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for others in itertools.combinations(rest, size - 1):
        left = [x for x in rest if x not in others]
        for p in _partitions(left, size):
            yield [[first, *others], *p]


def n_partitions(m, size):
    out, left = 1, m
    while left:
        out *= _comb(left - 1, size - 1)
        left -= size
    return out


def _comb(a, b):
    from math import comb
    return comb(a, b)


def cost(groups, dist):
    """Summed seed distance inside groups (unreachable pairs count as the graph's size)."""
    n = len(dist)
    return sum(min(dist[a][b], n) for g in groups for a, b in itertools.combinations(g, 2))


def grouping(seeds, dist, size, mode):
    """Partition `seeds` into groups of `size`: mode 'near' minimises cost(), 'far' maximises
    it. Deterministic: ties keep the first partition in enumeration order."""
    seeds = sorted(seeds)
    if len(seeds) % size:
        raise ValueError(f"{len(seeds)} seeds do not split into groups of {size}")
    if mode not in ("near", "far"):
        raise ValueError(f"mode {mode!r}")
    sign = 1 if mode == "near" else -1
    if n_partitions(len(seeds), size) <= MAX_PARTITIONS:
        best = min(_partitions(seeds, size), key=lambda p: sign * cost(p, dist))
    else:  # greedy: seed each group with the lowest free id, add the best next member
        left, best = list(seeds), []
        while left:
            g = [left.pop(0)]
            while len(g) < size:
                nxt = min(left, key=lambda x: (sign * sum(min(dist[x][y], len(dist)) for y in g), x))
                g.append(nxt)
                left.remove(nxt)
            best.append(g)
    return [sorted(g) for g in best]


def arms_string(near, far, iso_branches):
    """modal_oasis.py --arms: the isolated reference over every branch, then one concurrent arm
    per group of each grouping (<grouping><i>_int), cache flushed before each."""
    arms = ["iso_int=sequential;flush=each"]
    for name, groups in (("near", near), ("far", far)):
        for i, g in enumerate(groups):
            arms.append(f"{name}{i}_int=concurrent;flush=before;branches=" + "+".join(f"b{x}" for x in g))
    return "|".join(arms)


def plan(n, spec, profiles=None, seeds=None, n_groups=4, size=2, exclude=(0,)):
    edges = build(spec, n, profiles)
    und = undirected_dist(edges, n)
    expo = exposure_dist(edges, n)
    if seeds:
        seeds = sorted(seeds)
    else:
        seeds = sorted(x for g in pick_seeds(und, n_groups, size, exclude) for x in g)
    near = grouping(seeds, und, size, "near")
    far = grouping(seeds, und, size, "far")
    fin = [d for row in und for d in row if d not in (0, INF)]
    pairs = {f"b{j}-b{k}": {"seed_dist": _num(und[j][k]),
                            "exposure_dist": [_num(expo[j][k]), _num(expo[k][j])],
                            "audience_jaccard_r1": round(audience_overlap(expo, j, k, 1), 3),
                            "audience_jaccard_r2": round(audience_overlap(expo, j, k, 2), 3)}
             for j, k in itertools.combinations(seeds, 2)}
    branches = ["ctrl"] + [f"b{x}" for x in seeds]
    return {
        "graph": spec, "n": n, "edges": len(edges), "sha": sha(edges),
        "mean_out_degree": round(len(edges) / n, 2),
        "diameter": max(fin) if fin else None,
        "mean_dist": round(sum(fin) / len(fin), 2) if fin else None,
        "unreachable_pairs": sum(1 for row in und for d in row if d == INF),
        "followers": {s: sum(1 for d in expo[s] if d == 1) for s in seeds},
        "seeds": seeds, "near": near, "far": far,
        "near_cost": cost(near, und), "far_cost": cost(far, und),
        "pairs": pairs,
        "branches": ",".join(branches),
        "arms": arms_string(near, far, branches),
    }


def _num(x):
    return None if x == INF else x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="seeds, near/far groupings and the modal_oasis.py strings")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--graph", default="ring:k=4,p=0.1,seed=7")
    p.add_argument("--profiles", help="profiles CSV (graph 'profile')")
    p.add_argument("--seeds", help="comma-separated seed agents (default: picked by pick_seeds)")
    p.add_argument("--groups", type=int, default=4, help="clusters to pick when --seeds is not given")
    p.add_argument("--size", type=int, default=2, help="branches run together")
    p.add_argument("--exclude", default="0", help="agents never picked as seeds")
    p.add_argument("--json", action="store_true", help="print the whole plan as JSON")
    a = ap.parse_args(argv)
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    excl = tuple(int(x) for x in a.exclude.split(",") if x.strip())
    out = plan(a.n, a.graph, a.profiles, seeds, a.groups, a.size, excl)
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"graph {out['graph']}: {out['edges']} edges, mean out-degree {out['mean_out_degree']}, "
          f"diameter {out['diameter']}, mean distance {out['mean_dist']}, unreachable pairs {out['unreachable_pairs']}")
    print(f"seeds {out['seeds']} (followers {out['followers']})")
    print(f"near groups {out['near']} (summed seed distance {out['near_cost']})")
    print(f"far groups  {out['far']} (summed seed distance {out['far_cost']})")
    for k, v in out["pairs"].items():
        print(f"  {k:9} seed dist {v['seed_dist']}  exposure {v['exposure_dist']}  "
              f"audience overlap r1 {v['audience_jaccard_r1']} r2 {v['audience_jaccard_r2']}")
    print(f"\n--branches {out['branches']}")
    print(f'--arms "{out["arms"]}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
