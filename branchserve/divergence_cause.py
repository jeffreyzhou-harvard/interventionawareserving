"""Where do two branches' prompts first differ? For every pair of branches in the isolated arm and every
(agent, step) both branches run (seeded activation, so the same agents act at the same steps), finds the first
point where the two prompts differ and says where it is:

  history  in an earlier step's turn that the agent's prompt carries forward (its feed then,
           its action, or the tool result), so it persists into all later prompts of that agent
  current  in this step's feed (the last user message)

For a difference inside a feed, says what differs: a post or comment present in one branch only (rumour or not),
or the same post with different counts or fields. Also checks whether a difference persists at the agent's later
steps. divergence_full.py reuses load, first_diff and classify on the full run (§3.5).

Usage: python3 branchserve/divergence_cause.py <block dir> [--arm iso_int] [--json OUT]
Reads <block dir>/calls/<arm>.r0.<branch>.jsonl (proxy records with request.messages).
"""
import argparse
import collections
import glob
import itertools
import json
import os
import re

RUMOUR = re.compile(r"water|reservoir|contamin|tap\b", re.I)


def load(path):
    """(agent, step) -> messages of the agent's first call at that step."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("kind") != "call" or r.get("call") != 0:
                continue
            out[(r["agent"], r["step"])] = r["request"]["messages"]
    return out


def msg_text(m):
    t = m.get("content") or ""
    if m.get("tool_calls"):
        t += json.dumps([c["function"] for c in m["tool_calls"]], sort_keys=True)
    return m["role"] + ":" + t


def posts(text):
    i = text.find("you see some posts [")
    if i < 0:
        return None
    j = text.rfind("]\npick one")
    try:
        return json.loads(text[i + len("you see some posts "):j + 1])
    except Exception:
        return None


def feed_diff(a, b):
    """What differs between two feed texts, by post."""
    pa, pb = posts(a), posts(b)
    if pa is None or pb is None:
        if (pa is None) != (pb is None):
            return "empty feed in one branch", ""
        return "unparsed", ""
    da = {p["post_id"]: p for p in pa}
    db = {p["post_id"]: p for p in pb}
    order = [p["post_id"] for p in pa] + [p["post_id"] for p in pb if p["post_id"] not in da]
    for pid in order:
        x, y = da.get(pid), db.get(pid)
        if x is None or y is None:
            p = x or y
            text = p.get("content", "") + " ".join(c.get("content", "") for c in p.get("comments", []))
            kind = "post in one branch only (rumour)" if RUMOUR.search(text) else "post in one branch only (other)"
            return kind, p.get("content", "")[:120]
        if x == y:
            continue
        ca = {c.get("comment_id"): c for c in x.get("comments", [])}
        cb = {c.get("comment_id"): c for c in y.get("comments", [])}
        if set(ca) != set(cb):
            extra = [c for k, c in {**ca, **cb}.items() if (k in ca) != (k in cb)]
            t = " ".join(c.get("content", "") for c in extra)
            kind = "comment in one branch only (rumour)" if RUMOUR.search(t) else "comment in one branch only (other)"
            return kind, (extra[0].get("content", "") if extra else "")[:120]
        fields = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k) and k != "comments")
        if fields:
            return "same post, different " + "/".join(fields), x.get("content", "")[:80]
        return "same post, comment fields differ", x.get("content", "")[:80]
    if [p["post_id"] for p in pa] != [p["post_id"] for p in pb]:
        return "same posts, different order", ""
    return "feed text differs outside posts", ""


def first_diff(ma, mb):
    for i, (x, y) in enumerate(zip(ma, mb)):
        if msg_text(x) != msg_text(y):
            return i
    return None if len(ma) == len(mb) else min(len(ma), len(mb))


def classify(ma, mb, i):
    last = len(ma) - 1
    m = ma[i] if i < len(ma) else mb[i]
    where = "current" if i >= last and m["role"] == "user" else "history"
    if m["role"] == "user":
        kind, ex = feed_diff(ma[i].get("content") or "", mb[i].get("content") or "")
        return where, "feed: " + kind, ex
    if m["role"] == "assistant":
        return where, "action differs", ""
    if m["role"] == "tool":
        return where, "tool result differs", (ma[i].get("content") or "")[:60]
    return where, m["role"] + " differs", ""


def prefix_chars(ma, mb, i):
    """characters of the shared whole messages, and of the whole prompt (branch a)."""
    tot = sum(len(msg_text(m)) for m in ma)
    if i is None:
        return tot, tot
    return sum(len(msg_text(m)) for m in ma[:i]), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("block")
    ap.add_argument("--arm", default="iso_int")
    ap.add_argument("--json")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.block, "calls", f"{a.arm}.r0.*.jsonl")))
    data = {f.split(".")[-2]: load(f) for f in files}
    out = {}
    for ba, bb in itertools.combinations(sorted(data), 2):
        A, B = data[ba], data[bb]
        keys = sorted(set(A) & set(B), key=lambda k: (k[1], k[0]))
        steps = sorted({s for _, s in keys})
        cause = collections.Counter()
        first_cause = collections.Counter()
        examples = collections.defaultdict(list)
        per_step = {s: {"n": 0, "diverged": 0, "shared": 0, "total": 0} for s in steps}
        diverged_at = {}
        persist = collections.Counter()
        for ag, s in keys:
            ma, mb = A[(ag, s)], B[(ag, s)]
            i = first_diff(ma, mb)
            sh, tot = prefix_chars(ma, mb, i)
            ps = per_step[s]
            ps["n"] += 1
            ps["shared"] += sh
            ps["total"] += tot
            if ag in diverged_at:
                persist["still differs" if i is not None else "same again"] += 1
            if i is None:
                continue
            ps["diverged"] += 1
            where, kind, ex = classify(ma, mb, i)
            cause[(where, kind)] += 1
            if ag not in diverged_at:
                diverged_at[ag] = s
                first_cause[(where, kind)] += 1
                if len(examples[kind]) < 2:
                    examples[kind].append({"agent": ag, "step": s, "msg": i, "excerpt": ex})
        pair = f"{ba}-{bb}"
        out[pair] = {
            "per_step": {s: {**v, "shared_frac": round(v["shared"] / v["total"], 3) if v["total"] else None}
                         for s, v in per_step.items()},
            "first_divergence_cause": {f"{w} | {k}": n for (w, k), n in first_cause.most_common()},
            "all_divergence_cause": {f"{w} | {k}": n for (w, k), n in cause.most_common()},
            "persistence": dict(persist),
            "agents_ever_diverged": len(diverged_at),
            "agents_active": len({ag for ag, _ in keys}),
            "examples": examples,
        }
        print(f"== {pair}: {len(diverged_at)}/{len({ag for ag, _ in keys})} agents ever differ; "
              f"after an agent first differs, later steps: {dict(persist)}")
        print("   step: differing/active, shared whole-message prefix (chars)")
        print("   " + "  ".join(f"{s}: {v['diverged']}/{v['n']} {v['shared'] / v['total']:.2f}"
                                for s, v in per_step.items() if v["total"]))
        print("   where an agent's prompt FIRST differs:")
        for (w, k), n in first_cause.most_common():
            print(f"     {n:4d}  {w:8s} {k}")
        print("   where every differing prompt first differs:")
        for (w, k), n in cause.most_common():
            print(f"     {n:4d}  {w:8s} {k}")
        for k, ex in examples.items():
            for e in ex:
                print(f"     e.g. [{k}] agent {e['agent']} step {e['step']} msg {e['msg']}: {e['excerpt']!r}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
