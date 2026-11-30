"""Did the seeded rumour spread? An offline check over one orchestrate.py run, for Michelle's
first next step (2026-11-06): a one-branch run of the intervention, one agent seeds a rumour,
check that it actually spreads; and her worry that the 4B model may not be using the tools.

Per sim (warm-up and every arm branch), from the block's records and the sim's final DB:
  replies    how the model's replies came back, per call: a parsed tool call; text holding an
             unparsed <tool_call> tag (the parser missed it); text only; nothing. Replies cut at
             max_tokens and HTTP failures apart. Agent-steps with no tool call (`empty`) and
             with an exception, and the tool names camel executed.
  actions    platform actions applied per step (create_post, like_post, repost, quote_post,
             create_comment, follow, do_nothing), failed ones by error.
  rumour     the seed post (the manual post of the fork step), its family (reposts and quotes
             of it, recursively, from the DB), the agents whose feed showed one of them at each
             step (the logged refresh results), and every like, repost, quote, comment and
             follow of the seed agent after the fork; posts and comments after the fork that
             mention the rumour's keywords, for reading.
  vs ctrl    with a no-intervention branch in the same arm (seed_agent -1, same RNG key), per
             step: agent-steps whose prompt, and whose actions, are identical across the two
             branches. With stable ids (README decision 3) what differs is the seed post's
             effect, so this is the intervention's footprint.
Usage: python rumour_check.py <run dir> [--keywords w1,w2,...] [--out FILE.json]
Keywords default to the seed text's words of 7+ letters. Prints a report; writes the JSON
(default <run dir>/rumour_check.json).
"""
import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import finish_reason, jl, jl_dir, prompt_sha  # noqa: E402

GENERIC = {"breaking", "please", "someone", "everyone", "because", "confirmed", "official",
           "anything", "something", "nothing", "without", "between", "through", "another"}
ENGAGE = ("like_post", "repost", "quote_post", "create_comment", "follow")
# platform messages every agent-step sends while rendering its observation, not model actions
AUTOMATIC = ("refresh", "listen_from_group")


def keywords_from(text):
    words = {w.lower() for w in re.findall(r"[A-Za-z]{7,}", text or "")}
    return sorted(words - GENERIC)


def ints_in(x):
    """Every int inside an action's args (post ids, user ids); bools and strings are not."""
    out = []
    if isinstance(x, bool):
        return out
    if isinstance(x, int):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            out += ints_in(v)
    elif isinstance(x, dict):
        for v in x.values():
            out += ints_in(v)
    return out


def texts_in(x):
    if isinstance(x, str):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for v in x for t in texts_in(v)]
    if isinstance(x, dict):
        return [t for v in x.values() for t in texts_in(v)]
    return []


def reply_kind(c):
    if c.get("status") != 200:
        return "http_error"
    try:
        msg = c["response"]["choices"][0]["message"] or {}
    except (KeyError, IndexError, TypeError):
        return "malformed"
    content = (msg.get("content") or "").strip()
    if msg.get("tool_calls"):
        return "tool_call"
    if "<tool_call>" in content or re.search(r'"name"\s*:\s*"\w+"\s*,\s*"arguments"', content):
        return "unparsed_tool_call"
    return "text_only" if content else "empty"


def tool_names(c):
    try:
        return [t["function"]["name"] for t in c["response"]["choices"][0]["message"]["tool_calls"]]
    except (KeyError, IndexError, TypeError):
        return []


def post_family(db, seed_id):
    """{post_id: row} of the seed post and every repost/quote of it, recursively."""
    if seed_id is None or not os.path.exists(db):
        return {}
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT post_id, user_id, original_post_id, content, quote_content, "
                       "created_at, num_likes, num_shares FROM post").fetchall()
    con.close()
    by_id = {r[0]: r for r in rows}
    children = defaultdict(list)
    for r in rows:
        if r[2] is not None:
            children[r[2]].append(r[0])
    fam, todo = {}, [seed_id]
    while todo:
        pid = todo.pop()
        if pid in fam or pid not in by_id:
            continue
        fam[pid] = by_id[pid]
        todo += children[pid]
    return fam


def tfidf_vectors(docs):
    """Plain TF-IDF (log idf, l2-normalised) over lower-cased word tokens."""
    import math
    toks = [re.findall(r"[a-z0-9$']+", d.lower()) for d in docs]
    df = Counter(w for t in toks for w in set(t))
    n = len(docs)
    out = []
    for t in toks:
        tf = Counter(t)
        v = {w: c * (math.log((1 + n) / (1 + df[w])) + 1) for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({w: x / norm for w, x in v.items()})
    return out


def related_posts(pa, first, seed_texts, threshold=0.2):
    """The OASIS paper's metric (Sec. 3.5): per step, agent posts, quotes and comments after the
    fork whose TF-IDF cosine similarity with a seed item exceeds 0.2, counted per item (a text
    counts for its most similar item). IDF is fitted on the items and all those texts."""
    if not seed_texts:
        return {}
    texts = []
    for a in pa:
        if a["step"] is None or a["step"] <= first \
                or a["action"] not in ("create_post", "quote_post", "create_comment"):
            continue
        if (a.get("result") or {}).get("success") is False:
            continue
        for t in texts_in(a["args"]):
            texts.append((a["step"], t))
    vecs = tfidf_vectors(list(seed_texts) + [t for _, t in texts])
    items, posts = vecs[:len(seed_texts)], vecs[len(seed_texts):]
    per = defaultdict(Counter)
    for (step, _), v in zip(texts, posts):
        sims = [sum(x * it.get(w, 0.0) for w, x in v.items()) for it in items]
        best = max(range(len(sims)), key=lambda i: sims[i])
        if sims[best] > threshold:
            per[step][best] += 1
    return {"threshold": threshold, "texts": len(texts),
            "per_step": {str(s): {str(i): c[i] for i in sorted(c)} for s, c in sorted(per.items())}}


def sim_check(bdir, sim, keywords):
    meta = json.load(open(os.path.join(bdir, "sim_meta", f"{sim}.json")))
    pa = jl_dir(os.path.join(bdir, "platform_actions"), [sim]).get(sim, [])
    ast = jl_dir(os.path.join(bdir, "agent_steps"), [sim]).get(sim, [])
    calls = [c for c in jl_dir(os.path.join(bdir, "calls"), [sim]).get(sim, [])
             if c.get("kind") == "call"]
    first, steps = meta["first_step"], meta["llm_steps"]
    seed_agent = meta.get("seed_agent", -1) if meta["mode"] != "warmup" else 0
    seed_text = meta.get("seed_text")
    seed_texts = seed_text if isinstance(seed_text, list) else ([seed_text] if seed_text else [])
    kws = [] if meta["mode"] == "warmup" else (keywords or keywords_from(" ".join(seed_texts)))

    # --- replies and agent-steps
    kinds = Counter(reply_kind(c) for c in calls)
    length = sum(1 for c in calls if finish_reason(c) == "length")
    tools = Counter(t for c in calls for t in tool_names(c))
    per_step_http = Counter(x.get("n_http", 0) for x in ast)
    empty = sum(1 for x in ast if x.get("empty"))
    exc = sum(1 for x in ast if x.get("exception"))
    exec_tools = Counter(t["tool"] for x in ast for t in (x.get("tools") or []))

    # --- the seed post and its family
    # the seed posts of the fork step, in posting order (one, or a list: the misinformation
    # workload posts 8 news items); each item's family is tracked apart
    seed_ids = []
    for a in pa:
        if a["step"] == first and a["action"] == "create_post" and a["agent"] == seed_agent:
            res = a.get("result") or {}
            if res.get("success"):
                seed_ids.append(res.get("post_id"))
    seed_id = seed_ids[0] if seed_ids else None
    db = os.path.join(bdir, "db", f"{sim}.db")
    fams = [post_family(db, i) for i in seed_ids]
    fam = {k: v for f in fams for k, v in f.items()}
    fam_ids = set(fam)
    item_of = {pid: n for n, f in enumerate(fams) for pid in f}
    markers = [t[:40] for t in seed_texts]

    def items_shown(post):
        """Indices of the seed items a feed post is (or reposts/quotes)."""
        if post.get("post_id") in item_of:
            return {item_of[post["post_id"]]}
        c = post.get("content") or ""
        return {n for n, m in enumerate(markers) if m and m in c}

    def shows_rumour(post):
        return bool(items_shown(post))

    # --- per step
    rows = []
    exposed_ever, engaged_ever = set(), set()
    for s in steps:
        acts = [a for a in pa if a["step"] == s]
        ok = Counter(a["action"] for a in acts if a["action"] not in AUTOMATIC
                     and (a.get("result") or {}).get("success") is not False)
        failed = Counter(f"{a['action']}: {(a.get('result') or {}).get('error', '?')}"[:60]
                         for a in acts if a["action"] not in AUTOMATIC
                         and (a.get("result") or {}).get("success") is False)
        refreshes = [a for a in acts if a["action"] == "refresh"]
        exposed = {a["agent"] for a in refreshes
                   if (a.get("result") or {}).get("success")
                   and any(shows_rumour(p) for p in a["result"].get("posts", []))}
        item_exposed = Counter()
        for a in refreshes:
            if (a.get("result") or {}).get("success"):
                for n in set().union(*[items_shown(p) for p in a["result"].get("posts", [])] or [set()]):
                    item_exposed[n] += 1
        empty_feeds = sum(1 for a in refreshes if not (a.get("result") or {}).get("success"))
        engaged = defaultdict(set)
        for a in acts:
            res = a.get("result") or {}
            if a["action"] not in ENGAGE or res.get("success") is False:
                continue
            ids = set(ints_in(a["args"]))
            if a["action"] == "follow":
                if seed_agent >= 0 and seed_agent in ids:
                    engaged["follow"].add(a["agent"])
            elif ids & fam_ids:
                engaged[a["action"]].add(a["agent"])
        cs = [c for c in calls if c["step"] == s]
        st = [x for x in ast if x["step"] == s]
        exposed_ever |= exposed
        for v in engaged.values():
            engaged_ever |= v
        rows.append({"step": s, "agent_steps": len(st),
                     "empty": sum(1 for x in st if x.get("empty")),
                     "exceptions": sum(1 for x in st if x.get("exception")),
                     "replies": dict(Counter(reply_kind(c) for c in cs)),
                     "length_cut": sum(1 for c in cs if finish_reason(c) == "length"),
                     "actions": dict(ok), "failed_actions": dict(failed),
                     "feeds_empty": empty_feeds,
                     "feeds_with_rumour": len(exposed), "exposed_agents": sorted(exposed),
                     "feeds_by_item": {str(n): item_exposed.get(n, 0) for n in range(len(seed_ids))},
                     "engaged": {k: sorted(v) for k, v in engaged.items()},
                     "exposed_so_far": len(exposed_ever), "engaged_so_far": len(engaged_ever)})

    # --- mentions after the fork
    mentions = []
    for a in pa:
        # actions dequeued before the first step (sign-ups, the restore) carry step None
        if a["step"] is None or a["step"] <= first \
                or a["action"] not in ("create_post", "quote_post", "create_comment"):
            continue
        for t in texts_in(a["args"]):
            if kws and any(k in t.lower() for k in kws):
                mentions.append({"step": a["step"], "agent": a["agent"], "action": a["action"],
                                 "text": t[:240]})
                break
    fam_rows = [{"post_id": pid, "user_id": r[1], "original_post_id": r[2], "item": item_of.get(pid),
                 "kind": "seed" if pid in seed_ids else ("quote" if r[4] else "repost"),
                 "quote": (r[4] or "")[:200], "step": r[5], "num_likes": r[6], "num_shares": r[7]}
                for pid, r in sorted(fam.items())]
    n_agents = meta.get("n_agents")
    return {
        "sim": sim, "branch": meta.get("branch"), "mode": meta["mode"], "n_agents": n_agents,
        "fork_step": first, "llm_steps": steps, "seed_agent": seed_agent if seed_id else None,
        "seed_post_id": seed_id, "seed_post_ids": seed_ids, "seed_text": seed_text, "keywords": kws,
        "related_posts": related_posts(pa, first, seed_texts),
        "replies": {"calls": len(calls), **{k: kinds.get(k, 0) for k in
                    ("tool_call", "unparsed_tool_call", "text_only", "empty", "http_error",
                     "malformed")}, "length_cut": length,
                    "tool_names_parsed": dict(tools.most_common())},
        "agent_steps": {"n": len(ast), "empty": empty, "exceptions": exc,
                        "http_calls_per_agent_step": {str(k): v for k, v in sorted(per_step_http.items())},
                        "tools_executed": dict(exec_tools.most_common())},
        "steps": rows,
        "reach": {"agents_exposed": len(exposed_ever), "agents_engaged": len(engaged_ever),
                  "reposts_and_quotes": max(0, len(fam) - len(seed_ids)),
                  "family": fam_rows, "mentions": mentions},
    }


def compare(ctrl, other, bdir):
    """Per step: agent-steps identical in prompt and in executed actions between a control
    branch and an intervention branch of the same arm."""
    def by_key(sim):
        ast = {(x["agent"], x["step"]): json.dumps(x.get("tools"), sort_keys=True)
               for x in jl_dir(os.path.join(bdir, "agent_steps"), [sim]).get(sim, [])}
        calls = {(c["agent"], c["step"], c["call"]): prompt_sha(c)
                 for c in jl_dir(os.path.join(bdir, "calls"), [sim]).get(sim, [])
                 if c.get("kind") == "call" and c.get("status") == 200}
        return ast, calls
    a0, c0 = by_key(ctrl["sim"])
    a1, c1 = by_key(other["sim"])
    out, diverged = [], set()
    for s in other["llm_steps"]:
        ks = [k for k in a1 if k[1] == s and k in a0]
        cs = [k for k in c1 if k[1] == s and k in c0]
        # an agent has diverged once one of its prompts differs from ctrl's (its later prompts
        # carry that difference in memory): the intervention's footprint so far
        diverged |= {k[0] for k in cs if c0[k] != c1[k]}
        out.append({"step": s, "agent_steps": len(ks),
                    "same_actions": sum(1 for k in ks if a0[k] == a1[k]),
                    "calls": len(cs), "same_prompt": sum(1 for k in cs if c0[k] == c1[k]),
                    "diverged_agents_so_far": len(diverged)})
    return {"ctrl": ctrl["sim"], "branch": other["sim"], "per_step": out,
            "diverged_agents": sorted(diverged)}


def diffusion(sims, cmps):
    """Across branches: how fast each seed's effect spreads (agents exposed; agents whose prompts
    diverged from ctrl), the step each passes 5/10/25/50% of the world, and the Jaccard overlap
    of the final diverged sets between branches (does who seeds it change who it reaches?)."""
    by_sim = {(r.get("block"), r["sim"]): r for r in sims}
    rows, L = [], ["\n== diffusion by branch (share of all agents)"]
    marks = (0.05, 0.10, 0.25, 0.50)

    def first_step(curve, n, f):
        return next((st for st, v in curve if v >= f * n), None)
    L.append(f"{'branch':<12}{'seed':>6}{'exposed':>9}{'diverged':>10}   step reaching "
             + "/".join(f"{int(m*100)}%" for m in marks) + " (exposed | diverged)")
    for c in cmps:
        r = by_sim[(c.get("block"), c["branch"])]
        n = r["n_agents"] or 1
        exp = [(x["step"], x["exposed_so_far"]) for x in r["steps"]]
        div = [(x["step"], x["diverged_agents_so_far"]) for x in c["per_step"]]
        row = {"block": c.get("block"), "branch": r["branch"], "sim": r["sim"], "seed_agent": r["seed_agent"], "n": n,
               "exposed_curve": exp, "diverged_curve": div,
               "exposed_final": exp[-1][1] if exp else 0, "diverged_final": div[-1][1] if div else 0,
               "exposed_marks": [first_step(exp, n, m) for m in marks],
               "diverged_marks": [first_step(div, n, m) for m in marks]}
        rows.append(row)
        fmt = lambda v: "/".join("-" if x is None else str(x) for x in v)
        L.append(f"{(row['block'] or '') + '/' + row['branch']:<12}{str(row['seed_agent']):>6}{row['exposed_final']/n:>9.2f}"
                 f"{row['diverged_final']/n:>10.2f}   {fmt(row['exposed_marks'])} | {fmt(row['diverged_marks'])}")
    sets = {(c.get("block"), c["branch"]): set(c["diverged_agents"]) for c in cmps}
    pairs = []
    names = sorted(sets, key=str)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            if x[0] != y[0]:
                continue  # within a block
            u = sets[x] | sets[y]
            pairs.append({"block": x[0], "a": by_sim[x]["branch"], "b": by_sim[y]["branch"],
                          "jaccard": len(sets[x] & sets[y]) / len(u) if u else None})
    if pairs:
        L.append("diverged-set overlap (Jaccard) between branches:")
        for p in pairs:
            L.append(f"  {p['a']} vs {p['b']}: " + ("-" if p["jaccard"] is None else f"{p['jaccard']:.2f}"))
    return {"branches": rows, "overlap": pairs}, "\n".join(L)


def report(sims, cmps):
    L = []
    for r in sims:
        rp, a = r["replies"], r["agent_steps"]
        L.append(f"\n== {r['sim']} ({r['mode']}, branch {r['branch']}, {r['n_agents']} agents, "
                 f"fork step {r['fork_step']}, LLM steps "
                 + (f"{r['llm_steps'][0]}-{r['llm_steps'][-1]})" if r["llm_steps"] else "none)"))
        L.append(f"replies: {rp['calls']} calls: tool_call {rp['tool_call']}, unparsed "
                 f"<tool_call> {rp['unparsed_tool_call']}, text_only {rp['text_only']}, empty "
                 f"{rp['empty']}, http_error {rp['http_error']}; cut at max_tokens {rp['length_cut']}")
        L.append(f"agent-steps: {a['n']}, no tool call {a['empty']}, exceptions {a['exceptions']}; "
                 f"http calls per agent-step {a['http_calls_per_agent_step']}")
        L.append(f"tools executed: {a['tools_executed']}")
        if r["seed_post_id"] is not None:
            what = "warm-up post" if r["mode"] == "warmup" else "seed post"
            L.append(f"{what} {r['seed_post_id']} by agent {r['seed_agent']}: "
                     f"{(r['seed_text'] or '')[:100]!r}"
                     + (f"; keywords {r['keywords']}" if r["mode"] != "warmup" else ""))
        hdr = f"{'step':>4} {'agents':>6} {'empty':>5} {'len':>3} {'feed:seed':>9} {'engaged':>30} actions"
        L.append(hdr)
        for s in r["steps"]:
            eng = ", ".join(f"{k} {len(v)}" for k, v in s["engaged"].items()) or "-"
            acts = ", ".join(f"{k} {v}" for k, v in sorted(s["actions"].items()))
            fails = ("; failed: " + ", ".join(f"{k} x{v}" for k, v in s["failed_actions"].items())) \
                if s["failed_actions"] else ""
            feed = f"{s['feeds_with_rumour']}" if r["seed_post_id"] is not None else "-"
            L.append(f"{s['step']:>4} {s['agent_steps']:>6} {s['empty']:>5} {s['length_cut']:>3} "
                     f"{feed:>9} {eng:>30} {acts}{fails}")
        if r["seed_post_id"] is not None:
            rc = r["reach"]
            L.append(f"reach: {rc['agents_exposed']} of {r['n_agents']} agents saw it in a feed; "
                     f"{rc['agents_engaged']} engaged with it; {rc['reposts_and_quotes']} "
                     f"reposts/quotes" + (f"; {len(rc['mentions'])} posts/comments mention its "
                                          f"keywords" if r["mode"] != "warmup" else ""))
            for m in rc["mentions"][:20]:
                L.append(f"  step {m['step']} agent {m['agent']} {m['action']}: {m['text'][:160]!r}")
    for c in cmps:
        L.append(f"\n== {c['branch']} vs {c['ctrl']} (same RNG key; differences are the seed post's effect)")
        L.append(f"{'step':>4} {'same prompt':>12} {'same actions':>13} {'diverged agents':>16}")
        for s in c["per_step"]:
            L.append(f"{s['step']:>4} {s['same_prompt']:>5}/{s['calls']:<6} {s['same_actions']:>5}/{s['agent_steps']:<7}"
                     f" {s.get('diverged_agents_so_far', 0):>16}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--keywords", help="comma-separated; default: the seed text's 7+ letter words")
    ap.add_argument("--out")
    a = ap.parse_args()
    kws = [k.strip().lower() for k in a.keywords.split(",") if k.strip()] if a.keywords else None
    phases = jl(os.path.join(a.run, "phases.jsonl"))
    sims, by_arm, seen = [], defaultdict(list), set()
    for ph in phases:
        if ph.get("skipped") or ph.get("do") not in ("warmup", "arm"):
            continue
        bdir = os.path.join(a.run, ph["block"])
        names = ph.get("sims") or list((ph.get("exit_codes") or {}).keys())
        for sim in names:
            if not os.path.exists(os.path.join(bdir, "sim_meta", f"{sim}.json")):
                continue
            if (ph["block"], sim) in seen:  # a resumable sim runs as several segments
                continue
            seen.add((ph["block"], sim))
            r = sim_check(bdir, sim, kws)
            r["block"] = ph["block"]
            sims.append(r)
            if ph["do"] == "arm":
                by_arm[(ph["block"], ph["name"], ph["item"].get("repeat", 0))].append((bdir, r))
    cmps = []
    for key, rs in by_arm.items():
        ctrls = [r for _, r in rs if r["seed_post_id"] is None]
        for bdir, r in rs:
            if r["seed_post_id"] is not None and ctrls:
                cmps.append({**compare(ctrls[0], r, bdir), "block": key[0]})
    diff, dtext = diffusion(sims, cmps)
    text = report(sims, cmps) + "\n" + dtext
    print(text)
    out = {"run": os.path.abspath(a.run), "sims": sims, "vs_ctrl": cmps, "diffusion": diff,
           "report": text}
    with open(a.out or os.path.join(a.run, "rumour_check.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
