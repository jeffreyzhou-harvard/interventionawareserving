#!/usr/bin/env python3
"""Analyse the normal-server speed-up run (make_w250_normal.py, plans/w250/normal8.json).

Per item (agent_a, agent_b, agent_memo in block opt; seq_a, seq_b in block seq):
  item_s, llm_span_s   as in pilot_check.py (seq: sum over branches of first-LLM-step start to last end; concurrent:
                       first start to last end over all branches)
  hit_pct              cached / prompt tokens over calls the server answered (memo hits and waits left out)
  computed_prefill     prompt - cached tokens over those calls
  memo                 leader / hit / wait counts (agent_memo only)
  shared_prompt_pct    per LLM step: share of calls whose prompt (request messages) is byte-identical to the same
                       (agent, call) in at least one other branch of the same item. This is the cross-branch reuse
                       normal-mode sampling erodes; deterministic runs keep it (93% at step 7 in job 63508559).
  same_as_rep_pct      seq_b vs seq_a and agent_b vs agent_a: share of (branch, step, agent, call) with the same
                       prompt in both repeats (run-to-run drift under normal sampling)
Speed-ups: mean(seq_a, seq_b) / item, for llm_span_s and item_s, next to the deterministic references on the same
slice type (pilot 63714890: seq 7,859 s, all_agent 5,404 s; evpf 64480993 agent_memo 5,121 s; LLM-step spans).

  python branchserve/normal_check.py --run <run dir> --out normal_check.json
"""
import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict

ITEMS = {"opt": ("agent_a", "agent_b", "agent_memo"), "seq": ("seq_a", "seq_b")}
DET_REF = {"seq": 7859, "all_agent": 5404, "evpf_agent_memo": 5121}


def jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def span(rows, seq):
    if not rows:
        return None
    if seq:
        by = defaultdict(list)
        for b, s, e in rows:
            by[b].append((s, e))
        return sum(max(e for _, e in v) - min(s for s, _ in v) for v in by.values())
    return max(e for _, _, e in rows) - min(s for _, s, _ in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = {it for v in ITEMS.values() for it in v}
    wall = {}
    for r in jsonl(os.path.join(a.run, "phases.jsonl")):
        if r.get("do") in ("rounds", "adaptive") and r.get("name") in names and r.get("m_end"):
            w = wall.setdefault(r["name"], {"item_s": 0.0, "ok": True})
            w["item_s"] += r["m_end"] - r["m_start"]   # rounds may log one record per job when resumed
            w["ok"] = w["ok"] and bool(r.get("ok"))
    items, prompts = {}, {}
    for block, its in ITEMS.items():
        bdir = os.path.join(a.run, block)
        steps = defaultdict(list)
        for f in glob.glob(os.path.join(bdir, "steps", "*.jsonl")):
            for r in jsonl(f):
                if r.get("arm") in its and r.get("n_llm", 0) > 0:
                    steps[r["arm"]].append((r["branch"], r["m_start"], r["m_end"]))
        acc = {it: defaultdict(int) for it in its}
        ph = {it: {} for it in its}  # (branch, step, agent, call) -> prompt hash
        for f in glob.glob(os.path.join(bdir, "calls", "*.jsonl")):
            for r in jsonl(f):
                it = r.get("arm")
                if it not in its or r.get("kind") != "call":
                    continue
                c = acc[it]
                c["calls"] += 1
                if r.get("status") != 200:
                    c["non_200"] += 1
                    continue
                if r.get("memo"):
                    c[f"memo_{r['memo']}"] += 1
                msgs = (r.get("request") or {}).get("messages")
                if msgs is not None:
                    h = hashlib.sha1(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
                    ph[it][(r["branch"], r["step"], r["agent"], r["call"])] = h
                if r.get("memo") in ("hit", "wait"):
                    continue  # usage copied from the leader: no server work
                u = r.get("usage") or {}
                p = u.get("prompt_tokens") or 0
                k = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                c["prompt_tok"] += p
                c["cached_tok"] += k
        for it in its:
            c = acc[it]
            by_step = defaultdict(lambda: defaultdict(set))  # step -> (agent, call) -> branches per hash
            for (b, s, ag, cl), h in ph[it].items():
                by_step[s][(ag, cl, h)].add(b)
            shared = {}
            for s, d in sorted(by_step.items()):
                tot = sum(len(v) for v in d.values())
                shared[s] = round(100 * sum(len(v) for v in d.values() if len(v) > 1) / tot, 1) if tot else None
            items[it] = {**wall.get(it, {}), "llm_span_s": span(steps.get(it), block == "seq"),
                         "calls": c["calls"], "non_200": c["non_200"],
                         "hit_pct": round(100 * c["cached_tok"] / c["prompt_tok"], 2) if c["prompt_tok"] else None,
                         "computed_prefill": c["prompt_tok"] - c["cached_tok"],
                         "memo": {k[5:]: v for k, v in c.items() if k.startswith("memo_")} or None,
                         "shared_prompt_pct": shared}
            prompts[it] = ph[it]
    for x, y in (("seq_b", "seq_a"), ("agent_b", "agent_a")):
        common = set(prompts.get(x, {})) & set(prompts.get(y, {}))
        if common:
            items[x]["same_as_rep_pct"] = round(100 * sum(prompts[x][k] == prompts[y][k] for k in common)
                                                / len(common), 1)
    out = {"run": a.run, "det_ref_llm_span_s": DET_REF, "items": items, "speedup": {}}
    for k in ("llm_span_s", "item_s"):
        base = [items[s][k] for s in ("seq_a", "seq_b") if items.get(s, {}).get(k)]
        if not base:
            continue
        m = sum(base) / len(base)
        out["speedup"][k] = {"seq_mean": round(m, 1), "seq_spread_pct": round(100 * (max(base) - min(base)) / m, 1),
                             **{it: round(m / items[it][k], 3) for it in ITEMS["opt"] if items.get(it, {}).get(k)}}
    out["speedup"]["det_ref_llm_span"] = {"all_agent": round(DET_REF["seq"] / DET_REF["all_agent"], 3),
                                          "evpf_agent_memo": round(DET_REF["seq"] / DET_REF["evpf_agent_memo"], 3)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"speedup": out["speedup"],
                      "items": {it: {k: v.get(k) for k in ("llm_span_s", "item_s", "hit_pct", "calls", "non_200",
                                                           "memo", "same_as_rep_pct")}
                                for it, v in items.items()}}, indent=1))


if __name__ == "__main__":
    main()
