#!/usr/bin/env python3
"""Check the review-fix GPU test (make_w250_fixtest.py) against the scheduler pilot (job 63714890).

For every call of every item in the test run, compare the answer (message content, tool calls with their arguments,
finish reason, and every token's top-5 logprobs) with the same (branch, step, agent, call) in the pilot's reference
item (default `seq`, which matched the A100 run on all 2,640 prompts; all_agent matched seq on every logprob).
Per item: calls, identical answers, first differing step, host-tier hits (server export cached_tokens_details.host),
memo counts, and the LLM-step span (first LLM step start to last end over all branches).

  python fixtest_check.py --run <fixtest run dir> --ref <pilot run dir> --out fixtest_check.json
"""
import argparse
import glob
import gzip
import json
import os
from collections import Counter, defaultdict


def files(d, pattern):
    """<d>/<pattern> and its .gz (job.sh and modal_oasis.py compress the per-call records at the end of a run)."""
    return sorted(glob.glob(os.path.join(d, pattern)) + glob.glob(os.path.join(d, pattern + ".gz")))


def jsonl(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def answer(r):
    ch = ((r.get("response") or {}).get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = [(t.get("id"), (t.get("function") or {}).get("name"), (t.get("function") or {}).get("arguments"))
           for t in m.get("tool_calls") or []]
    lp = [(t.get("token"), t.get("logprob"), [(x.get("token"), x.get("logprob")) for x in t.get("top_logprobs") or []])
          for t in ((ch.get("logprobs") or {}).get("content") or [])]
    return json.dumps([m.get("content"), tcs, ch.get("finish_reason"), lp])


def calls(block_dir, arm=None):
    out = {}
    for f in files(os.path.join(block_dir, "calls"), "*.jsonl"):
        for r in jsonl(f):
            if r.get("kind") != "call" or (arm and r.get("arm") != arm) or r.get("status") != 200:
                continue
            out.setdefault(r["arm"], {})[(r["branch"], r["step"], r["agent"], r["call"])] = r
    return out


def host_hits(block_dir):
    h = defaultdict(lambda: [0, 0])  # arm -> [calls with host hit, host tokens]
    for f in files(os.path.join(block_dir, "server_requests"), "*.log"):
        for d in jsonl(f):
            rid = d.get("id") or ""
            if isinstance(d.get("request_parameters"), dict):
                rid = rid or d["request_parameters"].get("rid", "")
            arm = rid.split(".")[0]
            n = (d.get("cached_tokens_details") or {}).get("host") or 0
            if n:
                h[arm][0] += 1
                h[arm][1] += n
    return h


def spans(block_dir):
    st = defaultdict(list)
    for f in files(os.path.join(block_dir, "steps"), "*.jsonl"):
        for r in jsonl(f):
            if r.get("n_llm", 0) > 0:
                st[r["arm"]].append((r["m_start"], r["m_end"]))
    return {a: max(e for _, e in v) - min(s for s, _ in v) for a, v in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-item", default="seq")
    ap.add_argument("--ref-block", default="lru")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ref = calls(os.path.join(a.ref, a.ref_block), a.ref_item).get(a.ref_item, {})
    ref_ans = {k: answer(r) for k, r in ref.items()}
    out = {"run": a.run, "ref": f"{a.ref}:{a.ref_block}/{a.ref_item}", "ref_calls": len(ref), "blocks": {}}
    for bdir in sorted(glob.glob(os.path.join(a.run, "*", "calls"))):
        bdir = os.path.dirname(bdir)
        blk = os.path.basename(bdir)
        hh, sp = host_hits(bdir), spans(bdir)
        res = {}
        for arm, recs in sorted(calls(bdir).items()):
            if arm in ("warmup", "probe"):
                continue
            same = missing = 0
            diff_steps, diff_keys = Counter(), []
            for k, r in recs.items():
                if k not in ref_ans:
                    missing += 1
                elif answer(r) == ref_ans[k]:
                    same += 1
                else:
                    diff_steps[k[1]] += 1
                    diff_keys.append(k)
            res[arm] = {"calls": len(recs), "identical": same, "not_in_ref": missing,
                        "differ_by_step": dict(sorted(diff_steps.items())), "first_diffs": sorted(diff_keys)[:20],
                        # per branch: the first step with a differing answer, and how many answers differ at that step
                        "first_diff_by_branch": {b: [st, sum(1 for k in diff_keys if k[0] == b and k[1] == st)]
                                                 for b, st in sorted({b: min(k[1] for k in diff_keys if k[0] == b)
                                                                      for b in {k[0] for k in diff_keys}}.items())},
                        "branches": len({k[0] for k in recs}),
                        "memo": dict(Counter(r.get("memo") for r in recs.values())),
                        "host_hit_calls": hh.get(arm, [0, 0])[0], "host_tokens": hh.get(arm, [0, 0])[1],
                        "llm_span_s": round(sp[arm], 1) if arm in sp else None}
        out["blocks"][blk] = res
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    for blk, res in out["blocks"].items():
        for arm, r in res.items():
            print(blk, arm, {k: r[k] for k in ("calls", "identical", "not_in_ref", "differ_by_step", "memo",
                                                "host_hit_calls", "llm_span_s")})


if __name__ == "__main__":
    main()
