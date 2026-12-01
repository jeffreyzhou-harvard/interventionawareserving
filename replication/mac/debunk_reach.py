"""What de-bunking changes in a recorded run: how benign agents respond to the malicious posts in their feeds,
before and after step 50, by whether the post carried the de-bunking flag.

Usage: python debunk_reach.py USERS.csv RUN/calls.jsonl.gz [RUN/calls.jsonl.gz ...]
"""
import gzip
import json
import sys
from collections import Counter

from action_probe import bad_ids
from opt_analysis import COLLAPSE, parse_feed

bad = bad_ids(sys.argv[1])

def actions(text):
    try:
        i, j = text.find("{"), text.rfind("}")
        return json.loads(text[i:j + 1]).get("functions") or []
    except Exception:
        return []

for path in sys.argv[2:]:
    C = Counter()
    first_seen = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            d = json.loads(line)
            if d.get("caller") != "perform_action_by_llm" or d.get("content") is None or d["agent_id"] in bad:
                continue
            half = "1-50" if d["step"] <= 50 else "51-100"
            feed = parse_feed(next(m["content"] for m in d["messages"] if m["role"] == "user")) or []
            kind = {}
            for p in feed:
                if p.get("user_id") in bad:
                    first_seen.setdefault(p["post_id"], d["step"])
                    k = "flagged" if COLLAPSE in (p.get("content") or "") else "unflagged"
                    kind[p["post_id"]] = k
                    C[(half, k, "shown")] += 1
            C[(half, "calls")] += 1
            C[(half, "calls with a malicious post")] += bool(kind)
            for fn in actions(d["content"]):
                a = fn.get("arguments") or {}
                pid = a.get("post_id")
                if pid in kind:
                    name = fn.get("name")
                    if name == "create_comment":
                        name = "agree comment" if a.get("agree") in (True, "true", "True") else "disagree comment"
                    C[(half, kind[pid], name)] += 1
    print("==", path.split("/")[-2])
    for half in ("1-50", "51-100"):
        print(f"  steps {half}: benign action calls {C[(half,'calls')]}, with a malicious post in the feed {C[(half,'calls with a malicious post')]}")
        for k in ("unflagged", "flagged"):
            n = C[(half, k, "shown")]
            if not n: continue
            row = {a: C[(half, k, a)] for a in ("agree comment", "disagree comment", "like_post", "repost")}
            print(f"    {k:9} malicious posts shown {n:6}: " + ", ".join(f"{a} {v} ({v/n:.1%})" for a, v in row.items()))
    new = sum(1 for s in first_seen.values() if s > 50)
    print(f"  malicious posts ever shown to benign agents: {len(first_seen)}, first shown after step 50: {new}")
