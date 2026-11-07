"""Determinism probe: resend recorded prompts to the server one at a time (no batching) and
compare with the replies recorded during the batched runs. MAC decodes greedily, so any
difference comes from batch composition / prefix caching (numerics), not sampling.

Writes OUT/replay.jsonl.gz (one line per prompt: run, message id, same text, first differing
character, token logprob deltas) and prints a summary.
Usage: replay.py OUT BASE_URL MODEL [--n 300]
"""
import argparse, glob, gzip, json, random, time

from openai import OpenAI

p = argparse.ArgumentParser()
p.add_argument("out"); p.add_argument("base_url"); p.add_argument("model")
p.add_argument("--n", type=int, default=300)
a = p.parse_args()
calls = []
for f in sorted(glob.glob(f"{a.out}/*/calls.jsonl.gz")):
    run = f.split("/")[-2]
    with gzip.open(f, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("content") is not None and not r.get("error"):
                calls.append((run, r))
random.Random(0).shuffle(calls)
calls = calls[: a.n]
cli = OpenAI(base_url=a.base_url, api_key="x", timeout=600, max_retries=0)
out, same, t0 = [], 0, time.time()
for run, r in calls:
    resp = cli.chat.completions.create(model=a.model, messages=r["messages"], temperature=0.0,
                                       stop=["<|eot_id|>", "<|end_of_text|>"], logprobs=True,
                                       top_logprobs=5)
    c = resp.choices[0].message.content
    s = c == r["content"]
    same += s
    k = next((i for i, (x, y) in enumerate(zip(c, r["content"])) if x != y),
             None if s else min(len(c), len(r["content"])))
    lp0 = [t["logprob"] for t in ((r.get("logprobs") or {}).get("content") or [])]
    lp1 = [t.logprob for t in (resp.choices[0].logprobs.content or [])] if resp.choices[0].logprobs else []
    d = [abs(x - y) for x, y in zip(lp0, lp1)]
    out.append({"run": run, "message_id": r["message_id"], "caller": r.get("caller"), "same": s,
                "first_diff_char": k, "len_rec": len(r["content"]), "len_new": len(c),
                "max_abs_logprob_delta": max(d) if d else None, "replay": c})
with gzip.open(f"{a.out}/replay.jsonl.gz", "wt") as fh:
    for o in out:
        fh.write(json.dumps(o) + "\n")
n = len(out)
print(f"replayed {n} prompts one at a time in {time.time()-t0:.0f}s: {same} identical "
      f"({100*same/max(n,1):.1f}%)")
dd = sorted(o["max_abs_logprob_delta"] for o in out if o["max_abs_logprob_delta"] is not None)
if dd:
    print(f"max |logprob delta| per prompt: median {dd[len(dd)//2]:.2e}, max {dd[-1]:.2e}")
