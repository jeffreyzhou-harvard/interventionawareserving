"""Logprob-overhead side arm (speculation R5.5, cross-branch X6): replays a sample of
recorded simulation requests twice, with and without top-5 logprobs, in a shuffled order at
fixed concurrency, with the same seed each time. The proxy records every replay (kind
"replay", X-MW-No-Logprobs on the bare half). Writes <out>/replay.jsonl.

Usage: python replay_requests.py --proxy URL --server URL --calls DIR --out DIR [--n 200]
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import json
import os
import random
import time
import urllib.error
import urllib.request

DROP = ("logprobs", "top_logprobs", "rid", "priority")


def post(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def load_calls(d):
    out = []
    for p in sorted(glob.glob(os.path.join(d, "*.jsonl*"))):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            out += [json.loads(line)["request"] for line in f
                    if line.strip() and '"kind": "call"' in line]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--calls", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    reqs = load_calls(a.calls)
    rng = random.Random(a.seed)
    sample = rng.sample(reqs, min(a.n, len(reqs)))
    jobs = [(i, lp) for i in range(len(sample)) for lp in (True, False)]
    rng.shuffle(jobs)
    for _ in range(60):
        if post(a.server + "/flush_cache", {}, {})[0] == 200:
            break
        time.sleep(1)

    def run(job):
        i, lp = job
        body = {k: v for k, v in sample[i].items() if k not in DROP}
        h = {"X-MW-Sim": "replay", "X-MW-Kind": "replay"}
        if not lp:
            h["X-MW-No-Logprobs"] = "1"
        t = time.monotonic()
        st, b = post(a.proxy + "/v1/chat/completions", body, h)
        r = json.loads(b) if st == 200 else {}
        return {"i": i, "logprobs": lp, "status": st, "rid": r.get("id"),
                "usage": r.get("usage"), "client_s": round(time.monotonic() - t, 4)}
    with cf.ThreadPoolExecutor(a.concurrency) as ex, \
            open(os.path.join(a.out, "replay.jsonl"), "a") as f:
        for rec in ex.map(run, jobs):
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
