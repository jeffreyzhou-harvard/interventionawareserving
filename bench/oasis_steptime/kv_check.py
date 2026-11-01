"""Forces KV-pool overflow on a running SGLang server and checks that sglang_hooks recorded it.

Run against a server started with a small --max-total-tokens (stage_check.sh SERVER=1 does,
with MW_SGL_HOOK_DIR=<dir>). Wave 1 sends --n requests at once, each a shared prefix plus its
own suffix, decoding --out tokens with ignore_eos: their prompts plus outputs exceed the pool, so
admission refuses some (NO_TOKEN) and decode growth retracts some. Wave 2 sends new prompts
after wave 1 finished, so wave 1's cached prefixes must be evicted to make room.
Exits 1 unless the hook files hold "loaded", "admit" with NO_TOKEN, "evict" with freed tokens,
and "retract" lines, and every request finished.

Usage: python kv_check.py --server URL --hook-dir DIR [--n 24 --prompt 1500 --out 700]
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import sys
import time
import urllib.request


def gen(server, text, out):
    body = {"text": text, "sampling_params": {"max_new_tokens": out, "ignore_eos": True,
                                              "temperature": 0}}
    req = urllib.request.Request(server + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        x = json.loads(r.read())
    return x["meta_info"]


def wave(server, tag, n, prompt, out):
    shared = " ".join(f"s{i}" for i in range(prompt // 6))  # ~6 tokens per 'sNNN' word
    texts = [shared + " " + " ".join(f"{tag}{j}x{i}" for i in range(prompt // 12))
             for j in range(n)]
    t = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        metas = list(ex.map(lambda s: gen(server, s, out), texts))
    print(f"[kv_check] wave {tag}: {n} requests in {time.time() - t:.1f} s, "
          f"prompt tokens {sum(m['prompt_tokens'] for m in metas)}, "
          f"retractions {sum(m.get('total_retractions') or 0 for m in metas)}")
    return metas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server", required=True)
    p.add_argument("--hook-dir", required=True)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--prompt", type=int, default=1500)
    p.add_argument("--out", type=int, default=700)
    a = p.parse_args()
    metas = wave(a.server, "a", a.n, a.prompt, a.out) + wave(a.server, "b", a.n, a.prompt, a.out)
    time.sleep(2)  # per-second aggregates flush on the next event; poke the server once
    gen(a.server, "flush", 1)
    kinds, patched, refused, freed, retracted = {}, set(), 0, 0, 0
    for f in glob.glob(os.path.join(a.hook_dir, "kv_*.jsonl")):
        for line in open(f):
            x = json.loads(line)
            kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
            if x["kind"] == "loaded":
                patched |= set(x["patched"])
            elif x["kind"] == "admit":
                refused += x["results"].get("NO_TOKEN", 0)
            elif x["kind"] == "evict":
                freed += x["freed"]
            elif x["kind"] == "retract":
                retracted += len(x["retracted"])
    unfinished = sum(1 for m in metas if (m.get("finish_reason") or {}).get("type") != "length")
    print(f"[kv_check] lines {kinds}; patched {sorted(patched)}")
    print(f"[kv_check] admit NO_TOKEN {refused}, evicted tokens {freed}, retracted requests "
          f"{retracted}, requests not finished by length {unfinished}")
    ok = (refused > 0 and freed > 0 and retracted > 0 and not unfinished and
          {"RadixCache.evict", "ScheduleBatch.retract_decode", "PrefillAdder.add_one_req"} <= patched)
    print("[kv_check]", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
