"""Small server cost-model sweep (cross-branch X5, speculation R4.5), through the proxy so
every request is recorded (kind "calib") and joins the server's per-request export by rid.

prefill  prompt length L x cached-prefix fraction f: flush, warm the first f*L tokens with a
         max_tokens=1 request, then time the full prompt with max_tokens=1.
decode   batch size B x context C: flush, send B distinct prompts of about C tokens at once,
         each generating --decode-tokens tokens (ignore_eos), skipping points whose KV need
         exceeds 80% of the server's max_total_num_tokens.
Writes <out>/calibration.jsonl (one line per point, client times; server times are in the
proxy and export records).

Usage: python calibrate.py --proxy URL --server URL --model M --out DIR
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import time
import urllib.error
import urllib.request


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read())
    except Exception:  # noqa: BLE001
        return {}


def words(n, seed):
    rng = random.Random(seed)
    return " ".join(f"w{rng.randint(0, 99999)}" for _ in range(n))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--lengths", default="512,1024,2048,4096,8192")
    p.add_argument("--fractions", default="0,0.5,0.9")
    p.add_argument("--batches", default="1,4,8,16,32,48,64")
    p.add_argument("--contexts", default="1024,4096")
    p.add_argument("--decode-tokens", type=int, default=128)
    p.add_argument("--reps", type=int, default=2)
    # Qwen3's tokenizer splits each 'wNNNNN' into about 6 tokens: timing pilot 56915450 sent
    # 1995 and 7942 prompt tokens for L=1024 and 4096 at the old default of 0.33. The proxy
    # records each request's real prompt_tokens; fit on those, not on L.
    p.add_argument("--words-per-token", type=float, default=0.17,
                   help="synthetic words per token (each 'wNNNNN' is about 6 Qwen3 tokens)")
    a = p.parse_args()
    info = get(a.server + "/get_server_info")
    cap = info.get("max_total_num_tokens") or \
        ((info.get("internal_states") or [{}])[0].get("max_total_num_tokens")) or 60000
    out = open(os.path.join(a.out, "calibration.jsonl"), "a")
    H = {"X-MW-Sim": "calib", "X-MW-Kind": "calib"}

    def chat(content, max_tokens, ignore_eos=False):
        body = {"model": a.model, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_tokens, "temperature": 0}
        if ignore_eos:
            body["ignore_eos"] = True
        t = time.monotonic()
        st, b = post(a.proxy + "/v1/chat/completions", body, H)
        r = json.loads(b) if st == 200 else {}
        return {"status": st, "rid": r.get("id"), "usage": r.get("usage"),
                "client_s": round(time.monotonic() - t, 4)}

    def flush():
        for _ in range(60):
            if post(a.server + "/flush_cache", {})[0] == 200:
                return True
            time.sleep(1)
        return False

    for L in map(int, a.lengths.split(",")):
        for f in map(float, a.fractions.split(",")):
            for r in range(a.reps):
                ok = flush()
                text = words(int(L * a.words_per_token), seed=(L, r).__hash__())
                cut = text[:int(len(text) * f)]
                warm = chat(cut, 1) if f > 0 else None
                full = chat(text, 1)
                out.write(json.dumps({"kind": "prefill", "L": L, "f": f, "rep": r,
                                      "flushed": ok, "warm": warm, "full": full}) + "\n")
                out.flush()
    for C in map(int, a.contexts.split(",")):
        for B in map(int, a.batches.split(",")):
            need = B * (C + a.decode_tokens)
            if need > 0.8 * cap:
                out.write(json.dumps({"kind": "decode", "B": B, "C": C,
                                      "skipped": f"needs {need} > 0.8 x {cap} KV tokens"}) + "\n")
                continue
            ok = flush()
            texts = [words(int(C * a.words_per_token), seed=(C, B, i).__hash__()) for i in range(B)]
            t = time.monotonic()
            with cf.ThreadPoolExecutor(B) as ex:
                res = list(ex.map(lambda s: chat(s, a.decode_tokens, ignore_eos=True), texts))
            out.write(json.dumps({"kind": "decode", "B": B, "C": C, "flushed": ok,
                                  "wall_s": round(time.monotonic() - t, 4), "calls": res}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
