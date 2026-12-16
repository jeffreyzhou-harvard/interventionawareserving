"""Is a deterministic SGLang server invariant to the prefix cache and to batch composition, at
the prompt lengths the OASIS pilots use? (Michelle's next step 2, 2026-11-06.)

Her cross_job2 finding: nearly every divergence between a concurrent and an isolated run had a
different cached-prefix length for the same prompt (e.g. 10319 vs 57 cached tokens), and 0.6-4%
of calls diverged with equal cached lengths under KV pressure. SGLang's own
`sglang.test.test_deterministic --test-mode radix_cache` checks a 100-token prefix only. This
script asks the same question at 10k+ tokens, against the native /generate API:

  baseline  flush the cache, send the long prompt alone              -> tokens, logprobs
  prefix P  flush, warm the cache with the first ~P tokens of the prompt, generating W tokens
            (--warm-new-tokens, default 0,1,4), send the full prompt  -> compare with baseline.
            W matters: a request that finishes right after prefill inserts only its prompt into
            the radix cache, unless the overlap scheduler ran one decode step for it anyway; the
            server's cached_tokens for the full prompt shows how many tokens the tree held.
  batch N   flush, send the full prompt together with N-1 other long prompts (different text,
            no shared prefix with it)                                -> compare with baseline
  repeat    the baseline again at the end (run-to-run noise with nothing changed)
Every comparison: first differing output token (or none), the number of identical leading
tokens, the largest absolute logprob difference over the common prefix, and the server's
reported cached_tokens. Sampling is seeded (sampling_seed), so with temperature > 0 a
difference is still a system effect, as in the pilots (temperature 0.7).

Usage: python cache_invariance.py --server http://127.0.0.1:30000 --out FILE.json
       [--doc long_prompt.txt] [--target-tokens 12000] [--prefix-lens 57,1000,4096,10319]
       [--batch-sizes 8,32] [--temperature 0.7] [--seed 42] [--max-new-tokens 64] [--rounds 2]
       [--warm-new-tokens 0,1,4]
"""
import argparse
import concurrent.futures as cf
import json
import os
import time

import requests


def load_doc(path):
    if path:
        return open(path, encoding="utf-8").read()
    import sglang.test as t  # the long prompt sglang's own determinism test uses
    return open(os.path.join(os.path.dirname(t.__file__), "long_prompt.txt"), encoding="utf-8").read()


def cut_at_space(text, n_chars):
    """A prefix of about n_chars characters ending at a space, so it tokenizes to a prefix of
    the full text's tokens (BPE tokens start at word boundaries)."""
    n_chars = min(n_chars, len(text))
    i = text.rfind(" ", 0, n_chars)
    return text[: i if i > 0 else n_chars]


class Server:
    def __init__(self, base, temperature, seed, max_new_tokens):
        self.base, self.t, self.seed, self.n = base, temperature, seed, max_new_tokens

    def flush(self):
        for _ in range(60):
            r = requests.post(self.base + "/flush_cache", timeout=60)
            if r.status_code == 200:
                return True
            time.sleep(1)
        return False

    def generate(self, text, max_new_tokens=None, logprob=True):
        body = {"text": text,
                "sampling_params": {"temperature": self.t,
                                    "max_new_tokens": self.n if max_new_tokens is None else max_new_tokens,
                                    "sampling_seed": self.seed},
                "return_logprob": logprob}
        t0 = time.time()
        r = requests.post(self.base + "/generate", json=body, timeout=3600)
        r.raise_for_status()
        ret = r.json()
        ret = ret[0] if isinstance(ret, list) else ret
        mi = ret.get("meta_info") or {}
        return {"ids": ret.get("output_ids") or [x[1] for x in mi.get("output_token_logprobs") or []],
                "logprobs": [x[0] for x in mi.get("output_token_logprobs") or []],
                "prompt_tokens": mi.get("prompt_tokens"), "cached_tokens": mi.get("cached_tokens"),
                "completion_tokens": mi.get("completion_tokens"), "finish": mi.get("finish_reason"),
                "wall_s": round(time.time() - t0, 2), "text": (ret.get("text") or "")[:200]}


def compare(a, b):
    n = min(len(a["ids"]), len(b["ids"]))
    first = next((i for i in range(n) if a["ids"][i] != b["ids"][i]), None)
    common = n if first is None else first
    lp = [abs(x - y) for x, y in zip(a["logprobs"][:common], b["logprobs"][:common])]
    mx = max(lp) if lp else 0.0
    same = first is None and len(a["ids"]) == len(b["ids"])
    return {"identical_tokens": same, "bitwise": same and mx == 0.0,
            "first_diff_token": first, "common_tokens": common,
            "max_abs_logprob_diff": mx,
            "cached_tokens": b["cached_tokens"], "prompt_tokens": b["prompt_tokens"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--doc")
    ap.add_argument("--target-tokens", type=int, default=12000)
    ap.add_argument("--prefix-lens", default="57,1000,4096,10319")
    ap.add_argument("--batch-sizes", default="8,32")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warm-new-tokens", default="0,1,4",
                    help="max_new_tokens of the warm-up request, one variant each")
    a = ap.parse_args()
    doc = load_doc(a.doc)
    chars_per_token = 4  # rough; the server reports the real prompt_tokens
    need = a.target_tokens * chars_per_token
    body = (doc + "\n\n") * (need // len(doc) + 1)
    question = "\n\nIn one paragraph, what are the three most important points above?"
    prompt = cut_at_space(body, need) + question
    # other prompts: the same material from different offsets, so they share no prefix with
    # the test prompt (the first characters differ) but are as long
    others = []
    for j in range(64):
        off = (j + 1) * 997 % max(1, len(body) - need - 1)
        others.append(cut_at_space(body[off:], need) + f"\n\nSummarise the above in {j + 2} sentences.")
    srv = Server(a.server, a.temperature, a.seed, a.max_new_tokens)
    out = {"config": vars(a), "prompt_chars": len(prompt), "rounds": []}
    for rnd in range(a.rounds):
        rec = {"round": rnd}
        assert srv.flush()
        base = srv.generate(prompt)
        rec["baseline"] = base
        print(f"[round {rnd}] baseline: prompt_tokens={base['prompt_tokens']} cached={base['cached_tokens']} "
              f"out={len(base['ids'])} tokens, {base['wall_s']} s", flush=True)
        rec["prefix"] = {}
        warm_ns = [int(x) for x in a.warm_new_tokens.split(",") if x.strip()]
        for p in [int(x) for x in a.prefix_lens.split(",") if x.strip()]:
            for w in warm_ns:
                assert srv.flush()
                warm = srv.generate(cut_at_space(prompt, p * chars_per_token), max_new_tokens=w, logprob=False)
                r = srv.generate(prompt)
                c = compare(base, r)
                c["warm_prompt_tokens"] = warm["prompt_tokens"]
                c["warm_new_tokens"] = w
                c["warm_output_tokens"] = len(warm["ids"])
                rec["prefix"][f"{p}/w{w}"] = c
                print(f"[round {rnd}] prefix ~{p} warm_new={w}: warmed {warm['prompt_tokens']}+{len(warm['ids'])} tokens, "
                      f"cached={r['cached_tokens']}: bitwise={c['bitwise']} first_diff={c['first_diff_token']} "
                      f"max|dlogprob|={c['max_abs_logprob_diff']:.3e}", flush=True)
        rec["batch"] = {}
        for n in [int(x) for x in a.batch_sizes.split(",") if x.strip()]:
            assert srv.flush()
            with cf.ThreadPoolExecutor(n) as ex:
                futs = [ex.submit(srv.generate, o) for o in others[: n - 1]]
                time.sleep(0.5)  # the others are queued or running when the test prompt arrives
                r = srv.generate(prompt)
                for f in futs:
                    f.result()
            c = compare(base, r)
            rec["batch"][str(n)] = c
            print(f"[round {rnd}] batch {n}: cached={r['cached_tokens']}: bitwise={c['bitwise']} "
                  f"first_diff={c['first_diff_token']} max|dlogprob|={c['max_abs_logprob_diff']:.3e}", flush=True)
        assert srv.flush()
        again = srv.generate(prompt)
        rec["repeat"] = compare(base, again)
        print(f"[round {rnd}] repeat cold: bitwise={rec['repeat']['bitwise']} "
              f"max|dlogprob|={rec['repeat']['max_abs_logprob_diff']:.3e}", flush=True)
        out["rounds"].append(rec)
    out["verdict"] = {
        "prefix_invariant": all(c["identical_tokens"] and c["max_abs_logprob_diff"] == 0
                                for r in out["rounds"] for c in r["prefix"].values()),
        "batch_invariant": all(c["identical_tokens"] and c["max_abs_logprob_diff"] == 0
                               for r in out["rounds"] for c in r["batch"].values()),
        "repeat_stable": all(r["repeat"]["identical_tokens"] and r["repeat"]["max_abs_logprob_diff"] == 0
                             for r in out["rounds"])}
    print(json.dumps(out["verdict"]))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
