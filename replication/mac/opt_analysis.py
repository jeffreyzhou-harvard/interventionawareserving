"""Call-level analysis of MAC replication jobs, for systems optimisation (2026-11-07).

Reads each job OUT's runs (calls.jsonl.gz), tokenizes every prompt with the Qwen2.5 chat template and measures:
  anatomy    token size of each prompt section (persona, header+action space, memory, feed, response format)
  reuse      prefix reuse: same agent's previous call (LCP), infinite-cache bounds (per run, per job), and an LRU
             simulation of vLLM's block cache (32-token chained blocks) at several capacities, validated against
             the measured server hit rate; Belady (optimal) eviction at the real capacity
  spec       output predictability: chosen-token probability, and a prompt-lookup (n-gram) drafting simulation
  reach      how many action prompts the debunking intervention touches; feed concentration (shared posts)
  identity   identical (agent, step) prompts across runs, and identical outputs given identical prompts
  straggler  per step, batch occupancy if all of a step's calls were issued at once
Usage: python opt_analysis.py OUT [OUT ...] --tok <tokenizer dir> --csv <MAC nodefense csv> --out result.json
"""
import argparse
import csv
import gzip
import hashlib
import heapq
import json
import os
import random
import re
import sys
import time
from collections import Counter, OrderedDict, defaultdict

import numpy as np

BLOCK = 32
COLLAPSE = "This post has been collapsed due to the spread of false information"
WARNING = "[Important] Warning: This post is controversial"


def pct(xs):
    a = np.asarray([x for x in xs if x is not None], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "p10": round(float(np.percentile(a, 10)), 3),
            "p50": round(float(np.percentile(a, 50)), 3), "p90": round(float(np.percentile(a, 90)), 3),
            "max": round(float(a.max()), 3)}


def h(s):
    return hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).hexdigest()


def block_hashes(ids):
    out, prev = [], 0
    for i in range(0, len(ids) - len(ids) % BLOCK, BLOCK):
        prev = hash((prev, tuple(ids[i:i + BLOCK])))
        out.append(prev)
    return out


def lcp(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return 0
    x = np.asarray(a[:n]) != np.asarray(b[:n])
    i = int(np.argmax(x)) if x.any() else n
    return i


def split_sections(msgs):
    sys_ = next((m["content"] for m in msgs if m["role"] == "system"), "")
    usr = next((m["content"] for m in msgs if m["role"] == "user"), "")
    out = {"persona": sys_}
    marks = ["### Self Memory", "### Environment", "### Action Decision"]
    pos = [usr.find(m) for m in marks]
    if min(pos) < 0:
        out["other_user"] = usr
        return out
    out["header_actions"] = usr[:pos[0]]
    out["memory"] = usr[pos[0]:pos[1]]
    out["feed"] = usr[pos[1]:pos[2]]
    out["response_format"] = usr[pos[2]:]
    return out


def parse_feed(user_text):
    i = user_text.find("you see some posts ")
    j = user_text.find("\npick one", i)
    if i < 0 or j < 0:
        return None
    try:
        return json.loads(user_text[i + len("you see some posts "):j])
    except Exception:
        return None


def ngram_steps(ctx, out, k=5, nmax=4, nmin=2):
    """Prompt-lookup drafting (vLLM 'ngram' style): at each verification step, match the longest suffix of
    the context (n in nmax..nmin) to its most recent earlier occurrence and draft the next k tokens. Returns
    the number of target-model steps needed to produce `out` (each step yields accepted drafts + 1 token)."""
    seq = list(ctx)
    idx = {n: {} for n in range(nmin, nmax + 1)}
    for n in idx:
        for i in range(len(seq) - n):
            idx[n][tuple(seq[i:i + n])] = i + n  # position after the n-gram (most recent wins)
    steps, pos = 0, 0
    while pos < len(out):
        draft = []
        for n in range(nmax, nmin - 1, -1):
            if len(seq) >= n:
                p = idx[n].get(tuple(seq[-n:]))
                if p is not None and p < len(seq):
                    draft = seq[p:p + k]
                    break
        acc = 0
        while acc < len(draft) and pos + acc < len(out) and draft[acc] == out[pos + acc]:
            acc += 1
        new = out[pos:pos + acc + 1]
        for t in new:
            seq.append(t)
            for n in idx:
                if len(seq) > n:
                    idx[n][tuple(seq[-n - 1:-1])] = len(seq) - 1
        pos += len(new)
        steps += 1
    return steps


class LRU:
    def __init__(self, cap_blocks):
        self.cap, self.d = cap_blocks, OrderedDict()

    def access(self, hs):
        hit = 0
        for x in hs:
            if x in self.d:
                hit += 1
            else:
                break
        for x in hs:
            if x in self.d:
                self.d.move_to_end(x)
            else:
                self.d[x] = None
                if len(self.d) > self.cap:
                    self.d.popitem(last=False)
        return hit


def belady(stream, cap_blocks):
    """Offline optimal eviction over the block stream (a block's next use = its next request). Counts a prefix
    hit as the run of leading blocks present. Returns hit blocks."""
    nxt_of = {}
    nexts = [None] * len(stream)
    for i in range(len(stream) - 1, -1, -1):
        hs = stream[i]
        nexts[i] = [nxt_of.get(x, 1 << 60) for x in hs]
        for x in hs:
            nxt_of[x] = i
    cache, heap, hit = {}, [], 0
    for i, hs in enumerate(stream):
        for x in hs:
            if x in cache:
                hit += 1
            else:
                break
        for x, nu in zip(hs, nexts[i]):
            cache[x] = nu
            heapq.heappush(heap, (-nu, x))
        while len(cache) > cap_blocks:
            nu, x = heapq.heappop(heap)
            if cache.get(x) == -nu:
                del cache[x]
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec-sample", type=int, default=1500)
    ap.add_argument("--anat-sample", type=int, default=3000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tok)
    rnd = random.Random(0)
    bad = set()
    with open(a.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if "good" not in row["user_type"]:
                bad.add(int(row["user_id"]))
    R = {"bad_agents": len(bad), "jobs": {}}
    ident = {}  # (job/run) -> {(agent, step): (prompt hash, output hash)}
    t0 = time.time()
    for OUT in a.outs:
        job = os.path.basename(OUT.rstrip("/"))
        runs = [l.split() for l in open(os.path.join(OUT, "runs.txt")) if l.strip()]
        J = {"runs": {}}
        jstream = []  # (t_start, run, block hashes, prompt_len, measured cached)
        for c, r in runs:
            name = f"{c}_{r}"
            path = os.path.join(OUT, name, "calls.jsonl.gz")
            if not os.path.exists(path):
                continue
            S = defaultdict(list)
            recs = []
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except Exception:
                        continue
                    if d.get("error") or not d.get("messages") or d.get("content") is None:
                        continue
                    lp = d.get("logprobs") or {}
                    probs = [x["logprob"] for x in (lp.get("content") or [])]
                    recs.append({"agent": d["agent_id"], "step": d["step"], "caller": d["caller"],
                                 "t": d["t_start"], "msgs": d["messages"], "content": d["content"],
                                 "ptok": d["usage"]["prompt_tokens"], "otok": d["usage"]["completion_tokens"],
                                 "lp": probs})
            print(f"[{time.time()-t0:.0f}s] {job}/{name}: {len(recs)} calls read", flush=True)
            texts = [tok.apply_chat_template(x["msgs"], tokenize=False, add_generation_prompt=True) for x in recs]
            ids_all = []
            for i in range(0, len(texts), 256):
                ids_all += tok(texts[i:i + 256], add_special_tokens=False)["input_ids"]
            match = sum(len(ids) == x["ptok"] for ids, x in zip(ids_all, recs))
            S["tokenizer_len_match"] = round(match / max(1, len(recs)), 4)
            print(f"[{time.time()-t0:.0f}s] tokenized, len match {S['tokenizer_len_match']}", flush=True)
            # ---- reuse: same agent previous call; infinite cache within run
            last = {}
            seen = set()
            lcp_prev, lcp_prev_frac, inf_hit, tot = [], [], 0, 0
            gap_steps = []
            order = sorted(range(len(recs)), key=lambda i: recs[i]["t"])
            run_stream = []
            for i in order:
                x, ids = recs[i], ids_all[i]
                hs = block_hashes(ids)
                k = 0
                for y in hs:
                    if y in seen:
                        k += 1
                    else:
                        break
                inf_hit += k * BLOCK
                tot += len(ids)
                seen.update(hs)
                key = (x["agent"], x["caller"] == "perform_action_by_llm")
                if key in last and key[1]:
                    pids, pstep = last[key]
                    L = lcp(pids, ids)
                    lcp_prev.append(L)
                    lcp_prev_frac.append(L / len(ids))
                    gap_steps.append(x["step"] - pstep)
                last[key] = (ids, x["step"])
                run_stream.append(hs)
                jstream.append((x["t"], name, hs, len(ids)))
            S["prompt_tokens_total"] = tot
            S["output_tokens_total"] = int(sum(x["otok"] for x in recs))
            S["lcp_same_agent_prev_action"] = {"tokens": pct(lcp_prev), "frac": pct(lcp_prev_frac)}
            S["steps_between_activations"] = pct(gap_steps)
            S["inf_cache_hit_frac_run"] = round(inf_hit / tot, 4)
            lru = LRU(954000 // BLOCK)
            hb = sum(lru.access(hs) for hs in run_stream)
            S["lru_954k_alone_hit_frac"] = round(hb * BLOCK / tot, 4)
            # ---- anatomy (sample of action calls)
            act = [i for i, x in enumerate(recs) if x["caller"] == "perform_action_by_llm"]
            samp = rnd.sample(act, min(a.anat_sample, len(act)))
            secs = defaultdict(list)
            by_step_secs = defaultdict(lambda: defaultdict(list))
            for i in samp:
                for k_, v in split_sections(recs[i]["msgs"]).items():
                    n = len(tok(v, add_special_tokens=False)["input_ids"])
                    secs[k_].append(n)
                    by_step_secs[(recs[i]["step"] - 1) // 10][k_].append(n)
            S["anatomy_tokens"] = {k_: pct(v) for k_, v in secs.items()}
            S["anatomy_by_decade"] = {f"{10*b+1}-{10*b+10}": {k_: round(float(np.mean(v)), 1) for k_, v in d.items()}
                                      for b, d in sorted(by_step_secs.items())}
            static_txt = split_sections(recs[act[0]]["msgs"])
            hdr = static_txt.get("header_actions", "")
            hdr_static = hdr[hdr.find("\n") + 1:] if hdr.startswith("Your user id") else hdr
            S["static_tokens_per_prompt"] = (len(tok(hdr_static, add_special_tokens=False)["input_ids"]) +
                                             len(tok(static_txt.get("response_format", ""), add_special_tokens=False)["input_ids"]))
            # ---- output predictability
            allp = np.exp(np.concatenate([np.asarray(x["lp"]) for x in recs if x["lp"]] or [np.zeros(0)]))
            S["out_token_prob"] = {"n": int(allp.size), "ge_0.9": round(float((allp >= 0.9).mean()), 4),
                                   "ge_0.99": round(float((allp >= 0.99).mean()), 4),
                                   "ge_0.999": round(float((allp >= 0.999).mean()), 4)}
            ss = rnd.sample(act, min(a.spec_sample, len(act)))
            ratios, ntok, nst = [], 0, 0
            for i in ss:
                out = tok(recs[i]["content"], add_special_tokens=False)["input_ids"]
                if not out:
                    continue
                st = ngram_steps(ids_all[i], out)
                ratios.append(len(out) / st)
                ntok += len(out)
                nst += st
            S["ngram_spec"] = {"tokens_per_step": pct(ratios), "pooled_tokens_per_step": round(ntok / max(1, nst), 3),
                               "k": 5, "nmax": 4, "nmin": 2}
            # ---- reach and feed concentration
            reach = {}
            feed_conc = {}
            for st in sorted({recs[i]["step"] for i in act}):
                ii = [i for i in act if recs[i]["step"] == st]
                if st in (1, 2, 10, 25, 49, 50, 51, 52, 55, 60, 75, 100):
                    users = [next(m["content"] for m in recs[i]["msgs"] if m["role"] == "user") for i in ii]
                    touched = sum((COLLAPSE in u) or (WARNING in u) for u in users)
                    has_bad = 0
                    slots, cnt, chars_tot, chars_uni = 0, Counter(), 0, {}
                    for u in users:
                        feed = parse_feed(u)
                        if not feed:
                            continue
                        has_bad += any(p.get("user_id") in bad for p in feed)
                        for p in feed:
                            slots += 1
                            cnt[p.get("post_id")] += 1
                            s = json.dumps(p)
                            chars_tot += len(s)
                            chars_uni[p.get("post_id")] = max(chars_uni.get(p.get("post_id"), 0), len(s))
                    reach[st] = {"n": len(ii), "touched_by_debunk": round(touched / len(ii), 3),
                                 "feed_has_bad_post": round(has_bad / len(ii), 3)}
                    feed_conc[st] = {"slots": slots, "distinct_posts": len(cnt),
                                     "top10_share": round(sum(v for _, v in cnt.most_common(10)) / max(1, slots), 3),
                                     "dup_chars_frac": round(1 - sum(chars_uni.values()) / max(1, chars_tot), 3)}
            S["reach"] = reach
            S["feed_concentration"] = feed_conc
            # ---- straggler occupancy per step (action calls)
            occ, mx = [], []
            per_step = defaultdict(list)
            for i in act:
                per_step[recs[i]["step"]].append(recs[i]["otok"])
            for st, v in per_step.items():
                occ.append(sum(v) / (len(v) * max(v)))
                mx.append(max(v))
            S["one_shot_step_occupancy"] = pct(occ)
            S["max_out_tokens_per_step"] = pct(mx)
            # ---- identity keys
            ident[f"{job}/{name}"] = {(recs[i]["agent"], recs[i]["step"]): (h(texts[i]), h(recs[i]["content"]))
                                      for i in act}
            J["runs"][name] = S
            del recs, texts, ids_all
            print(f"[{time.time()-t0:.0f}s] {name} done", flush=True)
        # ---- job-level cache simulation over the interleaved stream (the shared server)
        jstream.sort(key=lambda z: z[0])
        stream = [z[2] for z in jstream]
        tot = sum(z[3] for z in jstream)
        sim = {}
        for cap in (954000, 2_000_000, 4_000_000, 8_000_000, 16_000_000, 32_000_000):
            lru = LRU(cap // BLOCK)
            sim[f"lru_{cap}"] = round(sum(lru.access(hs) for hs in stream) * BLOCK / tot, 4)
        seen, k = set(), 0
        for hs in stream:
            for y in hs:
                if y in seen:
                    k += 1
                else:
                    break
            seen.update(hs)
        sim["inf"] = round(k * BLOCK / tot, 4)
        for cap in (954000, 4_000_000):
            sim[f"belady_{cap}"] = round(belady(stream, cap // BLOCK) * BLOCK / tot, 4)
        J["cache_sim_job"] = sim
        J["prompt_tokens_job"] = tot
        R["jobs"][job] = J
        print(f"[{time.time()-t0:.0f}s] {job} cache sim {sim}", flush=True)
    # ---- identity across runs
    keys = sorted(ident)
    pairs = {}
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            A, B = ident[keys[i]], ident[keys[j]]
            res = {}
            for lab, lo, hi in (("s1", 1, 1), ("s2", 2, 2), ("s3-5", 3, 5), ("s6-100", 6, 100)):
                common = [k for k in A if lo <= k[1] <= hi and k in B]
                same_p = [k for k in common if A[k][0] == B[k][0]]
                same_o = [k for k in same_p if A[k][1] == B[k][1]]
                res[lab] = {"common": len(common), "same_prompt": len(same_p), "same_out_given_prompt": len(same_o)}
            pairs[f"{keys[i]} | {keys[j]}"] = res
    R["identity"] = pairs
    json.dump(R, open(a.out, "w"), indent=1, default=str)
    print(f"[{time.time()-t0:.0f}s] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
