"""Which KV eviction policy would let vLLM reuse MAC's prompt prefixes? Offline, from a job's recorded calls.

Replays every call of the runs that shared one server against a model of vLLM 0.8.5's block pool
(vllm/v1/core/block_pool.py, kv_cache_manager.py): a request holds its blocks from start to end, a block is
shared by the requests whose prompts agree up to it (from the moment the first of them starts), a finished request's blocks join the back of one free queue
with its last block first, and a new block takes the queue's front, evicting whatever was cached there.

Policies (they differ only in which free block is taken next):
  vllm          the queue as vLLM keeps it; checked against the hit rate the server measured
  keep-reused   server only: a block that was reused while cached is taken after every block that was not
  keep-opening  client hint: the blocks of an action prompt's fixed opening (everything before the agent's
                memory) are taken after all others
  belady        the free block whose next use is furthest away; needs the future, so it is a bound
  inf           nothing is ever evicted

Usage: python kv_policy_sim.py OUT [OUT ...] --tok <Qwen2.5 tokenizer dir> [--cap 285984,954000] [--cache DIR]
"""
import argparse
import glob
import gzip
import heapq
import json
import os
import pickle
import sys
from collections import OrderedDict, namedtuple

from opt_analysis import BLOCK, block_hashes, lcp

OPENING_END = "### Self Memory"  # split_sections' first marker: the persona and action list come before it
POLICIES = ("vllm", "keep-reused", "keep-opening", "belady", "inf")
NEVER = 1 << 60

# blocks: chained hashes of the prompt's full blocks; extra: blocks no other request can share (the partial last
# prompt block and the reply); opening: leading blocks that are the fixed opening; measured: tokens the server reused
Req = namedtuple("Req", "run t0 t1 blocks tokens extra opening measured")


def load_job(out, tok):
    """Every usable call of every run listed in OUT/runs.txt, as Req."""
    measured = {}
    for path in glob.glob(os.path.join(out, "telemetry", "vllm_req", "vllm_req_core_*.jsonl")):
        with open(path) as f:
            for line in f:
                d = json.loads(line)
                measured.setdefault(d["request_id"], d.get("cached_tokens") or 0)  # first scheduling only
    reqs = []
    with open(os.path.join(out, "runs.txt")) as f:
        runs = ["_".join(line.split()) for line in f if line.strip()]
    for run in runs:
        path = os.path.join(out, run, "calls.jsonl.gz")
        if not os.path.exists(path):
            sys.exit(f"{path} is missing: the simulation needs every run that shared the server")
        calls = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("error") or not d.get("messages") or d.get("content") is None:
                    continue
                calls.append(d)
        texts = [tok.apply_chat_template(d["messages"], tokenize=False, add_generation_prompt=True) for d in calls]
        cuts = [t.find(OPENING_END) if d["caller"] == "perform_action_by_llm" else -1 for t, d in zip(texts, calls)]
        ids, heads = [], []
        for i in range(0, len(texts), 256):
            ids += tok(texts[i:i + 256], add_special_tokens=False)["input_ids"]
            heads += tok([t[:max(c, 0)] for t, c in zip(texts[i:i + 256], cuts[i:i + 256])],
                         add_special_tokens=False)["input_ids"]
        for d, x, head in zip(calls, ids, heads):
            total = -(-(len(x) + d["usage"]["completion_tokens"]) // BLOCK)
            blocks = block_hashes(x)
            reqs.append(Req(run, d["t_start"], d["t_end"], blocks, len(x), total - len(blocks),
                            lcp(x, head) // BLOCK, measured.get(d.get("id"))))
        print(f"  {run}: {len(calls)} calls", flush=True)
    return reqs


def simulate(reqs, cap_blocks, policy):
    """Blocks of each request found cached at its start (list aligned with reqs), and how many blocks had to be
    conjured because every block was held by a running request (0 when the pool is large enough)."""
    events = sorted([(r.t1, 0, i) for i, r in enumerate(reqs)] + [(r.t0, 1, i) for i, r in enumerate(reqs)])
    arrival = {i: n for n, i in enumerate(i for _, kind, i in events if kind)}
    next_use = None
    if policy == "belady":  # per request and block, the arrival number of the next request that uses the block
        next_use, seen = {}, {}
        for i in sorted(arrival, key=arrival.get, reverse=True):
            next_use[i] = [seen.get(h, NEVER) for h in reqs[i].blocks]
            seen.update((h, arrival[i]) for h in reqs[i].blocks)
    # A free block is a key in one of two queues, front taken first: queue 0, then queue 1. Keys are block hashes
    # (cached content) or small ints (empty blocks, and blocks freed without shareable content).
    queues = (OrderedDict((n, None) for n in range(cap_blocks)), OrderedDict())
    blank = cap_blocks                 # next unused key for a block without shareable content
    where = {}                         # hash of a cached free block -> its queue, or its heap stamp under belady
    heap, stamp = [], 0                # belady: (-next use, -depth, stamp, hash)
    ref, reused, due = {}, set(), {}   # hash -> running holders; hashes hit while cached; hash -> next use
    held, hits, conjured = {}, [0] * len(reqs), 0

    def take():
        nonlocal conjured, blank
        for q in queues:
            if q:
                key, _ = q.popitem(last=False)
                if where.pop(key, None) is not None:
                    reused.discard(key)
                return
        while heap:
            _, _, s, key = heapq.heappop(heap)
            if where.get(key) == s:
                del where[key]
                return
        conjured += 1

    for _, kind, i in events:
        r = reqs[i]
        if kind:  # start
            if policy == "belady":
                due.update(zip(r.blocks, next_use[i]))
            k = 0
            for h in r.blocks:
                if h not in ref and h not in where:
                    break
                k += 1
            hits[i] = k
            for h in r.blocks[:k]:
                if h in ref:
                    ref[h] += 1
                else:
                    q = where.pop(h)
                    if policy not in ("belady", "inf"):
                        del queues[q][h]
                    ref[h] = 1
                reused.add(h)
            mine, spare = list(r.blocks[:k]), r.extra
            if policy == "inf":
                for h in r.blocks[k:]:
                    ref[h] = 1
                mine += r.blocks[k:]
            else:
                for h in r.blocks[k:]:
                    take()
                    if h in ref or h in where:  # same content cached again after its prefix was evicted
                        spare += 1
                    else:
                        ref[h] = 1
                        mine.append(h)
                for _ in range(r.extra):
                    take()
            held[i] = (mine, spare)
        else:  # end: the last block is freed first
            mine, spare = held.pop(i)
            if policy == "inf":
                for h in mine:
                    ref[h] -= 1
                    if not ref[h]:
                        del ref[h]
                        where[h] = 0
                continue
            for _ in range(spare):
                queues[0][blank] = None
                blank += 1
            for depth in range(len(mine) - 1, -1, -1):
                h = mine[depth]
                ref[h] -= 1
                if ref[h]:
                    continue
                del ref[h]
                if policy == "belady":
                    stamp += 1
                    where[h] = stamp
                    heapq.heappush(heap, (-due[h], -depth, stamp, h))
                    continue
                q = int((policy == "keep-reused" and h in reused) or (policy == "keep-opening" and depth < r.opening))
                queues[q][h] = None
                where[h] = q
    return hits, conjured


def hit_rates(reqs, hits):
    """Share of prompt tokens found cached: overall and per run."""
    out = {}
    for name in ["all"] + sorted({r.run for r in reqs}):
        sel = [(r, k) for r, k in zip(reqs, hits) if name in ("all", r.run)]
        out[name] = sum(k for _, k in sel) * BLOCK / sum(r.tokens for r, _ in sel)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+", help="job output directories (each with runs.txt and its runs)")
    ap.add_argument("--tok", required=True, help="Qwen2.5 tokenizer directory")
    ap.add_argument("--cap", default="285984,954000", help="KV pool sizes in tokens (default: B20's pool, a full A100)")
    ap.add_argument("--cache", help="directory for the tokenized requests of each job")
    ap.add_argument("--json", help="write every hit rate here")
    a = ap.parse_args()
    caps = [int(c) for c in a.cap.split(",")]
    tok, result = None, {}
    for out in a.outs:
        job = os.path.basename(out.rstrip("/"))
        saved = os.path.join(a.cache, job + ".reqs.pkl") if a.cache else None
        print(f"== {job}", flush=True)
        if saved and os.path.exists(saved):
            with open(saved, "rb") as f:
                reqs = [Req(*x) for x in pickle.load(f)]
        else:
            if tok is None:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(a.tok)
            reqs = load_job(out, tok)
            if saved:
                os.makedirs(a.cache, exist_ok=True)
                with open(saved, "wb") as f:
                    pickle.dump([tuple(r) for r in reqs], f)
        runs = sorted({r.run for r in reqs})
        known = [r for r in reqs if r.measured is not None]
        rows = {"measured": hit_rates(known, [r.measured / BLOCK for r in known])} if known else {}
        rows["inf"] = hit_rates(reqs, simulate(reqs, 0, "inf")[0])
        for cap in caps:
            for policy in POLICIES[:-1]:
                hits, conjured = simulate(reqs, cap // BLOCK, policy)
                rows[f"{policy} @{cap // 1000}k"] = hit_rates(reqs, hits)
                if conjured:
                    print(f"  {policy} @{cap}: pool too small for the running requests ({conjured} blocks short)")
        opening = sum(r.opening for r in reqs) * BLOCK / sum(r.tokens for r in reqs)
        print(f"  {len(reqs)} calls, {sum(r.tokens for r in reqs)} prompt tokens, fixed openings {opening:.1%} of them")
        print(f"  {'share of prompt tokens reused':<30}" + "".join(f"{n[:22]:>24}" for n in ["all"] + runs))
        for label, row in rows.items():
            print(f"  {label:<30}" + "".join(f"{row[n]:>24.1%}" for n in ["all"] + runs))
        result[job] = rows
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
