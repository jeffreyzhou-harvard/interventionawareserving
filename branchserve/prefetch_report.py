"""Summary of the schedule-aware KV prefetcher's telemetry (sglang_hooks/mw_prefetch.py), per block.

Reads <pilot>/<block>/policy_hook/prefetch_*.jsonl and prints, and writes to
<pilot>/prefetch_summary.json, for each block:
  enabled / mode        the "config" line (or why the prefetcher disabled itself)
  ops                   copies started, by source (queue lookahead, next-step hints), tokens and GB
                        moved, copy time (CUDA events) p50 / p90 and the implied GB/s
  admissions            requests admitted; how many had a pin, how many of those pins had
                        finished copying by admission (hidden), and the host tokens the stock
                        path still loaded at admission ("sync_load_tokens", the exposed copies),
                        for pinned and unpinned requests separately
  waits / valve / errors  extend batches that waited on a copy in flight; pressure releases;
                        hook errors (any error means the patch misbehaved: check sglang.log)
The number to compare across blocks is the exposed-copy share: sync_load_tokens over all host
tokens brought back (sync + prefetched). Stock HiCache is 1.0 by construction.

--same-work A B: the accuracy check. Prefetching only moves bytes, so every call of block B must
match block A's call with the same (sim, agent, step, call index): identical prompt and identical
reply. Prints the fraction identical and the first differing calls.

Usage: python prefetch_report.py <pilot dir> [--kv-bytes-per-token N] [--same-work hic hicpf]
"""
import argparse
import glob
import gzip
import json
import os


def jl(path):
    out = []
    for line in open(path, errors="replace"):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def block_summary(recs, kv_bytes):
    cfg = next((r for r in recs if r.get("kind") == "config"), None)
    ops = [r for r in recs if r.get("kind") == "op"]
    done = {r["op"]: r for r in recs if r.get("kind") == "done"}
    adm = [r for r in recs if r.get("kind") == "admit"]
    by_src = {}
    for o in ops:
        s = by_src.setdefault(o["src"], {"ops": 0, "tokens": 0})
        s["ops"] += 1
        s["tokens"] += o["host_tokens"]
    ms = [done[o["op"]]["ms"] for o in ops if o["op"] in done and done[o["op"]].get("ms")]
    toks = [o["host_tokens"] for o in ops if o["op"] in done and done[o["op"]].get("ms")]
    gbps = [t * kv_bytes / (m / 1e3) / 1e9 for t, m in zip(toks, ms) if m > 0] if kv_bytes else []
    pinned = [a for a in adm if a.get("pinned")]
    sync_pinned = sum(a.get("sync_load_tokens", 0) for a in pinned)
    sync_unpinned = sum(a.get("sync_load_tokens", 0) for a in adm if not a.get("pinned"))
    prefetched = sum(o["host_tokens"] for o in ops)
    host_total = prefetched + sync_pinned + sync_unpinned
    out = {
        "enabled": bool(cfg and cfg.get("enabled")),
        "why_disabled": cfg.get("why") if cfg and not cfg.get("enabled") else None,
        "mode": cfg.get("mode") if cfg else None,
        "config": cfg,
        "ops": len(ops), "ops_by_src": by_src, "prefetched_tokens": prefetched,
        "prefetched_gb": round(prefetched * kv_bytes / 1e9, 2) if kv_bytes else None,
        "copy_ms_p50": pct(ms, 0.5), "copy_ms_p90": pct(ms, 0.9),
        "copy_gbps_p50": round(pct(gbps, 0.5), 1) if gbps else None,
        "admissions": len(adm), "admitted_with_pin": len(pinned),
        "pin_done_at_admission": sum(1 for a in pinned if a.get("pin_done")),
        "sync_load_tokens_pinned": sync_pinned, "sync_load_tokens_unpinned": sync_unpinned,
        "exposed_copy_share": round((sync_pinned + sync_unpinned) / host_total, 3) if host_total else None,
        "extend_waits": sum(1 for r in recs if r.get("kind") == "wait"),
        "valve": sum(1 for r in recs if r.get("kind") == "valve"),
        "hints": sum(1 for r in recs if r.get("kind") == "hint"),
        "hints_rejected": sum(1 for r in recs if r.get("kind") == "hint" and not r.get("accepted")),
        "errors": [r for r in recs if r.get("kind") == "error"][:20],
        "n_errors": sum(1 for r in recs if r.get("kind") == "error"),
    }
    states = [r for r in recs if r.get("kind") == "state"]
    if states:
        out["pinned_tokens_max"] = max(s.get("pinned", 0) for s in states)
        out["pool_size"] = states[-1].get("size")
    return out


def calls(block_dir):
    """(sim, agent, step, call) -> (prompt messages, reply message) of every model call."""
    out = {}
    for p in glob.glob(os.path.join(block_dir, "calls", "*.jsonl*")):
        op = gzip.open if p.endswith(".gz") else open
        with op(p, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("kind") != "call" or r.get("status") != 200:
                    continue
                msg = ((r.get("response") or {}).get("choices") or [{}])[0].get("message") or {}
                out[(r.get("sim"), r.get("agent"), r.get("step"), r.get("call"))] = (
                    json.dumps((r.get("request") or {}).get("messages"), sort_keys=True),
                    json.dumps({"content": msg.get("content"), "tool_calls": msg.get("tool_calls")},
                               sort_keys=True))
    return out


def same_work(pilot, a, b):
    ca, cb = calls(os.path.join(pilot, a)), calls(os.path.join(pilot, b))
    keys = sorted(set(ca) & set(cb), key=str)
    diff = [k for k in keys if ca[k] != cb[k]]
    return {"blocks": [a, b], "calls_a": len(ca), "calls_b": len(cb), "common": len(keys),
            "identical": len(keys) - len(diff),
            "same_work": round((len(keys) - len(diff)) / len(keys), 4) if keys else None,
            "first_diffs": [list(k) + ["prompt" if ca[k][0] != cb[k][0] else "reply"] for k in diff[:10]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot")
    ap.add_argument("--kv-bytes-per-token", type=int, default=147456,
                    help="KV bytes per token (default: Qwen3-4B, 36 layers x 8 KV heads x 128 x 2 x bf16)")
    ap.add_argument("--same-work", nargs=2, metavar=("BASE_BLOCK", "BLOCK"))
    a = ap.parse_args()
    res = {}
    for d in sorted(glob.glob(os.path.join(a.pilot, "*", "policy_hook"))):
        files = glob.glob(os.path.join(d, "prefetch_*.jsonl"))
        if not files:
            continue
        recs = []
        for f in files:
            recs += jl(f)
        recs.sort(key=lambda r: r.get("m", 0))
        res[os.path.basename(os.path.dirname(d))] = block_summary(recs, a.kv_bytes_per_token)
    if a.same_work:
        res["same_work"] = same_work(a.pilot, *a.same_work)
        sw = res["same_work"]
        print(f"== same work {sw['blocks'][1]} vs {sw['blocks'][0]}: {sw['identical']}/{sw['common']}"
              f" calls identical ({sw['same_work']}); first diffs {sw['first_diffs'][:3]}")
    with open(os.path.join(a.pilot, "prefetch_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    for b, s in res.items():
        if b == "same_work":
            continue
        print(f"== {b}: enabled={s['enabled']} mode={s['mode']} {s['why_disabled'] or ''}")
        print(f"   ops {s['ops']} {s['ops_by_src']}  prefetched {s['prefetched_tokens']} tok"
              f" ({s['prefetched_gb']} GB), copy ms p50/p90 {s['copy_ms_p50']}/{s['copy_ms_p90']},"
              f" ~{s['copy_gbps_p50']} GB/s")
        print(f"   admissions {s['admissions']}, with pin {s['admitted_with_pin']} (done in time"
              f" {s['pin_done_at_admission']}); sync loads at admission: pinned {s['sync_load_tokens_pinned']},"
              f" unpinned {s['sync_load_tokens_unpinned']} tok; exposed-copy share {s['exposed_copy_share']}")
        print(f"   extend waits {s['extend_waits']}, valve {s['valve']}, hints {s['hints']}"
              f" (rejected {s['hints_rejected']}), errors {s['n_errors']}")
    if not res:
        print("no prefetch_*.jsonl under", a.pilot)


if __name__ == "__main__":
    main()
