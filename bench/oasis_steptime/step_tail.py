#!/usr/bin/env python3
"""How busy is each GPU in the tail of a lockstep step? (optimized w250 run, job 64557587)

Per shard and step, from analysis_fullsys/calls.csv (calls that reached the server: memo leader/fallback/none):
  send = m_in + hold_s (when the proxy released the call upstream), done = m_out
  The proxy releases a whole step within ~3 s, so calls wait in the server queue instead. Hence:
  body = [first send of step t, last server sample of the step with num_queue_reqs > 0]   prefills still waiting
  tail = [end of body, first send of step t+1]   queue empty: no new prefill, step t's last decodes, then the gate
  gap  = [last done of step t, first send of step t+1]   (inside the tail) nothing of ours on the GPU
(step 16, the last, ends at its last done.)
In each window: mean num_running_reqs, prompt+generated tokens/s (diff of the server's counters), from
telemetry/<job>/server_metrics.jsonl (~1 s per server); DCGM PROF_SM_ACTIVE (~5 s) from dcgm.jsonl, shard i = GPU i
(w250_full_job.sh gives shard i CUDA_VISIBLE_DEVICES=i; SLURM_JOB_GPUS=0,1,2,3).

    python step_tail.py --calls calls.csv --metrics server_metrics.jsonl --dcgm dcgm.jsonl --out step_tail.json
"""
import argparse, bisect, collections, csv, json, statistics as st

p = argparse.ArgumentParser()
for k in ("calls", "metrics", "dcgm", "out"):
    p.add_argument("--" + k, required=True)
a = p.parse_args()

win = collections.defaultdict(lambda: [1e18, -1e18, -1e18])  # (shard, step) -> first send, last send, last done
for r in csv.DictReader(open(a.calls)):
    if r["memo"] in ("hit", "wait"):
        continue
    send = float(r["m_in"]) + float(r["hold_s"] or 0)
    w = win[(r["shard"], int(r["step"]))]
    w[0] = min(w[0], send); w[1] = max(w[1], send); w[2] = max(w[2], float(r["m_out"]))

met = collections.defaultdict(list)  # shard -> [(m, running, tokens_total)]
for line in open(a.metrics):
    d = json.loads(line)
    v = d.get("v") or {}
    if "num_running_reqs" not in v:
        continue
    met[d["server"].split("/")[0]].append((d["m"], v["num_running_reqs"],
                                         v.get("prompt_tokens_total", 0) + v.get("generation_tokens_total", 0),
                                         v.get("num_queue_reqs", 0)))
for s in met:
    met[s].sort()
sm = collections.defaultdict(list)  # gpu -> [(m, sm_active)]
for line in open(a.dcgm):
    d = json.loads(line)
    for g, v in d["gpus"].items():
        sm[g].append((d["m"], v.get("PROF_SM_ACTIVE", 0.0)))


def window(shard, t0, t1):
    xs = met[shard]; ms = [x[0] for x in xs]
    i, j = bisect.bisect_left(ms, t0), bisect.bisect_right(ms, t1)
    pts = xs[i:j]
    run = st.mean(x[1] for x in pts) if pts else None
    tok = None
    if i > 0 and j < len(xs):  # tokens/s from the samples bracketing the window
        tok = (xs[j][2] - xs[i - 1][2]) / (xs[j][0] - xs[i - 1][0])
    g = sm[shard[1:]]; gm = [x[0] for x in g]
    k, l = bisect.bisect_left(gm, t0), bisect.bisect_right(gm, t1)
    smv = st.mean(x[1] for x in g[k:l]) if l > k else None
    return {"s": t1 - t0, "running": run, "tok_s": tok, "sm_active": smv, "n_metric": len(pts), "n_dcgm": l - k}


rows = []
shards = sorted({s for s, _ in win})
for sh in shards:
    steps = sorted(t for s, t in win if s == sh)
    for n, t in enumerate(steps):
        f, ls, ld = win[(sh, t)]
        nxt = win[(sh, steps[n + 1])][0] if n + 1 < len(steps) else ld
        xs = [x for x in met[sh] if f <= x[0] <= ld]
        q = [x[0] for x in xs if x[3] > 0]
        qe = q[-1] if q else f
        rows.append({"shard": sh, "step": t, "body": window(sh, f, qe), "tail": window(sh, qe, nxt),
                     "gap_s": max(0.0, nxt - ld), "last_done_minus_qe": ld - qe})


def agg(part, key, weight="s"):
    xs = [(r[part][key], r[part][weight]) for r in rows if r[part][key] is not None]
    return sum(x * w for x, w in xs) / sum(w for _, w in xs)


summ = {}
for part in ("body", "tail"):
    summ[part] = {k: agg(part, k) for k in ("running", "tok_s", "sm_active")}
    summ[part]["seconds"] = sum(r[part]["s"] for r in rows)
summ["tail_over_body"] = {k: summ["tail"][k] / summ["body"][k] for k in ("running", "tok_s", "sm_active")}
summ["gap_seconds"] = sum(r["gap_s"] for r in rows)
summ["tail_share_of_time"] = summ["tail"]["seconds"] / (summ["tail"]["seconds"] + summ["body"]["seconds"])
for r in rows:
    print(r["shard"], r["step"], "gap %.0fs" % r["gap_s"], "body %.0fs run %.1f tok/s %.0f sm %s | tail %.0fs run %.1f tok/s %.0f sm %s" % (
        r["body"]["s"], r["body"]["running"] or 0, r["body"]["tok_s"] or 0, r["body"]["sm_active"],
        r["tail"]["s"], r["tail"]["running"] or 0, r["tail"]["tok_s"] or 0, r["tail"]["sm_active"]))
print(json.dumps(summ, indent=1))
json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
