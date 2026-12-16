#!/usr/bin/env python3
"""Extract compact tables from the sequential w250 baseline run (job 63508559) for the systems figures.

Pure standard library. Reads the run directory read-only and writes CSV/JSON to --out (default
<run>/analysis_full/). figures_w250_full.py and waste_classify.py read these tables. Tables:

  calls.csv        one row per server request: shard, branch, step, agent, call, prompt/completion tokens, cached
                   tokens (device/host), queue/prefill/decode timing, and the reuse a prefix cache *could* have had:
                   lcp_prev  = longest common prefix (tokens) with the same agent's previous prompt in the same branch
                   lcp_ctrl  = LCP with the control branch's prompt for the same (step, agent, call)
                   lcp_other = LCP with the most similar prompt of any other branch for the same (step, agent, call)
  branches.csv     one row per branch: shard, start/end wall time, duration, calls, prompt tokens
  steps.csv        one row per (branch, step): wall span, recsys time, LLM calls, LLM phase span
  timeseries_<s>.csv   proxy poll of the server (token usage, running/queued requests), resampled to 2 s
  telemetry_5s.csv     server_metrics + DCGM per GPU, 5 s means (only from the moment telemetry attached)
  window_<s>.csv       full-resolution (1 s) telemetry for one branch per shard, for the anatomy figure
  mig_steps.csv / mig_branches.csv  branch and step tables of optional MIG-slice runs (--mig); not used in the paper
  summary.json     headline numbers

Usage: python3 branchserve/analyze_w250_full.py --run <w250_full_seq> [--out <dir>] [--skip-calls]
"""
import argparse, csv, glob, json, os, re, sys, time
from array import array
from collections import defaultdict

RID = re.compile(r"^(?P<arm>[^.]+)\.r(?P<rep>\d+)\.(?P<branch>[^.]+)\.s(?P<step>\d+)\.a(?P<agent>\d+)\.c(?P<call>\d+)\.")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def lcp_bytes(a, b):
    """Longest common prefix of two bytes objects (binary search on slice equality, all in C)."""
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n  # a[:lo]==b[:lo], a[:hi]!=b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def tok_lcp(a, b):
    return lcp_bytes(a, b) // 4


def read_requests(shard_dir):
    """Yield (record, token bytes) for every server request of one shard."""
    for f in sorted(glob.glob(os.path.join(shard_dir, "lru", "server_requests", "*.log"))):
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                rp = d.get("request_parameters")
                if isinstance(rp, str):
                    try:
                        rp = json.loads(rp)
                    except ValueError:
                        rp = {}
                rp = rp or {}
                ids = rp.get("input_ids") or []
                yield d, rp, array("i", ids).tobytes()


def extract_calls(run, shards, out):
    rows = []
    prompts = {}  # (branch, step, agent, call) -> bytes
    for s in shards:
        n = 0
        for d, rp, ids in read_requests(os.path.join(run, s)):
            rid = d.get("id") or rp.get("rid") or ""
            m = RID.match(rid)
            if not m:
                continue
            cd = d.get("cached_tokens_details") or {}
            key = (m["branch"], int(m["step"]), int(m["agent"]), int(m["call"]))
            prompts[key] = ids
            pf = d.get("prefill_finished_time")
            fe = d.get("forward_entry_time")
            fin = d.get("request_finished_ts")
            rows.append({
                "shard": s, "branch": m["branch"], "step": key[1], "agent": key[2], "call": key[3],
                "prompt_tokens": d.get("prompt_tokens"), "completion_tokens": d.get("completion_tokens"),
                "cached_tokens": d.get("cached_tokens"), "cached_device": cd.get("device"),
                "cached_host": cd.get("host"), "queue_time": d.get("queue_time"),
                "prefill_waiting_latency": d.get("prefill_waiting_latency"),
                "prefill_launch_latency": d.get("prefill_launch_latency"),
                "received_ts": d.get("request_received_ts"), "forward_entry": fe, "prefill_finished": pf,
                "finished_ts": fin, "e2e": d.get("e2e_latency"), "inference_time": d.get("inference_time"),
                "retractions": d.get("total_retractions"),
                "prefill_s": (pf - fe) if (pf and fe) else None,
                "decode_s": (fin - pf) if (fin and pf) else None,
                "finish": (d.get("finish_reason") or {}).get("type") if isinstance(d.get("finish_reason"), dict) else d.get("finish_reason"),
            })
            n += 1
        log(s, "requests", n)

    # LCP with the same agent's previous prompt in the same branch
    by_ba = defaultdict(list)
    for k in prompts:
        by_ba[(k[0], k[2])].append(k)
    lcp_prev = {}
    for ks in by_ba.values():
        ks.sort(key=lambda k: (k[1], k[3]))
        for prev, cur in zip(ks, ks[1:]):
            lcp_prev[cur] = (tok_lcp(prompts[prev], prompts[cur]), cur[1] - prev[1])
    log("lcp_prev done", len(lcp_prev))

    # Cross-branch: same (step, agent, call) across branches. Max LCP with any other = max over sorted neighbours.
    groups = defaultdict(list)
    for k in prompts:
        groups[(k[1], k[2], k[3])].append(k)
    lcp_ctrl, lcp_other, n_other = {}, {}, {}
    for g, ks in groups.items():
        ks.sort(key=lambda k: prompts[k])
        ctrl = next((k for k in ks if k[0] == "ctrl"), None)
        for i, k in enumerate(ks):
            best = 0
            if i > 0:
                best = max(best, tok_lcp(prompts[ks[i - 1]], prompts[k]))
            if i + 1 < len(ks):
                best = max(best, tok_lcp(prompts[ks[i + 1]], prompts[k]))
            lcp_other[k] = best if len(ks) > 1 else None
            n_other[k] = len(ks) - 1
            if ctrl is not None and k != ctrl:
                lcp_ctrl[k] = tok_lcp(prompts[ctrl], prompts[k])
    log("cross-branch lcp done", len(groups), "groups")

    fields = list(rows[0].keys()) + ["lcp_prev", "prev_step_gap", "lcp_ctrl", "lcp_other", "n_other_branches"]
    with open(os.path.join(out, "calls.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            k = (r["branch"], r["step"], r["agent"], r["call"])
            lp = lcp_prev.get(k)
            r["lcp_prev"] = lp[0] if lp else None
            r["prev_step_gap"] = lp[1] if lp else None
            r["lcp_ctrl"] = lcp_ctrl.get(k)
            r["lcp_other"] = lcp_other.get(k)
            r["n_other_branches"] = n_other.get(k)
            w.writerow(r)
    return rows


def extract_branches_steps(run, shards, out, prefix="", block="lru"):
    brows, srows = [], []
    for s in shards:
        ph = os.path.join(run, s, "phases.jsonl") if s else os.path.join(run, "phases.jsonl")
        if not os.path.exists(ph):
            continue
        for line in open(ph):
            d = json.loads(line)
            if d.get("do") != "arm" or d.get("block", block) != block or len(d.get("sims", [])) != 1:
                continue
            if not d.get("name", "").startswith("iso"):
                continue
            sim = d["sims"][0]
            brows.append({"shard": s, "sim": sim, "branch": sim.split(".")[-1], "wall_start": d["wall_start"],
                          "wall_end": d["wall_end"], "dur_s": d["wall_end"] - d["wall_start"], "ok": d.get("ok")})
        sd = os.path.join(run, s, block, "steps") if s else os.path.join(run, block, "steps")
        for f in sorted(glob.glob(os.path.join(sd, "*.jsonl"))):
            for line in open(f):
                d = json.loads(line)
                if not d.get("arm", "").startswith("iso"):
                    continue
                srows.append({"shard": s, "branch": d["branch"], "step": d["step"], "n_llm": d.get("n_llm"),
                              "m_start": d.get("m_start"), "m_end": d.get("m_end"),
                              "dur_s": (d["m_end"] - d["m_start"]) if d.get("m_end") else None,
                              "recsys_s": (d["m_rec_end"] - d["m_rec_start"]) if d.get("m_rec_end") else None,
                              "cpu_user_s": d.get("cpu_user_s")})
    for name, rows in (("branches", brows), ("steps", srows)):
        if rows:
            with open(os.path.join(out, prefix + name + ".csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    return brows, srows


def extract_agent_phase(run, shards, out):
    """Per (branch, step): LLM-phase span (first request sent to last reply) and client time per agent."""
    rows = []
    for s in shards:
        for f in sorted(glob.glob(os.path.join(run, s, "lru", "agent_steps", "*.jsonl"))):
            acc = defaultdict(lambda: {"first_send": None, "last_resp": None, "render": 0.0, "n": 0, "post": 0.0})
            for line in open(f):
                d = json.loads(line)
                k = (d["branch"], d["step"])
                a = acc[k]
                a["n"] += 1
                if d.get("m_render_end") and d.get("m_render_start"):
                    a["render"] += d["m_render_end"] - d["m_render_start"]
                for h in d.get("http") or []:
                    if h.get("m_send"):
                        a["first_send"] = h["m_send"] if a["first_send"] is None else min(a["first_send"], h["m_send"])
                    if h.get("m_resp_headers"):
                        a["last_resp"] = h["m_resp_headers"] if a["last_resp"] is None else max(a["last_resp"], h["m_resp_headers"])
                if d.get("m_end") and d.get("m_astep_return"):
                    a["post"] += d["m_end"] - d["m_astep_return"]
            for (b, st), a in acc.items():
                rows.append({"shard": s, "branch": b, "step": st, "agents": a["n"], "first_send": a["first_send"],
                             "last_resp": a["last_resp"], "render_sum_s": round(a["render"], 4),
                             "post_sum_s": round(a["post"], 4)})
    with open(os.path.join(out, "agent_phase.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def resample_metrics(run, shards, out, dt=2.0):
    for s in shards:
        f = os.path.join(run, s, "lru", "metrics.csv")
        buckets = {}
        with open(f) as fh:
            for r in csv.DictReader(fh):
                try:
                    t = float(r["wall"])
                except (TypeError, ValueError):
                    continue
                b = int(t // dt)
                x = buckets.setdefault(b, [0, 0.0, 0.0, 0.0, 0.0])
                x[0] += 1
                for i, c in enumerate(("sglang:token_usage", "sglang:num_running_reqs", "sglang:num_queue_reqs",
                                       "sglang:num_used_tokens"), 1):
                    try:
                        x[i] += float(r[c] or 0)
                    except ValueError:
                        pass
        with open(os.path.join(out, f"timeseries_{s}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["wall", "token_usage", "running", "queued", "used_tokens"])
            for b in sorted(buckets):
                x = buckets[b]
                w.writerow([b * dt] + [round(v / x[0], 4) for v in x[1:]])
    log("timeseries done")


def telemetry(run, out, job, shard_gpu, windows, dt=5.0):
    """server_metrics (per server) and DCGM (per GPU) averaged into dt bins; full-resolution rows inside windows."""
    tdir = os.path.join(run, "telemetry", job)
    sm_keys = ["token_usage", "hicache_host_used_tokens", "hicache_host_total_tokens", "num_running_reqs",
               "num_queue_reqs", "cached_tokens_total{cache_source=\"device\"}",
               "cached_tokens_total{cache_source=\"host\"}", "prompt_tokens_total",
               "evicted_tokens_total{cache_type=\"HiRadixCache\"}", "load_back_tokens_total{cache_type=\"HiRadixCache\"}"]
    dc_keys = ["PROF_SM_ACTIVE", "PROF_SM_OCCUPANCY", "PROF_PIPE_TENSOR_ACTIVE", "PROF_DRAM_ACTIVE",
               "PROF_PCIE_TX_BYTES", "PROF_PCIE_RX_BYTES", "DEV_POWER_USAGE", "DEV_SM_CLOCK", "DEV_GPU_TEMP"]
    bins = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))  # (shard, bin) -> key -> [n, sum]
    win = defaultdict(list)
    port_shard = {}
    for s in shard_gpu:
        try:
            port_shard[str(json.load(open(os.path.join(run, s, "lru", "server_config.json")))["cmd"][
                json.load(open(os.path.join(run, s, "lru", "server_config.json")))["cmd"].index("--port") + 1])] = s
        except Exception:
            pass
    smf = os.path.join(tdir, "server_metrics.jsonl")
    if os.path.exists(smf):
        for line in open(smf):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            s = (d.get("server") or "").split("/")[0] or port_shard.get(str(d.get("port")))
            if not s:
                continue
            t = d["wall"]
            v = d.get("v") or {}
            b = bins[(s, int(t // dt))]
            for k in sm_keys:
                if k in v:
                    b[k][0] += 1
                    b[k][1] += v[k]
            w = windows.get(s)
            if w and w[0] <= t <= w[1]:
                win[s].append(dict(wall=t, src="server", **{k: v.get(k) for k in sm_keys}))
    gpu_shard = {str(g): s for s, g in shard_gpu.items()}
    for f in [os.path.join(tdir, "dcgm.jsonl")]:
        if not os.path.exists(f):
            continue
        for line in open(f):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            t = d["wall"]
            for g, v in (d.get("gpus") or {}).items():
                s = gpu_shard.get(g)
                if not s:
                    continue
                b = bins[(s, int(t // dt))]
                for k in dc_keys:
                    if v.get(k) is not None:
                        b[k][0] += 1
                        b[k][1] += v[k]
                w = windows.get(s)
                if w and w[0] <= t <= w[1]:
                    win[s].append(dict(wall=t, src="dcgm", **{k: v.get(k) for k in dc_keys}))
    keys = sm_keys + dc_keys
    with open(os.path.join(out, "telemetry_5s.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shard", "wall"] + keys)
        for (s, b) in sorted(bins):
            x = bins[(s, b)]
            w.writerow([s, b * dt] + [(round(x[k][1] / x[k][0], 6) if x[k][0] else "") for k in keys])
    for s, rows in win.items():
        with open(os.path.join(out, f"window_{s}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["wall", "src"] + keys)
            w.writeheader()
            for r in sorted(rows, key=lambda r: r["wall"]):
                w.writerow(r)
    # node: busy fraction of the telemetry core and other users' processes
    nf = os.path.join(tdir, "node.jsonl")
    other, n, core_busy = defaultdict(float), 0, defaultdict(float)
    if os.path.exists(nf):
        for line in open(nf):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "busy" not in d:
                continue
            n += 1
            for i, x in enumerate(d["busy"]):
                core_busy[i] += x
            for p in d.get("other_procs") or []:
                other[(p.get("comm"), p.get("uid"))] += p.get("cpu_frac", 0)
    node = {"samples": n, "mean_core_busy": {i: round(v / n, 4) for i, v in core_busy.items()} if n else {},
            "other_procs_mean_cpu": {f"{c} uid={u}": round(v / n, 5) for (c, u), v in sorted(other.items(), key=lambda x: -x[1])} if n else {}}
    json.dump(node, open(os.path.join(out, "node_summary.json"), "w"), indent=1)
    log("telemetry done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_full_seq")
    ap.add_argument("--job", default="63508559")
    ap.add_argument("--out")
    ap.add_argument("--mig", nargs="*", default=["/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_sys_a",
                                                 "/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_sys_b"])
    ap.add_argument("--skip-calls", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "analysis_full")
    os.makedirs(out, exist_ok=True)
    shards = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.run, "s[0-9]")) if os.path.isdir(p))
    shard_gpu = {s: int(s[1:]) for s in shards}  # shard s<i> runs on GPU i
    log("shards", shards)

    brows, srows = extract_branches_steps(a.run, shards, out)
    log("branches", len(brows), "steps", len(srows))
    extract_agent_phase(a.run, shards, out)
    log("agent phase done")
    resample_metrics(a.run, shards, out)

    # anatomy windows: the first branch on each shard that starts after telemetry attached (+60 s)
    tm = os.path.join(a.run, "telemetry", a.job, "telemetry_meta.json")
    t0 = json.load(open(tm))["started"]["wall"] + 60 if os.path.exists(tm) else None
    windows = {}
    if t0:
        for s in shards:
            cand = sorted((b for b in brows if b["shard"] == s and b["wall_start"] >= t0 and b["branch"] != "ctrl"),
                          key=lambda b: b["wall_start"])
            if cand:
                windows[s] = (cand[0]["wall_start"] - 10, cand[0]["wall_end"] + 10)
    json.dump({s: {"start": w[0], "end": w[1]} for s, w in windows.items()}, open(os.path.join(out, "windows.json"), "w"))
    telemetry(a.run, out, a.job, shard_gpu, windows)

    mig = []
    for m in a.mig:
        if os.path.isdir(m):
            b, st = extract_branches_steps(m, [""], out, prefix=f"mig_{os.path.basename(m)}_")
            mig.append({"run": m, "branches": len(b), "steps": len(st)})
    log("mig", mig)

    summary = {"run": a.run, "job": a.job, "shards": shards, "branches": len(brows), "mig": mig,
               "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not a.skip_calls:
        rows = extract_calls(a.run, shards, out)
        pt = sum(r["prompt_tokens"] or 0 for r in rows)
        ct = sum(r["cached_tokens"] or 0 for r in rows)
        summary.update(requests=len(rows), prompt_tokens=pt, cached_tokens=ct,
                       hit_rate=ct / pt if pt else None,
                       cached_host=sum(r["cached_host"] or 0 for r in rows))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    log("done", out)


if __name__ == "__main__":
    main()
