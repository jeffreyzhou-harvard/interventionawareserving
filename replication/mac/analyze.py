"""Summarise a MAC replication job's telemetry and project the full run.

Reads a job output directory (job.sh's OUT): per-run calls.jsonl.gz, channel.jsonl.gz,
steps.jsonl, done.json, results/*.npy, and the job's telemetry/ (vLLM metrics, GPU, host).
Prints a text summary and writes summary.json beside it. Missing files are reported, not fatal.

Usage: python analyze.py OUT [--full-steps 100 --full-repeats 10 --full-conc 16]
"""
import argparse
import glob
import gzip
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np


def jsonl(path):
    if not os.path.exists(path):
        return []
    op = gzip.open if path.endswith(".gz") else open
    out = []
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a run cut mid-write leaves a partial last line
    return out


def pct(xs, ps=(50, 90, 99)):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    return {"n": len(xs), "mean": round(float(a.mean()), 3),
            **{f"p{p}": round(float(np.percentile(a, p)), 3) for p in ps},
            "max": round(float(a.max()), 3)}


def server_requests(out):
    """Per-request server records from vllm_hooks: {request_id: {...}} merged across processes.
    Front records give engine timings; core records give prefix-cache hits per scheduling."""
    R = defaultdict(dict)
    for f in glob.glob(os.path.join(out, "telemetry", "vllm_req", "vllm_req_front_*.jsonl")):
        for r in jsonl(f):
            R[r["request_id"]].update(r)
    for f in glob.glob(os.path.join(out, "telemetry", "vllm_req", "vllm_req_core_*.jsonl")):
        for r in jsonl(f):
            x = R[r["request_id"]]
            x["n_sched"] = x.get("n_sched", 0) + 1
            x.setdefault("cached_tokens", r["cached_tokens"])  # first scheduling = the prefix hit
    return R


def run_summary(d, SR=None):
    name = os.path.basename(d.rstrip("/"))
    s = {"run": name}
    done = os.path.join(d, "done.json")
    s["done"] = json.load(open(done)) if os.path.exists(done) else None

    # Steps: phase durations from the marks.
    steps = jsonl(os.path.join(d, "steps.jsonl"))
    phases = [("rec", "t_start", "t_rec"), ("rec_dump", "t_rec", "t_rec_dump"),
              ("pre", "t_rec_dump", "t_pre"), ("act", "t_pre", "t_act"),
              ("ref", "t_act", "t_ref"), ("shared", "t_ref", "t_shared"), ("post", "t_shared", "t_end")]
    per_step = []
    for st in steps:
        row = {"step": st["step"], "wall": st["t_end"] - st["t_start"],
               "n_act": st.get("n_act"), "n_ref": st.get("n_ref")}
        for ph, a, b in phases:
            if ph == "pre" and a not in st:
                a = "t_rec"  # records from before the rec dump existed
            row[ph] = (st[b] - st[a]) if a in st and b in st else None
        row["db_bytes"] = st.get("db_bytes")
        row["db_rows"] = st.get("db_rows")
        per_step.append(row)
    s["steps"] = len(per_step)
    if per_step:
        s["step_wall_s"] = pct([r["wall"] for r in per_step])
        tot = sum(r["wall"] for r in per_step)
        s["phase_share"] = {ph: round(sum(r[ph] or 0 for r in per_step) / tot, 3) for ph, _, _ in phases}
        s["n_act_per_step"] = pct([r["n_act"] for r in per_step])
        s["per_step"] = per_step
        last = per_step[-1]
        s["db_last"] = {"bytes": last.get("db_bytes"), "rows": last.get("db_rows")}
        errs = [e for st in steps for e in st.get("state_errors", [])]
        if errs:
            s["state_errors"] = errs[:5]

    # Calls.
    calls = jsonl(os.path.join(d, "calls.jsonl.gz")) or jsonl(os.path.join(d, "calls.jsonl"))
    s["calls"] = len(calls)
    SR = SR or {}
    for c in calls:  # join server records by X-Request-Id (vLLM prefixes "chatcmpl-")
        r = SR.get(f"chatcmpl-{c.get('request_id')}") if c.get("request_id") else None
        if r:
            c["_srv"] = r
    if calls:
        by = defaultdict(list)
        for c in calls:
            by[c.get("caller") or "unknown"].append(c)
        s["calls_by_caller"] = {}
        for k, cs in sorted(by.items()):
            u = [c.get("usage") or {} for c in cs]
            cached = [c["_srv"].get("cached_tokens") for c in cs if "_srv" in c]
            srv = [c["_srv"] for c in cs if "_srv" in c and c["_srv"].get("scheduled_ts")]
            s["calls_by_caller"][k] = {
                "n": len(cs),
                "prompt_tokens": pct([x.get("prompt_tokens") for x in u]),
                "completion_tokens": pct([x.get("completion_tokens") for x in u]),
                "cached_tokens": pct(cached),
                "latency_s": pct([c["t_end"] - c["t_start"] for c in cs]),
                "client_wait_s": pct([c["t_start"] - c["t_put"] for c in cs if c.get("t_put")]),
                "server_queue_s": pct([r["scheduled_ts"] - r["queued_ts"] for r in srv]),
                "server_prefill_s": pct([r["first_token_ts"] - r["scheduled_ts"] for r in srv]),
                "server_decode_s": pct([r["last_token_ts"] - r["first_token_ts"] for r in srv]),
            }
        u = [c.get("usage") or {} for c in calls]
        ptok = sum(x.get("prompt_tokens") or 0 for x in u)
        joined = [c for c in calls if "_srv" in c]
        ctok = sum(c["_srv"].get("cached_tokens") or 0 for c in joined)
        jtok = sum((c.get("usage") or {}).get("prompt_tokens") or 0 for c in joined)
        s["tokens"] = {"prompt": ptok, "completion": sum(x.get("completion_tokens") or 0 for x in u),
                       "cached": ctok, "cached_frac": round(ctok / jtok, 3) if jtok else None,
                       "calls_joined_to_server": len(joined)}
        s["preempted_calls"] = sum(1 for c in joined if (c["_srv"].get("n_sched") or 0) > 1)
        att = [len(c.get("attempts") or []) for c in calls if c.get("attempts") is not None]
        s["http_attempts"] = dict(Counter(att)) if att else None  # >1 = OpenAI client retries
        # Inference-thread utilisation: share of the run's wall time with a call in flight
        # (MAC sends one call at a time per run).
        if s["done"] and s["done"].get("wall_s"):
            busy = sum(c["t_end"] - c["t_start"] for c in calls)
            s["thread_busy_frac"] = round(busy / s["done"]["wall_s"], 3)
        s["errors"] = sum(1 for c in calls if c.get("error"))
        s["finish_reasons"] = dict(Counter(c.get("finish_reason") for c in calls))
        s["logprobs_present"] = sum(1 for c in calls if c.get("logprobs"))
        # Prompt growth: mean prompt tokens of action calls per step.
        g = defaultdict(list)
        for c in calls:
            if c.get("caller") == "perform_action_by_llm" and c.get("step") is not None:
                g[c["step"]].append((c.get("usage") or {}).get("prompt_tokens") or 0)
        s["action_prompt_tokens_by_step"] = {k: round(float(np.mean(v)), 1) for k, v in sorted(g.items())}

    # Channel: platform action latency by kind; LLM delivery lag (reply ready -> picked up).
    ch = jsonl(os.path.join(d, "channel.jsonl.gz")) or jsonl(os.path.join(d, "channel.jsonl"))
    if ch:
        put = {r["id"]: r for r in ch if r.get("ev") == "put"}
        lat = defaultdict(list)
        for r in ch:
            if r.get("ev") == "get" and r["id"] in put:
                p = put[r["id"]]
                lat[p["kind"]].append(r["t"] - p["t"])
        s["channel_latency_s"] = {k: pct(v) for k, v in sorted(lat.items())}
        ends = {c["message_id"]: c["t_end"] for c in calls if c.get("message_id")}
        lag = [r["t"] - ends[r["id"]] for r in ch if r.get("ev") == "get" and r["id"] in ends]
        s["llm_delivery_lag_s"] = pct(lag)

    # MAC's own result: cumulative stats at the last step (likes, reposts, good, bad comments).
    npy = sorted(glob.glob(os.path.join(d, "results", "post_stats_data_*.npy")))
    if npy:
        a = np.load(npy[-1])
        s["mac_stats_last"] = dict(zip(["likes", "reposts", "good_comments", "bad_comments"],
                                       [float(x) for x in a[-1]]))
    pidf = os.path.join(d, "pid")
    s["pid"] = int(open(pidf).read().strip()) if os.path.exists(pidf) else (s["done"] or {}).get("pid")
    return s


def parse_prom(path):
    """{metric name (with labels stripped): [(t, value summed over label sets)]}."""
    series = defaultdict(list)
    if not os.path.exists(path):
        return series
    op = gzip.open if path.endswith(".gz") else open
    t, cur = None, defaultdict(float)
    with op(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("## "):
                if t is not None:
                    for k, v in cur.items():
                        series[k].append((t, v))
                t, cur = float(line.split()[1]), defaultdict(float)
            elif line and not line.startswith("#"):
                m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)", line)
                if m:
                    name = m.group(1)
                    if name.endswith("_bucket"):  # keep the bucket bound, sum the other labels
                        le = re.search(r'le="([^"]+)"', m.group(2) or "")
                        name = f"{name}|{le.group(1) if le else ''}"
                    try:
                        cur[name] += float(m.group(3))
                    except ValueError:
                        pass
    if t is not None:
        for k, v in cur.items():
            series[k].append((t, v))
    return series


def server_summary(out):
    T = os.path.join(out, "telemetry")
    p = next((x for x in [os.path.join(T, "vllm_metrics.prom.gz"), os.path.join(T, "vllm_metrics.prom")]
              if os.path.exists(x)), None)
    s = {}
    if not p:
        return {"missing": "vllm_metrics.prom"}
    ser = parse_prom(p)

    def gauge(name):
        v = [x for _, x in ser.get(name, [])]
        return pct(v) if v else None

    def counter_delta(name):
        """Increase and the active window (first to last scrape where it changed)."""
        v = ser.get(name, [])
        if len(v) < 2:
            return None, None
        ch = [i for i in range(1, len(v)) if v[i][1] != v[i - 1][1]]
        if not ch:
            return 0.0, None
        return v[-1][1] - v[0][1], v[ch[-1]][0] - v[ch[0] - 1][0]

    def hist_quantiles(hname, qs=(0.5, 0.9, 0.99)):
        bk = {}
        for k in ser:
            if k.startswith(hname + "_bucket|"):
                le = k.split("|", 1)[1]
                d, _ = counter_delta(k)
                bk[float("inf") if le in ("+Inf", "inf") else float(le)] = d or 0.0
        if not bk or not max(bk.values()):
            return None
        les = sorted(bk); tot = bk[les[-1]]
        return {f"p{int(q*100)}": next(le for le in les if bk[le] >= q * tot) for q in qs}

    s["running"] = gauge("vllm:num_requests_running")
    s["waiting"] = gauge("vllm:num_requests_waiting")
    s["kv_usage"] = gauge("vllm:gpu_cache_usage_perc")
    q, _ = counter_delta("vllm:gpu_prefix_cache_queries_total")
    h, _ = counter_delta("vllm:gpu_prefix_cache_hits_total")
    s["prefix_cache_hit_rate"] = round(h / q, 3) if q else None
    pt, dt = counter_delta("vllm:prompt_tokens_total")
    gt, _ = counter_delta("vllm:generation_tokens_total")
    # Rates over the window in which tokens were produced (not the whole job, which includes start-up).
    s["prompt_tok_per_s"] = round(pt / dt, 1) if pt and dt else None
    s["gen_tok_per_s"] = round(gt / dt, 1) if gt and dt else None
    s["prefix_cache_note"] = "vLLM V1 counts prefix-cache queries and hits in tokens of full blocks"
    s["preemptions"] = counter_delta("vllm:num_preemptions_total")[0]
    for hname in ["vllm:time_to_first_token_seconds", "vllm:request_queue_time_seconds",
                  "vllm:request_prefill_time_seconds", "vllm:request_decode_time_seconds",
                  "vllm:e2e_request_latency_seconds"]:
        sm, _ = counter_delta(hname + "_sum")
        n, _ = counter_delta(hname + "_count")
        if n:
            s[hname.split(":")[1] + "_mean"] = round(sm / n, 3)
            s[hname.split(":")[1] + "_quantile_bucket_s"] = hist_quantiles(hname)
    s["scrapes"] = len(ser.get("vllm:num_requests_running", []))
    return s


def gpu_summary(out):
    T = os.path.join(out, "telemetry")
    s = {}
    p = os.path.join(T, "gpu.csv")
    if os.path.exists(p):
        util, mem, power = defaultdict(list), defaultdict(list), defaultdict(list)
        for line in open(p).read().splitlines()[1:]:
            f = [x.strip() for x in line.split(",")]
            g = f[8] if len(f) > 8 else "gpu"          # uuid column (2-GPU layout); one GPU before
            try:
                util[g].append(float(f[1].split()[0])); mem[g].append(float(f[3].split()[0]))
                power[g].append(float(f[5].split()[0]))
            except (IndexError, ValueError):
                pass
        if list(util) == ["gpu"]:
            s["util_pct"], s["mem_used_mib"], s["power_w"] = pct(util["gpu"]), pct(mem["gpu"]), pct(power["gpu"])
        else:
            s["by_gpu"] = {g: {"util_pct": pct(util[g]), "mem_used_mib": pct(mem[g]), "power_w": pct(power[g])}
                           for g in util}
    p = os.path.join(T, "gpu_procs.csv")
    if os.path.exists(p):
        per = defaultdict(float)
        for line in open(p).read().splitlines():
            f = [x.strip() for x in line.split(",")]
            try:
                key = (f[1], os.path.basename(f[2]) + (f" {f[4][-8:]}" if len(f) > 4 else ""))
                per[key] = max(per[key],
                                                         float(f[3].split()[0]))
            except (IndexError, ValueError):
                pass
        s["gpu_mem_by_pid_mib"] = {f"{k[0]} {k[1]}": v for k, v in sorted(per.items(), key=lambda x: -x[1])}
    return s


def host_summary(out, pids):
    T = os.path.join(out, "telemetry")
    p = next((x for x in [os.path.join(T, "host.txt.gz"), os.path.join(T, "host.txt")] if os.path.exists(x)), None)
    if not p:
        return {}
    op = gzip.open if p.endswith(".gz") else open
    rss, cpu, load, avail = defaultdict(float), defaultdict(list), [], []
    with op(p, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("## "):
                m = re.search(r"load (\S+) .* memavail_kb (\d+)", line)
                if m:
                    load.append(float(m.group(1))); avail.append(int(m.group(2)) / 1024 / 1024)
                continue
            f2 = line.split(None, 5)
            if len(f2) >= 5:
                try:
                    pid, pc, r = int(f2[0]), float(f2[2]), int(f2[3])
                except ValueError:
                    continue
                rss[pid] = max(rss[pid], r / 1024 / 1024)
                cpu[pid].append(pc)
    by_run = {name: {"max_rss_gb": round(rss.get(pid, 0), 2),
                     "mean_cpu_pct": round(float(np.mean(cpu[pid])), 1) if cpu.get(pid) else None}
              for name, pid in pids.items() if pid}
    return {"load1": pct(load), "mem_avail_gb": pct(avail), "by_run": by_run}


def project(runs, full_steps, full_repeats, full_conc, pilot_conc, pilot_steps):
    """Full-run time per condition: a linear fit of step wall vs step on non-reflection steps,
    plus the measured extra time of reflection steps (every 5); shared-reflection steps (every 20)
    and de-bunking (step 50) are only measured if the pilot reached them. Activation differs by
    condition (centralized ~120 agents/step vs ~200), so conditions are fitted separately."""
    by = defaultdict(list)
    for r in runs:
        by[r["run"].rsplit("_r", 1)[0]].append(r)
    out, total_s = {}, 0.0
    for cond, rs in sorted(by.items()):
        rows = [row for r in rs for row in r.get("per_step", [])]
        plain = [(x["step"], x["wall"]) for x in rows if x["step"] % 5]
        if len({k for k, _ in plain}) < 2:
            continue
        b, a = np.polyfit(*zip(*plain), 1)
        if b < 0:
            # A falling step time is contention easing as other runs end (pilot 58000400), not the
            # workload: prompts only grow. Use the median plain step, flat, instead of extrapolating.
            b, a = 0.0, float(np.median([w for _, w in plain]))
        refl_extra = [x["wall"] - (a + b * x["step"]) for x in rows if x["step"] % 5 == 0]
        extra = float(np.mean(refl_extra)) if refl_extra else 0.0
        per_run = sum(max(a + b * k, 0) + (extra if k % 5 == 0 else 0) for k in range(1, full_steps + 1))
        out[cond] = {"fit_s": f"{a:.1f} + {b:.2f}*step", "reflection_step_extra_s": round(extra, 1),
                     "per_run_h": round(per_run / 3600, 2)}
        total_s += per_run * full_repeats
    if not out:
        return None
    return {"by_condition": out, "conc": full_conc,
            "total_h_if_perfectly_packed": round(total_s / full_conc / 3600, 2),
            "assumes": (f"per-call latency at CONC={full_conc} equals the pilot's at CONC={pilot_conc}; "
                        f"step time keeps the pilot's linear trend past step {pilot_steps} (flat median if the trend falls); shared "
                        "reflection (every 20 steps) and de-bunking are not in the fit unless the pilot "
                        "reached them")}


def by_condition(runs):
    """MAC's result per condition: mean and 90% t-interval (as in their figure script) of the
    cumulative stats at the last step."""
    from scipy import stats as st
    by = defaultdict(list)
    for r in runs:
        if r.get("mac_stats_last"):
            by[r["run"].rsplit("_r", 1)[0]].append(r["mac_stats_last"])
    out = {}
    for cond, xs in sorted(by.items()):
        out[cond] = {}
        for k in xs[0]:
            v = np.array([x[k] for x in xs])
            m = float(v.mean())
            if len(v) > 1:
                lo, hi = st.t.interval(0.90, len(v) - 1, loc=m, scale=v.std() / np.sqrt(len(v)))
                out[cond][k] = f"{m:.1f} [{lo:.1f}, {hi:.1f}] n={len(v)}"
            else:
                out[cond][k] = f"{m:.1f} n=1"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--full-steps", type=int, default=100)
    ap.add_argument("--full-repeats", type=int, default=10)
    ap.add_argument("--full-conc", type=int, default=None, help="default: the pilot's CONC")
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.out, "meta.json"))) if os.path.exists(os.path.join(a.out, "meta.json")) else {}
    run_dirs = sorted(d for d in glob.glob(os.path.join(a.out, "*/")) if os.path.exists(os.path.join(d, "config.yaml")))
    SR = server_requests(a.out)
    runs = [run_summary(d, SR) for d in run_dirs]
    pids = {r["run"]: r.get("pid") for r in runs}
    conc = meta.get("conc", 1)
    res = {"meta": meta, "runs": runs, "server": server_summary(a.out), "gpu": gpu_summary(a.out),
           "host": host_summary(a.out, pids),
           "server_requests_recorded": len(SR),
           "by_condition": by_condition(runs),
           "projection": project(runs, a.full_steps, a.full_repeats, a.full_conc or conc, conc,
                                 meta.get("steps"))}
    for r in runs:  # drop the joined server records before writing
        r.pop("_srv", None)
    json.dump(res, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)

    print(f"job {meta.get('slurm_job')} steps={meta.get('steps')} repeats={meta.get('repeats')} conc={conc} runs={len(runs)}")
    for r in runs:
        d = r.get("done") or {}
        print(f"\n== {r['run']}: rc={d.get('rc')} wall={d.get('wall_s')}s steps={r['steps']} calls={r['calls']} "
              f"errors={r.get('errors')} logprobs={r.get('logprobs_present')}")
        if r.get("step_wall_s"):
            print(f"  step wall s {r['step_wall_s']}")
            print(f"  phase share {r['phase_share']}  agents acting/step {r['n_act_per_step']}")
        for k, v in (r.get("calls_by_caller") or {}).items():
            print(f"  {k}: n={v['n']} prompt={v['prompt_tokens']} out={v['completion_tokens']}")
            print(f"     cached={v['cached_tokens']} latency={v['latency_s']} client_wait={v['client_wait_s']}")
            print(f"     server queue={v['server_queue_s']} prefill={v['server_prefill_s']} decode={v['server_decode_s']}")
        if r.get("tokens"):
            print(f"  tokens {r['tokens']}  finish {r.get('finish_reasons')}")
            print(f"  http attempts {r.get('http_attempts')}  preempted {r.get('preempted_calls')}  "
                  f"thread busy {r.get('thread_busy_frac')}  db at end {r.get('db_last')}")
        if r.get("state_errors"):
            print(f"  STATE ERRORS {r['state_errors']}")
        if r.get("action_prompt_tokens_by_step"):
            print(f"  action prompt tokens by step {r['action_prompt_tokens_by_step']}")
        if r.get("channel_latency_s"):
            print(f"  channel latency by kind {r['channel_latency_s']}")
            print(f"  LLM delivery lag {r.get('llm_delivery_lag_s')}")
        if r.get("mac_stats_last"):
            print(f"  MAC stats at last step {r['mac_stats_last']}")
    print(f"\nserver {res['server']}")
    print(f"gpu {res['gpu']}")
    print(f"host {res['host']}")
    print(f"server per-request records: {res['server_requests_recorded']}")
    print(f"by condition (last step, 90% t-interval as in MAC's figure script) {res['by_condition']}")
    print(f"projection {res['projection']}")


if __name__ == "__main__":
    main()
