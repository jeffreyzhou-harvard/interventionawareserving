"""Summarises one orchestrate.py run: per arm, the numbers the two telemetry docs ask for.

Per arm (from phases.jsonl and the block's records):
  validity      failed, empty and retried calls, client exceptions, flush results (X0.2);
                an arm with any of them is marked rejected
  work          calls, prompt / cached / completion tokens, wall time, and wall time per
                1k tokens processed (X0.3); working-set ratio = branches x agents x mean
                prompt tokens / KV pool tokens (regime)
  steps         per step: wall, recsys, tail after the 90th-percentile reply; step-index
                skew between concurrent branches (X3)
  server        time-weighted running/queued requests, retractions, queue time and inference
                time per request (export, joined by rid), the policy actually applied (hook)
  sharing       per call, the longest prefix shared with an earlier prompt of the same agent,
                from the same branch or another one (upper bound on reuse, in characters of
                the serialised request), against realised cached tokens (X4)
  cpu           CPU seconds per role over the arm, busy cores per client process, event-loop
                lag p99; client_bound when a client nears one busy core or its loop lags by
                the 100 ms poll period (X3, R3; the big world's check)
  speculation   windows (astep return to the next call's send), pre-prefill on vs off (R3, R4.4)
Gains: each concurrent arm against the isolated (flush-each) runs of the same branches in the
same job: gain_1 = summed isolated wall / concurrent wall. Walls are step-record spans (first
step start to last step end), so client start-up is left out of both.

Usage: python analyze.py <run dir>   (writes <run dir>/summary.json)
"""
import csv
import glob
import gzip
import json
import os
import re
import sys
from datetime import datetime


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def jl_dir(d, sims=None):
    out = {}
    for p in glob.glob(os.path.join(d, "*.jsonl")) + glob.glob(os.path.join(d, "*.jsonl.gz")):
        sim = os.path.basename(p).split(".jsonl")[0]
        if sims is None or sim in sims:
            out[sim] = jl(p)
    return out


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def r(x, n=3):
    return None if x is None else round(x, n)


def tw(rows, col, t0, t1):
    pts = [(t, v) for t, v in rows if t0 <= t <= t1 and v is not None] if rows else []
    pts = [(t, v[col]) for t, v in pts if v.get(col) is not None]
    if len(pts) < 2:
        return None
    area = tot = 0.0
    for (ta, va), (tb, _) in zip(pts, pts[1:]):
        area += va * (tb - ta)
        tot += tb - ta
    return {"mean": r(area / tot, 2), "peak": max(v for _, v in pts)}


def lcp(a, b):
    n, i = min(len(a), len(b)), 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Block:
    def __init__(self, d):
        self.d = d
        self.calls = jl_dir(os.path.join(d, "calls"))
        self.agent_steps = jl_dir(os.path.join(d, "agent_steps"))
        self.steps = jl_dir(os.path.join(d, "steps"))
        self.loop_lag = jl_dir(os.path.join(d, "loop_lag"))
        self.meta = {os.path.basename(p)[:-5]: json.load(open(p))
                     for p in glob.glob(os.path.join(d, "sim_meta", "*.json"))}
        self.metrics = []
        mp = os.path.join(d, "metrics.csv")
        if os.path.exists(mp):
            with open(mp) as f:
                for row in csv.DictReader(f):
                    try:
                        self.metrics.append((float(row["mono"]), {
                            "running": float(row["sglang:num_running_reqs"]),
                            "queued": float(row["sglang:num_queue_reqs"])}))
                    except (ValueError, TypeError, KeyError):
                        continue
        self.export = {}
        for p in glob.glob(os.path.join(d, "server_requests", "*")):
            for x in jl(p):
                rid = x.get("id")
                if rid is None:
                    try:
                        rid = json.loads(x.get("request_parameters") or "{}").get("rid")
                    except ValueError:
                        rid = None
                if rid:
                    self.export[rid] = x
        self.policy = []
        for p in glob.glob(os.path.join(d, "policy_hook", "*.jsonl")):
            self.policy += jl(p)
        cfg = os.path.join(d, "server_config.json")
        self.config = json.load(open(cfg)) if os.path.exists(cfg) else {}
        self.log_events = self._parse_log(os.path.join(d, "sglang.log"))

    @staticmethod
    def _parse_log(path):
        ev = []
        if not os.path.exists(path):
            return ev
        pat = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d{3})?)[^\]]*\]\s*(.*)")
        for line in open(path, errors="replace"):
            m = pat.search(line)
            if not m:
                continue
            ts, msg = m.groups()
            fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in ts else "%Y-%m-%d %H:%M:%S"
            wall = datetime.strptime(ts, fmt).timestamp()
            if msg.startswith("Decode batch"):
                n = re.search(r"#running-req: (\d+)", msg)
                ev.append((wall, "decode", int(n.group(1)) if n else None))
            elif msg.startswith("Prefill batch"):
                n = re.search(r"#new-token: (\d+), #cached-token: (\d+)", msg)
                ev.append((wall, "prefill", tuple(map(int, n.groups())) if n else None))
            elif "Retract requests" in msg:
                n = re.search(r"#retracted_reqs: (\d+)", msg)
                ev.append((wall, "retract", int(n.group(1)) if n else None))
        return ev


def arm_summary(ph, b, cpu_rows, kv_tokens):
    sims = ph.get("sims") or []
    t0, t1 = ph["m_start"], ph["m_end"]
    w0, w1 = ph["wall_start"], ph["wall_end"]
    calls = [c for s in sims for c in b.calls.get(s, []) if c["kind"] == "call"]
    pre = [c for s in sims for c in b.calls.get(s, []) if c["kind"] == "preprefill"]
    ast = [x for s in sims for x in b.agent_steps.get(s, [])]
    u = [c.get("usage") or {} for c in calls]
    prompt = sum(x.get("prompt_tokens", 0) for x in u)
    cached = sum(((x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for x in u)
    compl = sum(x.get("completion_tokens", 0) for x in u)
    # span: first step start to last step end over the arm's sims, which leaves out client
    # start-up (OASIS import, agent graph) so isolated and concurrent arms compare alike
    # (sequential arms: the sum of per-sim spans, which also leaves out the gaps between them)
    spans = {sm: max(x["m_end"] for x in b.steps[sm]) - min(x["m_start"] for x in b.steps[sm])
             for sm in sims if b.steps.get(sm)}
    st_all = [x for sm in sims for x in b.steps.get(sm, [])]
    if not st_all:
        wall = t1 - t0
    elif ph["item"].get("layout", "sequential") == "sequential":
        wall = sum(spans.values())
    else:
        wall = max(x["m_end"] for x in st_all) - min(x["m_start"] for x in st_all)
    failed = sum(c["status"] != 200 for c in calls)
    retried = sum(1 for c in calls if c.get("retry_count") not in (None, "0"))
    empty = sum(1 for x in ast if x.get("empty"))
    exc = sum(1 for x in ast if x.get("exception"))
    flush_ok = all(f["ok"] for f in ph.get("flushes", []))
    n_agents = max([b.meta[s]["n_agents"] for s in sims if s in b.meta] or [0])
    mean_prompt = prompt / len(calls) if calls else 0
    out = {"block": ph["block"], "arm": ph["name"], "workload": ph["item"].get("workload"),
           "layout": ph["item"].get("layout"),
           "repeat": ph["item"].get("repeat", 0), "world": ph["item"].get("world"),
           "branches": ph["item"].get("branches"), "K": len(sims), "wall_s": r(wall, 1),
           "wall_with_startup_s": r(t1 - t0, 1),
           "valid": {"rejected": bool(failed or retried or empty or exc or not flush_ok
                                      or not ph.get("ok")),
                     "failed_calls": failed, "retried_calls": retried, "empty_agent_steps": empty,
                     "client_exceptions": exc, "flush_ok": flush_ok, "exit_ok": ph.get("ok")},
           "work": {"calls": len(calls), "prompt_tokens": prompt, "cached_tokens": cached,
                    "completion_tokens": compl,
                    "cache_hit": r(cached / prompt) if prompt else None,
                    "s_per_1k_tokens": r(1000 * wall / (prompt + compl)) if prompt else None,
                    "s_per_1k_uncached_prompt": r(1000 * wall / (prompt - cached))
                    if prompt > cached else None,
                    "working_set_ratio": r(len(sims) * n_agents * mean_prompt / kv_tokens, 2)
                    if kv_tokens else None}}

    # steps: wall, recsys, tail after p90 reply
    srows = []
    for s in sims:
        cs = [c for c in b.calls.get(s, []) if c["kind"] == "call"]
        for st in b.steps.get(s, []):
            if not st["n_llm"]:
                continue
            ends = [c["m_out"] for c in cs if c["step"] == st["step"]]
            srows.append({"sim": s, "step": st["step"], "step_s": st["m_end"] - st["m_start"],
                          "recsys_s": (st.get("m_rec_end") or st["m_start"]) -
                          (st.get("m_rec_start") or st["m_start"]),
                          "tail_s": st["m_end"] - pct(ends, 0.9) if ends else None})
    out["steps"] = {"n": len(srows), "mean_step_s": r(sum(x["step_s"] for x in srows) / len(srows), 2)
                    if srows else None,
                    "mean_recsys_s": r(sum(x["recsys_s"] for x in srows) / len(srows), 3)
                    if srows else None,
                    "mean_tail_after_p90_s": r(sum(x["tail_s"] or 0 for x in srows) / len(srows), 2)
                    if srows else None,
                    "tail_share": r(sum(x["tail_s"] or 0 for x in srows) /
                                    sum(x["step_s"] for x in srows)) if srows else None}
    if len(sims) > 1:
        bounds = {s: [(x["m_start"], x["step"]) for x in b.steps.get(s, [])] for s in sims}
        skews = []
        t = t0
        while t < t1:
            cur = [max([st for m, st in bounds[s] if m <= t] or [None], key=lambda v: -1 if v is None else v)
                   for s in sims]
            cur = [c for c in cur if c is not None]
            if len(cur) == len(sims):
                skews.append(max(cur) - min(cur))
            t += 1.0
        out["steps"]["skew_mean"] = r(sum(skews) / len(skews), 2) if skews else None
        out["steps"]["skew_max"] = max(skews) if skews else None

    # server
    ev = [e for e in b.log_events if w0 <= e[0] <= w1]
    exp = [b.export[c["rid"]] for c in calls if c.get("rid") in b.export]
    pol = {}
    for p in b.policy:
        if w0 <= p["wall"] <= w1:
            for k, v in p["active_counts"].items():
                pol[k] = pol.get(k, 0) + v
    out["server"] = {
        "running": tw(b.metrics, "running", t0, t1), "queued": tw(b.metrics, "queued", t0, t1),
        "retractions": sum(e[2] or 0 for e in ev if e[1] == "retract"),
        "decode_iters": sum(1 for e in ev if e[1] == "decode"),
        "prefill_iters": sum(1 for e in ev if e[1] == "prefill"),
        "export_joined": len(exp),
        "queue_time_p50_s": r(pct([x.get("queue_time") for x in exp], 0.5)),
        "queue_time_p90_s": r(pct([x.get("queue_time") for x in exp], 0.9)),
        "inference_time_p50_s": r(pct([x.get("inference_time") for x in exp], 0.5)),
        "requests_retracted": sum(1 for x in exp if (x.get("total_retractions") or 0) > 0),
        "policy_applied": pol or None}

    # prefix sharing: upper bound (chars of serialised messages) vs realised cached tokens
    by_agent = {}
    for c in sorted(calls, key=lambda c: c["m_in"]):
        by_agent.setdefault(c["agent"], []).append(c)
    same, cross, n_chars = 0, 0, 0
    per_step = {}
    for agent, cs in by_agent.items():
        texts = [json.dumps(c["request"]["messages"], sort_keys=True) for c in cs]
        for i, c in enumerate(cs):
            best_same = max([lcp(texts[i], texts[j]) for j in range(i) if cs[j]["sim"] == c["sim"]]
                            or [0])
            best_cross = max([lcp(texts[i], texts[j]) for j in range(i) if cs[j]["sim"] != c["sim"]]
                             or [0])
            same += best_same
            cross += max(0, best_cross - best_same)
            n_chars += len(texts[i])
            per_step.setdefault(c["step"], []).append(best_cross / max(1, len(texts[i])))
    out["sharing"] = {"bound_same_branch_frac": r(same / n_chars) if n_chars else None,
                      "bound_extra_cross_branch_frac": r(cross / n_chars) if n_chars else None,
                      "realised_cached_frac": out["work"]["cache_hit"],
                      "cross_branch_prefix_frac_by_step": {k: r(sum(v) / len(v)) for k, v in
                                                           sorted(per_step.items())}}

    # cpu per role over the arm
    first, last = {}, {}
    for x in cpu_rows:
        if t0 <= x["m"] <= t1:
            k = (x["role"].split(":")[0], x["pid"])
            first.setdefault(k, x)
            last[k] = x
    roles = {}
    for k, x in last.items():
        f = first[k]
        roles[k[0]] = roles.get(k[0], 0) + (x["utime_s"] + x["stime_s"]) - (f["utime_s"] + f["stime_s"])
    # per client process, CPU within its own step span (first step start to last step end), so
    # OASIS import and agent-graph start-up are left out; needs >= 2 one-second samples in it
    win = {sm: (min(x["m_start"] for x in b.steps[sm]), max(x["m_end"] for x in b.steps[sm]))
           for sm in sims if b.steps.get(sm)}
    cf, cl = {}, {}
    for x in cpu_rows:
        sm = x["role"].split(":", 1)[1] if x["role"].startswith("client:") else None
        if sm in win and win[sm][0] <= x["m"] <= win[sm][1]:
            cf.setdefault((sm, x["pid"]), x)
            cl[(sm, x["pid"])] = x
    used, dt = {}, {}
    for k, x in cl.items():
        f = cf[k]
        if x["m"] > f["m"]:
            used[k[0]] = used.get(k[0], 0) + (x["utime_s"] + x["stime_s"]) - (f["utime_s"] + f["stime_s"])
            dt[k[0]] = max(dt.get(k[0], 0), x["m"] - f["m"])
    busy = {sm: r(used[sm] / dt[sm], 2) for sm in used if dt[sm] > 0}
    lag = [x["p99_ms"] for s in sims for x in b.loop_lag.get(s, [])]
    # client_bound: an OASIS client is one asyncio loop, so it saturates at one core; it binds
    # when a client process stays near one busy core over its own span, or its loop runs late by
    # the 100 ms platform poll period or more in the median second
    lag_med = sorted(lag)[len(lag) // 2] if lag else None
    out["cpu"] = {"cpu_s_by_role": {k: r(v, 1) for k, v in roles.items()},
                  "cores_busy_by_role": {k: r(v / wall, 2) for k, v in roles.items()} if wall else None,
                  "client_cores_busy": busy,
                  "loop_lag_p99_ms_max": max(lag) if lag else None,
                  "loop_lag_p99_ms_median": lag_med,
                  "client_bound": bool((busy and max(busy.values()) >= 0.85) or
                                       (lag_med is not None and lag_med >= 100))}

    # speculation windows and pre-prefill
    nxt = {}
    for x in ast:
        if x.get("http"):
            nxt[(x["sim"], x["agent"], x["step"])] = x["http"][0]["m_send"]
    win = [nxt[(x["sim"], x["agent"], x["step"] + 1)] - x["m_astep_return"] for x in ast
           if x.get("m_astep_return") and (x["sim"], x["agent"], x["step"] + 1) in nxt]
    pre_steps = set()
    for s in sims:
        pre_steps |= set(b.meta.get(s, {}).get("preprefill_steps") or [])
    spec = {"window_p50_s": r(pct(win, 0.5)), "window_p90_s": r(pct(win, 0.9)), "n_windows": len(win)}
    if pre_steps:
        on = [c for c in calls if c["step"] in pre_steps]
        off = [c for c in calls if c["step"] not in pre_steps and c["step"] - 1 in
               {x["step"] for x in ast}]

        def hit(cs):
            p = sum((c.get("usage") or {}).get("prompt_tokens", 0) for c in cs)
            k = sum((((c.get("usage") or {}).get("prompt_tokens_details") or {})
                     .get("cached_tokens") or 0) for c in cs)
            return r(k / p) if p else None
        spec.update(preprefill_steps=sorted(pre_steps), preprefill_requests=len(pre),
                    cache_hit_on=hit(on), cache_hit_off=hit(off),
                    step_s_on=r(pct([x["step_s"] for x in srows if x["step"] in pre_steps], 0.5), 2),
                    step_s_off=r(pct([x["step_s"] for x in srows if x["step"] not in pre_steps], 0.5), 2))
    out["speculation"] = spec
    out["_sim_wall"] = spans
    return out


def gains(arms):
    """gain_1 per concurrent arm: summed isolated wall of its branches / its wall."""
    iso = {}
    for a in arms:
        if a["layout"] == "sequential" and a["arm"].startswith(("iso", "det_iso")):
            for sim, w in a["_sim_wall"].items():
                br = sim.split(".")[-1]
                iso.setdefault((a["world"], a["block"].rstrip("0123456789"), br), []).append(w)
    for a in arms:
        if a["layout"] in ("concurrent", "staggered"):
            ws = [iso.get((a["world"], a["block"].rstrip("0123456789"), br)) or
                  iso.get((a["world"], "fcfs", br)) for br in a["branches"]]
            if all(ws):
                tot = sum(sum(w) / len(w) for w in ws)
                a["gain_1_vs_isolated"] = r(tot / a["wall_s"], 2)


def main(run):
    phases = jl(os.path.join(run, "phases.jsonl"))
    cpu = jl(os.path.join(run, "cpu.jsonl")) if os.path.exists(os.path.join(run, "cpu.jsonl")) else []
    blocks, arms = {}, []
    for ph in phases:
        if ph.get("do") != "arm" or ph.get("skipped"):
            continue
        if ph["block"] not in blocks:
            blocks[ph["block"]] = Block(os.path.join(run, ph["block"]))
        b = blocks[ph["block"]]
        kv = (b.config.get("capacity") or {}).get("max_total_num_tokens")
        arms.append(arm_summary(ph, b, cpu, kv))
    gains(arms)
    for a in arms:
        a.pop("_sim_wall", None)
    skipped = [{"block": p["block"], "name": p.get("name"), "why": p["skipped"]}
               for p in phases if p.get("skipped")]
    # the two workloads are reported separately, never pooled
    by_wl = {}
    for a in arms:
        by_wl.setdefault(a.get("workload") or "none", []).append(a["arm"] + f".r{a['repeat']}")
    out = {"arms": arms, "by_workload": by_wl, "skipped": skipped}
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    arms = sorted(arms, key=lambda a: str(a.get("workload")))  # print one workload at a time
    hdr = ("workload", "block", "arm", "rep", "K", "wall_s", "rejected", "s/1k tok", "tail_share",
           "cache_hit", "gain_1", "client_bound")
    print(" | ".join(hdr))
    for a in arms:
        print(" | ".join(str(x) for x in (
            a.get("workload"), a["block"], a["arm"], a["repeat"], a["K"], a["wall_s"], a["valid"]["rejected"],
            a["work"]["s_per_1k_tokens"], a["steps"]["tail_share"], a["work"]["cache_hit"],
            a.get("gain_1_vs_isolated"), a["cpu"]["client_bound"])))
    if skipped:
        print("skipped:", skipped)


if __name__ == "__main__":
    main(sys.argv[1])
