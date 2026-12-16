"""Summarises one orchestrate.py run: per arm, the numbers the two telemetry docs ask for.

Per arm (from phases.jsonl and the block's records):
  validity      failed and retried calls, client exceptions, flush and exit results reject an
                arm (X0.2). Text-only replies (agent-steps with no tool call) and replies cut
                at max_tokens (finish_reason length) are model outcomes, not faults: counted,
                with a warning above 5% of agent-steps or calls
  same work     per arm, the share of (agent, step, call) prompts identical to the isolated
                run of the same branch, by step, and the first step below 1.0. Without
                deterministic inference SGLang ignores the request seed, so branches can drift
                between arms; gain_1 compares like work only up to that step
  work          calls, prompt / cached / completion tokens, wall time, and wall time per
                1k tokens processed (X0.3); working-set ratio = branches x agents x mean
                prompt tokens / KV pool tokens (regime)
  steps         per step: wall, recsys, tail after the 90th-percentile reply; step-index
                skew between concurrent branches (X3)
  server        time-weighted running/queued requests, retractions, queue time and inference
                time per request (export, joined by rid), the policy actually applied (hook)
  sharing       per call, the longest prefix (chat-template tokens, 16-token resolution,
                rounded up) shared with any prompt that reached the server earlier since the
                last flush, from any agent or branch: an upper bound on reuse, split into
                own-branch and extra cross-branch parts, against realised cached tokens (X4).
                Needs transformers and the model's tokenizer (run with the oasis venv); falls
                back to characters, without the realised comparison. Fixed 2026-11-01: the
                earlier per-agent, character-based version missed the header all agents share,
                so realised hits exceeded it
  cpu           CPU seconds per role over the arm, busy cores per client process, event-loop
                lag p99; client_bound when a client process nears one busy core over its step
                span (None without >= 2 CPU samples in it). Lag is reported, not used: the
                step boundary's render/apply block lags every second of short steps even at
                0.35 busy cores (stub), so it measures the longest block, not saturation (X3, R3)
  speculation   windows (astep return to the next call's send), pre-prefill on vs off (R3, R4.4)
  gain 2 bound  (Michelle, 2026-11-01, README decision 5: priority arms deferred) an offline upper
                bound on what any request ordering could save: arm wall / time the server had
                at least one request outstanding (union over calls). Reordering can only fill
                server-idle time, not shorten busy time, if per-request cost is unchanged
                (reordering's effect on batching and cache hits is gain 3). Isolated arms give
                the client-side floor, which no server policy fills; summary.json groups it by
                world and K. Fixed 2026-11-01: the earlier version counted the last request's
                queue time as savable, but that time was spent on the branch's own other
                requests, so it exceeded 1 even at K = 1
Gains: each concurrent arm against the isolated (flush-each) runs of the same branches in the
same job: gain_1 = summed isolated wall / concurrent wall. Walls are step-record spans (first
step start to last step end), so client start-up is left out of both; concurrent clients also
wait at a start gate until all have built their worlds (orchestrate.py), so start-up skew
between them stays out of the concurrent wall.

Usage: python analyze.py <run dir>   (writes <run dir>/summary.json)
"""
import csv
import glob
import hashlib
import gzip
import json
import os
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

# sglang.log stamps are the node's naive local time. Runs before run_meta recorded "tz"
# ran on Cannon (America/New_York); parsing them in the analysing machine's zone (the VM is
# UTC) put every log event 5 h outside its arm, so retractions and batch counts read 0.
LOG_TZ_DEFAULT = "America/New_York"


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def gz_whole(p):
    """The .gz decompresses to its end (it is not one a killed job left half written)."""
    try:
        with gzip.open(p, "rb") as f:
            while f.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def pick(paths):
    """{key: path} from plain and .gz files of the same records. The .gz wins when it is whole:
    job.sh removes the plain file only after its .gz tests whole, and a plain copy next to a
    whole .gz is a stale one from a fetch made while the job ran (rsync keeps what Cannon
    deleted), possibly cut mid-write. A plain file wins over a partial .gz (job killed while
    compressing)."""
    by = {}
    for p in paths:
        by.setdefault(p[:-3] if p.endswith(".gz") else p, []).append(p)
    out = {}
    for k, ps in by.items():
        gz = [p for p in ps if p.endswith(".gz")]
        out[k] = gz[0] if gz and (len(ps) == 1 or gz_whole(gz[0])) else k
    return out


def jl_dir(d, sims=None):
    """One file per sim (see pick)."""
    out = {}
    for k, p in pick(glob.glob(os.path.join(d, "*.jsonl.gz")) +
                     glob.glob(os.path.join(d, "*.jsonl"))).items():
        sim = os.path.basename(k).split(".jsonl")[0]
        if sims is None or sim in sims:
            out[sim] = jl(p)
    return out


def finish_reason(c):
    try:
        return (c.get("response") or {})["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError):
        return None


def prompt_sha(c):
    return hashlib.sha256(json.dumps(c["request"].get("messages"), sort_keys=True)
                          .encode()).hexdigest()[:16]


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


def union_len(iv):
    tot, end = 0.0, None
    for a, b in sorted(x for x in iv if x[1] > x[0]):
        if end is None or a > end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot


_TOK = {}


def tokenizer(model):
    """The served model's HF tokenizer, or None (transformers missing or model not cached)."""
    if model not in _TOK:
        try:
            from transformers import AutoTokenizer
            _TOK[model] = AutoTokenizer.from_pretrained(model)
        except Exception:
            _TOK[model] = None
    return _TOK[model]


def prompt_seq(c, tk):
    """The prompt as the server sees it: chat-template tokens when the tokenizer is available,
    else characters of the serialised messages."""
    q = c["request"]
    if tk is not None:
        return tk.apply_chat_template(q["messages"], tools=q.get("tools"),
                                      add_generation_prompt=True, tokenize=True)
    return json.dumps(q["messages"], sort_keys=True)


SHARE_BLOCK = 16  # prefix resolution of the sharing bound, in tokens (or chars)


def prefix_hashes(seq, blk=SHARE_BLOCK):
    """Hashes of seq's prefixes of length blk, 2*blk, ... (block-aligned keeps memory at about
    1/blk of one hash per token: 111-agent K = 8 arms have ~28M prompt tokens)."""
    h, out = 0, []
    for i in range(0, len(seq) - len(seq) % blk, blk):
        h = hash((h, tuple(seq[i:i + blk])))
        out.append(h)
    return out


def longest_seen(hs, seen, n, blk=SHARE_BLOCK):
    """Upper bound on the longest prefix (of a length-n sequence with block hashes hs) present
    in seen. seen holds every block-aligned prefix of each sequence added, so membership is
    monotone and a binary search finds the longest matched block count m. The true match is
    m*blk plus fewer than blk tokens of the next block, so add blk - 1 unless the match is
    already the whole aligned part and the prompt ends there."""
    lo, hi = 0, len(hs)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if hs[mid - 1] in seen:
            lo = mid
        else:
            hi = mid - 1
    return min(n, lo * blk + (blk - 1))


def sharing_bound(ph, sims, b):
    """Upper bound on prefix-cache reuse (X4). For each call, the longest prefix it shares with
    any prompt that reached the server before it since the last cache flush: from any agent and
    any branch, preprefill requests included. A cache of unlimited size could reuse no more,
    since the radix cache matches whole prefixes only, and never the last prompt token. Split
    into the part available from the call's own branch and the extra from other branches.
    Realised cached tokens above the bound mean the bound is wrong: they are counted."""
    allc = sorted((c for s in sims for c in b.calls.get(s, []) if c.get("request")
                   and c.get("m_up_send")), key=lambda c: c["m_up_send"])
    if not allc:
        return {}
    tk = tokenizer(allc[0]["request"].get("model"))
    per_sim = ph["item"].get("flush") == "each"  # each sequential sim starts on an empty cache
    seen_all, seen_sim = {}, {}
    same = cross = total = cached = 0
    viol, offsets, per_step, missed, missed_step = 0, {}, {}, 0, {}
    for c in allc:
        scope = c["sim"] if per_sim else "arm"
        sa = seen_all.setdefault(scope, set())
        ss = seen_sim.setdefault(c["sim"], set())
        seq = prompt_seq(c, tk)
        hs = prefix_hashes(seq)
        if c["kind"] == "call" and c.get("usage"):
            u = c["usage"]
            n = u.get("prompt_tokens", 0) if tk is not None else len(seq)
            cap = max(0, n - 1)
            best_any = min(cap, longest_seen(hs, sa, len(seq)))
            best_same = min(cap, longest_seen(hs, ss, len(seq)))
            k = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            same += best_same
            cross += best_any - best_same
            total += n
            cached += k
            # the template rendering differs from the server's by a fixed few tokens (7 for
            # Qwen3-4B-Instruct-2507, in the tools header), so allow that much slack
            off = len(seq) - u.get("prompt_tokens", 0) if tk is not None else None
            offsets[off] = offsets.get(off, 0) + 1
            if tk is not None and k > best_any + max(0, off or 0):
                viol += 1
            per_step.setdefault(c["step"], []).append((best_any - best_same) / max(1, n))
            # reuse an unlimited cache would have had and this call did not get: eviction (see
            # the arm's "kv"), or a sibling's prefix still being prefilled when it arrived. The
            # bound rounds up by < SHARE_BLOCK tokens, so ~11 tokens per call is the floor.
            if tk is not None:
                miss = max(0, best_any - k)
                missed += miss
                missed_step[c["step"]] = missed_step.get(c["step"], 0) + miss
        sa.update(hs)
        ss.update(hs)
    unit = "tokens" if tk is not None else "chars"
    return {"unit": unit,
            "bound_frac": r((same + cross) / total) if total else None,
            "bound_same_branch_frac": r(same / total) if total else None,
            "bound_extra_cross_branch_frac": r(cross / total) if total else None,
            "realised_cached_frac": r(cached / total) if total and unit == "tokens" else None,
            "realised_over_bound": r(cached / (same + cross)) if same + cross and unit == "tokens"
            else None,
            "calls_above_bound": viol if unit == "tokens" else None,
            "template_token_offset": offsets if unit == "tokens" else None,
            "extra_cross_branch_frac_by_step": {k: r(sum(v) / len(v)) for k, v in
                                                sorted(per_step.items())},
            "missed_reuse_tokens": missed if unit == "tokens" else None,
            "missed_reuse_tokens_by_step": missed_step if unit == "tokens" else None}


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
        exp_files = pick(glob.glob(os.path.join(d, "server_requests", "*")))
        for p in exp_files.values():
            for x in jl(p):
                rid = x.get("id")
                if rid is None:
                    try:
                        rid = json.loads(x.get("request_parameters") or "{}").get("rid")
                    except ValueError:
                        rid = None
                if rid:
                    self.export[rid] = x
        self.kv = []  # sglang_hooks kv_<pid>.jsonl (KV-pool pressure)
        for p in glob.glob(os.path.join(d, "policy_hook", "kv_*.jsonl")):
            for line in open(p):
                try:
                    self.kv.append(json.loads(line))
                except ValueError:
                    continue
        self.policy = []
        for p in glob.glob(os.path.join(d, "policy_hook", "policy_*.jsonl")):
            self.policy += jl(p)
        cfg = os.path.join(d, "server_config.json")
        self.config = json.load(open(cfg)) if os.path.exists(cfg) else {}
        rm = os.path.join(os.path.dirname(d.rstrip("/")), "run_meta.json")
        tz = (json.load(open(rm)).get("tz") if os.path.exists(rm) else None) or LOG_TZ_DEFAULT
        self.log_events = self._parse_log(os.path.join(d, "sglang.log"), ZoneInfo(tz))

    @staticmethod
    def _parse_log(path, tz):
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
            # naive local time of the server node, not of the machine running this script
            wall = datetime.strptime(ts, fmt).replace(tzinfo=tz).timestamp()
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
    length = sum(1 for c in calls if finish_reason(c) == "length")
    exc = sum(1 for x in ast if x.get("exception"))
    flush_ok = all(f["ok"] for f in ph.get("flushes", []))
    n_agents = max([b.meta[s]["n_agents"] for s in sims if s in b.meta] or [0])
    det = bool((b.config.get("flags") or {}).get("enable-deterministic-inference"))
    mean_prompt = prompt / len(calls) if calls else 0
    out = {"block": ph["block"], "arm": ph["name"], "workload": ph["item"].get("workload"),
           "layout": ph["item"].get("layout"),
           "repeat": ph["item"].get("repeat", 0), "world": ph["item"].get("world"),
           "branches": ph["item"].get("branches"), "K": len(sims), "wall_s": r(wall, 1),
           "deterministic": det,
           "wall_with_startup_s": r(t1 - t0, 1),
           "valid": {"rejected": bool(failed or retried or exc or not flush_ok
                                      or not ph.get("ok")),
                     "failed_calls": failed, "retried_calls": retried,
                     "client_exceptions": exc, "flush_ok": flush_ok, "exit_ok": ph.get("ok"),
                     "empty_agent_steps": empty, "length_cut_calls": length,
                     "warnings": [w for w, bad in (
                         ("empty_agent_steps > 5%", ast and empty > 0.05 * len(ast)),
                         ("length_cut_calls > 5%", calls and length > 0.05 * len(calls)))
                         if bad]},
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
    timed = [x for x in exp if has_sched_times(x)]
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
        "export_joined": len(exp), "export_with_sched_times": len(timed),
        "queue_time_p50_s": r(pct([x.get("queue_time") for x in timed], 0.5)),
        "queue_time_p90_s": r(pct([x.get("queue_time") for x in timed], 0.9)),
        "inference_time_p50_s": r(pct([x.get("inference_time") for x in timed], 0.5)),
        "requests_retracted": sum(1 for x in exp if (x.get("total_retractions") or 0) > 0),
        "policy_applied": pol or None}

    out["kv"] = kv_summary([e for e in b.kv if w0 <= e.get("wall", 0) <= w1],
                           b.config.get("capacity", {}).get("max_total_num_tokens"))
    out["sharing"] = sharing_bound(ph, sims, b)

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
    # when a client process stays near one busy core over its own span. lagged_seconds_frac
    # (seconds of the span whose p99 lag >= 100 ms) is a diagnostic only
    lag_med = sorted(lag)[len(lag) // 2] if lag else None
    lag_in = [x["p99_ms"] for s in sims for x in b.loop_lag.get(s, [])
              if s in win and win[s][0] <= x["m"] <= win[s][1] + 1]
    lagged = r(sum(v >= 100 for v in lag_in) / len(lag_in), 2) if len(lag_in) >= 5 else None
    out["cpu"] = {"cpu_s_by_role": {k: r(v, 1) for k, v in roles.items()},
                  "cores_busy_by_role": {k: r(v / wall, 2) for k, v in roles.items()} if wall else None,
                  "client_cores_busy": busy,
                  "loop_lag_p99_ms_max": max(lag) if lag else None,
                  "loop_lag_p99_ms_median": lag_med,
                  "lagged_seconds_frac": lagged, "lag_seconds_in_span": len(lag_in),
                  "client_bound": max(busy.values()) >= 0.85 if busy else None}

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

    # gain 2 upper bound: wall / time the server had work outstanding. Reordering requests
    # (any priority rule) can only fill time when no request is outstanding; it cannot shorten
    # time the server is already working, assuming per-request cost is unchanged (changes to
    # batching or cache hits from reordering are gain 3, not counted here).
    if ph["item"].get("layout", "sequential") == "sequential":
        windows = [(min(x["m_start"] for x in b.steps[sm]), max(x["m_end"] for x in b.steps[sm]),
                    [sm]) for sm in sims if b.steps.get(sm)]
    else:
        windows = [(min(x["m_start"] for x in st_all), max(x["m_end"] for x in st_all), sims)
                   ] if st_all else []
    span_s = busy_s = 0.0
    for a0, a1, sms in windows:
        iv = [(max(a0, c["m_up_send"]), min(a1, c["m_up_recv"])) for sm in sms
              for c in b.calls.get(sm, []) if c.get("m_up_send") and c.get("m_up_recv")]
        span_s += a1 - a0
        busy_s += union_len(iv)
    out["gain2_bound"] = {
        "upper_bound": r(span_s / busy_s, 3) if busy_s else None,
        "method": "wall / server-busy time (union of outstanding requests)",
        "span_s": r(span_s, 2), "busy_s": r(busy_s, 2), "idle_s": r(span_s - busy_s, 2),
        "idle_frac": r((span_s - busy_s) / span_s) if span_s else None}
    out["_sim_wall"] = spans
    out["_prompts"] = {s: {(c["agent"], c["step"], c.get("call")): prompt_sha(c)
                           for c in b.calls.get(s, []) if c["kind"] == "call" and c.get("request")}
                       for s in sims}
    return out


def has_sched_times(x):
    """Export record carries the scheduler's per-request times. Runs before the
    sglang_hooks time-stats patch (e.g. timing pilot 56900853) lost them between the
    detokenizer and the tokenizer: queue_time 0.0, no forward_entry_time, and inference_time
    equal to the finish timestamp. Such records must not count as zero queueing."""
    return bool(x.get("forward_entry_time"))


def kv_summary(ev, pool_size):
    """KV-pool pressure in an arm's window, from sglang_hooks (kv_<pid>.jsonl): admissions
    refused for lack of room, radix-cache eviction (how much, how deep in the prefix tree, how
    long idle), retractions and the prefill they force again, and the pool's state. None when
    the hook wrote nothing in the window (no pressure, or a run before the hook)."""
    ev = [e for e in ev if e.get("kind") in ("admit", "evict", "retract")]
    if not ev:
        return None
    adm = [e for e in ev if e["kind"] == "admit"]
    evi = [e for e in ev if e["kind"] == "evict"]
    ret = [e for e in ev if e["kind"] == "retract"]
    pools = [e["pool"] for e in adm + evi if e.get("pool")] + \
        [e[k] for e in ret for k in ("pool_before", "pool_after") if e.get(k)]

    def add(dst, src):
        for k, v in (src or {}).items():
            dst[k] = dst.get(k, 0) + v
        return dst
    depth, age = {}, {}
    for e in evi:
        add(depth, e.get("by_depth"))
        add(age, e.get("by_age"))
    rr = [x for e in ret for x in e["retracted"]]
    rooms = [e["least_room_at_refusal"] for e in adm if e.get("least_room_at_refusal") is not None]
    prot = [p["protected"] for p in pools if p.get("protected") is not None]
    free = [p["free"] for p in pools if p.get("free") is not None]
    return {
        "admit_refusals": sum(e["results"].get("NO_TOKEN", 0) for e in adm),
        "admit_refused_seconds": sum(1 for e in adm if e["results"].get("NO_TOKEN")),
        "admit_refused_requests": len({x for e in adm for x in e.get("rids_refused", [])}),
        "admit_least_room_tokens": min(rooms) if rooms else None,
        "evict_calls": sum(e["calls"] for e in evi),
        "evicted_tokens": sum(e["freed"] for e in evi),
        "evict_shortfall_tokens": sum(max(0, e["asked"] - e["freed"]) for e in evi),
        "evicted_tokens_by_depth": depth or None, "evicted_tokens_by_idle_age": age or None,
        "retract_events": len(ret), "retracted_requests": len(rr),
        "retracted_distinct_rids": len({x["rid"] for x in rr}),
        "reprefill_tokens": sum(x["input_len"] + x["output_len"] for x in rr),
        "retracted_output_tokens": sum(x["output_len"] for x in rr),
        "aborted_requests": sum(len(e["aborted"]) for e in ret),
        "new_token_ratio_min": min((e["new_token_ratio_after"] for e in ret
                                    if e.get("new_token_ratio_after") is not None), default=None),
        "pool_tokens": pool_size,
        "peak_protected_frac": r(max(prot) / pool_size, 3) if prot and pool_size else None,
        "min_free_frac": r(min(free) / pool_size, 3) if free and pool_size else None}


def same_work(arms):
    """Per arm, prompts identical to the first isolated run of the same branch in the same world
    and inference mode. An isolated repeat against the first gives the drift with no
    concurrency. Deterministic arms must show none (README decision 4): any is a bug."""
    ref = {}
    for a in arms:
        if a["layout"] == "sequential" and a["arm"].startswith("iso"):
            for sim, pr in a["_prompts"].items():
                ref.setdefault((a["world"], a["deterministic"], sim.split(".")[-1]), (sim, pr))
    for a in arms:
        n = same = 0
        by_step = {}
        for sim, pr in a["_prompts"].items():
            rs, rp = ref.get((a["world"], a["deterministic"], sim.split(".")[-1]),
                             (None, None))
            if rp is None or rs == sim:
                continue
            for k, h in pr.items():
                if k in rp:
                    n += 1
                    same += h == rp[k]
                    st = by_step.setdefault(k[1], [0, 0])
                    st[0] += h == rp[k]
                    st[1] += 1
        frac = {st: r(v[0] / v[1], 2) for st, v in sorted(by_step.items())}
        a["same_work"] = {"compared": n, "identical_frac": r(same / n, 3) if n else None,
                          "by_step": frac,
                          "first_divergent_step": next((st for st, f in frac.items() if f < 1),
                                                       None)}
        if a["deterministic"] and n and same < n:
            a["valid"]["warnings"].append("deterministic arm diverged from its isolated run (bug)")


def gains(arms):
    """gain_1 per concurrent arm: summed isolated wall of its branches / its wall, against
    isolated runs in the same world and inference mode (same block family first, then any)."""
    iso, iso_any = {}, {}
    for a in arms:
        if a["layout"] == "sequential" and a["arm"].startswith("iso"):
            for sim, w in a["_sim_wall"].items():
                br = sim.split(".")[-1]
                iso.setdefault((a["world"], a["deterministic"], a["block"].rstrip("0123456789"),
                                br), []).append(w)
                iso_any.setdefault((a["world"], a["deterministic"], br), []).append(w)
    for a in arms:
        if a["layout"] in ("concurrent", "staggered"):
            ws = [iso.get((a["world"], a["deterministic"], a["block"].rstrip("0123456789"), br))
                  or iso_any.get((a["world"], a["deterministic"], br)) for br in a["branches"]]
            if all(ws):
                tot = sum(sum(w) / len(w) for w in ws)
                a["gain_1_vs_isolated"] = r(tot / a["wall_s"], 2)


def det_slowdown(arms):
    """Each normal-mode arm <fam>_normal_<wl> against the deterministic arm <fam>_<wl> of the
    same world and repeat: deterministic wall / normal wall (timing_pilot's k2, cross_job1's
    iso and k4), per 1k tokens too, since the two modes can generate different lengths."""
    det = {(a["world"], a["arm"], a["repeat"]): a for a in arms if a["deterministic"]}
    for a in arms:
        if not a["deterministic"] and "_normal_" in a["arm"]:
            d = det.get((a["world"], a["arm"].replace("_normal_", "_"), a["repeat"]))
            if d and a["wall_s"]:
                a["det_slowdown"] = {
                    "vs": d["arm"], "wall": r(d["wall_s"] / a["wall_s"], 2),
                    "per_1k_tokens": r(d["work"]["s_per_1k_tokens"] / a["work"]["s_per_1k_tokens"], 2)
                    if d["work"]["s_per_1k_tokens"] and a["work"]["s_per_1k_tokens"] else None}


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
    same_work(arms)
    det_slowdown(arms)
    for a in arms:
        a.pop("_sim_wall", None)
        a.pop("_prompts", None)
    skipped = [{"block": p["block"], "name": p.get("name"), "why": p["skipped"],
                "error": p.get("error")}
               for p in phases if p.get("skipped")]
    # the two workloads are reported separately, never pooled
    by_wl = {}
    for a in arms:
        by_wl.setdefault(a.get("workload") or "none", []).append(a["arm"] + f".r{a['repeat']}")
    g2 = {}
    for a in arms:
        ub = a["gain2_bound"]["upper_bound"]
        if ub is not None:
            key = f"K{a['K']}" + ("_isolated" if a["layout"] == "sequential" else "")
            g2.setdefault(a["world"], {}).setdefault(key, []).append(
                {"arm": a["arm"], "repeat": a["repeat"], "deterministic": a["deterministic"],
                 "upper_bound": ub})
    out = {"arms": arms, "by_workload": by_wl, "skipped": skipped,
           "gain2_upper_bound_by_world_K": g2}
    with open(os.path.join(run, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    arms = sorted(arms, key=lambda a: str(a.get("workload")))  # print one workload at a time
    hdr = ("workload", "block", "det", "arm", "rep", "K", "wall_s", "rejected", "s/1k tok", "tail_share",
           "cache_hit", "gain_1", "gain2_ub", "same_work", "client_bound")
    print(" | ".join(hdr))
    for a in arms:
        print(" | ".join(str(x) for x in (
            a.get("workload"), a["block"], a["deterministic"], a["arm"], a["repeat"], a["K"], a["wall_s"], a["valid"]["rejected"],
            a["work"]["s_per_1k_tokens"], a["steps"]["tail_share"], a["work"]["cache_hit"],
            a.get("gain_1_vs_isolated"), a["gain2_bound"]["upper_bound"], a["same_work"]["identical_frac"],
            a["cpu"]["client_bound"])))
    if skipped:
        print("skipped:", skipped)


if __name__ == "__main__":
    main(sys.argv[1])
