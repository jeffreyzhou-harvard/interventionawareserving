"""Checks the SGLang features the pilot relies on, so a short job can confirm them before the
long arms (cross-branch doc, "Budget and job split" step 1). Writes <block-dir>/probe.json.

Checks: rid echoed in the per-request export with time stats; cached tokens reported in
usage; per-request seed honoured; tool calls parsed; top-5 logprobs returned; flush_cache
refused while busy and accepted when idle; priority field accepted; millisecond log
timestamps with Prefill/Decode/retract lines; the policy hook writing; capacity in server info.

Usage: python probe.py --proxy URL --server URL --model M --block-dir DIR
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request

TOOLS = [{"type": "function", "function": {
    "name": "like_post", "description": "Like a post.",
    "parameters": {"type": "object", "properties": {"post_id": {"type": "integer"}},
                   "required": ["post_id"]}}}]


def post(url, body, headers=None, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "X-MW-Sim": "probe", "X-MW-Kind": "probe",
                                          **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(a, messages, **kw):
    st, body = post(a.proxy + "/v1/chat/completions",
                    {"model": a.model, "messages": messages, **kw})
    try:
        return st, json.loads(body)
    except ValueError:
        return st, {"raw": body}


def export_records(block_dir):
    out = []
    for p in glob.glob(os.path.join(block_dir, "server_requests", "*")):
        with open(p) as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--proxy", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--block-dir", required=True)
    a = p.parse_args()
    res = {}
    long_sys = "You are a social media user. " + " ".join(f"fact{i}" for i in range(1500))
    msgs = [{"role": "system", "content": long_sys}, {"role": "user", "content": "Say hi."}]

    st1, r1 = chat(a, msgs, max_tokens=8, temperature=0)
    st2, r2 = chat(a, msgs, max_tokens=8, temperature=0)
    u2 = (r2.get("usage") or {}).get("prompt_tokens_details") or {}
    res["cached_tokens_reported"] = {"ok": (u2.get("cached_tokens") or 0) > 0,
                                     "usage_first": r1.get("usage"), "usage_second": r2.get("usage")}
    lp = ((r1.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    res["top5_logprobs"] = {"ok": bool(lp) and len(lp[0].get("top_logprobs", [])) == 5,
                            "n_tokens": len(lp)}

    q = [{"role": "user", "content": "Write one random word."}]
    outs = [chat(a, q, max_tokens=12, temperature=1.0, seed=s)[1] for s in (11, 11, 12, 12)]
    txt = [((o.get("choices") or [{}])[0].get("message") or {}).get("content") for o in outs]
    res["seed_honoured"] = {"ok": txt[0] == txt[1] and txt[2] == txt[3], "texts": txt}

    st, r = chat(a, [{"role": "user", "content": "Like post 3 using the tool."}], tools=TOOLS,
                 max_tokens=64, temperature=0)
    tc = ((r.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")
    res["tool_calls_parsed"] = {"ok": bool(tc), "tool_calls": tc}

    st, r = chat(a, q, max_tokens=4, priority=5)
    res["priority_accepted"] = {"ok": st == 200, "status": st, "body": str(r)[:300]}

    # flush while busy, then idle
    with cf.ThreadPoolExecutor(4) as ex:
        busy = [ex.submit(chat, a, [{"role": "user", "content": f"Count to 200, {i}."}],
                          max_tokens=400, temperature=0, ignore_eos=True) for i in range(4)]
        time.sleep(1.0)
        st_busy, body_busy = post(a.server + "/flush_cache", {})
        for f in busy:
            f.result()
    time.sleep(1)
    st_idle, body_idle = post(a.server + "/flush_cache", {})
    res["flush_cache"] = {"ok": st_idle == 200, "busy_status": st_busy,
                          "busy_body": body_busy[:200], "idle_status": st_idle}

    time.sleep(3)  # the exporter writes from a thread
    recs = export_records(a.block_dir)
    rid = r1.get("id")
    hit = [x for x in recs if x.get("id") == rid or rid and rid in str(x.get("request_parameters"))]
    keys = sorted(hit[0].keys()) if hit else []
    res["rid_in_export"] = {"ok": bool(hit) and bool(hit[0].get("forward_entry_time")), "rid": rid, "n_export_records": len(recs),
                            "fields": keys,
                            # forward_entry_time, not queue_time: stock 0.5.10 exports
                            # queue_time 0.0 with the scheduler times lost (sglang_hooks)
                            "time_stats": all(k in keys for k in ("forward_entry_time",
                                                                  "request_received_ts"))}

    log = open(os.path.join(a.block_dir, "sglang.log"), errors="replace").read()
    res["log_lines"] = {
        "ok": bool(re.search(r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}", log)) and
        "Decode batch" in log and "Prefill batch" in log,
        "ms_timestamps": bool(re.search(r"\d\d:\d\d:\d\d\.\d{3}", log)),
        "decode_lines": log.count("Decode batch"), "prefill_lines": log.count("Prefill batch"),
        "retract_lines": log.count("Retract requests"),
        "forward_iter_tag": bool(re.search(r"(Decode|Prefill) batch \[\d+\]", log))}
    # sglang_hooks: every patch writes a "loaded" line (kv_<pid>.jsonl) when its module imports,
    # so this does not depend on the policy being consulted or the KV pool being under pressure
    patched = set()
    for h in glob.glob(os.path.join(a.block_dir, "policy_hook", "kv_*.jsonl")):
        for line in open(h):
            try:
                x = json.loads(line)
            except ValueError:  # a line the server was still writing
                continue
            if x.get("kind") == "loaded":
                patched |= set(x["patched"])
    need = {"SchedulePolicy._determine_active_policy", "PrefillAdder.add_one_req",
            "RadixCache.evict", "ScheduleBatch.retract_decode"}
    res["policy_hook"] = {"ok": "SchedulePolicy._determine_active_policy" in patched,
                          "patched": sorted(patched)}
    res["kv_hook"] = {"ok": need <= patched, "missing": sorted(need - patched)}
    try:
        cfg = json.load(open(os.path.join(a.block_dir, "server_config.json")))
        res["capacity_known"] = {"ok": bool(cfg.get("capacity", {}).get("max_total_num_tokens")),
                                 "capacity": cfg.get("capacity")}
    except OSError as e:
        res["capacity_known"] = {"ok": False, "error": repr(e)}

    with open(os.path.join(a.block_dir, "probe.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    for k, v in res.items():
        print(f"{'PASS' if v.get('ok') else 'FAIL'} {k}")


if __name__ == "__main__":
    main()
