#!/usr/bin/env python3
"""Does a request seed give the same sample on a normal (non-deterministic) SGLang server?

Michelle, 2026-12-14: "Can we make the same seed work on SGLang without deterministic mode?" SGLang 0.5.10 uses
request seeds only under --enable-deterministic-inference, which also turns on batch-invariant kernels (the
1.5-1.7x slowdown). sglang_hooks/sitecustomize.py MW_SGL_SEEDED_SAMPLING=1 (plan flag mw-seeded-sampling) builds the
seeds on a normal server; with --sampling-backend pytorch the top-k/top-p sampler then uses them.

Prompts are real calls from the full optimized run (job 64557587, shard 0; request bodies as recorded: messages,
tools, temperature 0.7, top-5 logprobs, max_tokens 1024, the crn seed). `extract` picks them (rules below); `run`
starts one server per config, one after another, on the same GPU, and per config:
  batch    flush, the 64 test prompts at once
  solo     flush, the first 16 test prompts one at a time (batch of 1)
  mixed    flush, the 64 test prompts shuffled among 64 filler prompts from another step, all at once
  cached   no flush, the 64 test prompts at once again (prefixes now cached: different cached lengths)
  seed1    flush, the 64 test prompts at once with seed + 1
  timing   flush, 256 consecutive real calls of one step in their recorded arrival order, all at once:
           wall time, prompt/cached/output tokens
Configs (all: triton, chunked prefill 4096, cuda-graph-max-bs 64, lpm, mem-fraction 0.85, MW_SGL_NO_OUTPUT_INSERT=1,
the full runs' settings without HiCache):
  det           --enable-deterministic-inference (reference: what the runs so far used)
  seeded        normal + --sampling-backend pytorch + mw-seeded-sampling (the candidate)
  pytorch       normal + --sampling-backend pytorch, no seeds (prices the sampler alone)
  stock         normal, default flashinfer sampler (seed ignored)
Pass for `seeded`: batch/solo/mixed/cached answers mostly identical (near-ties may flip), seed1 mostly different,
and timing close to `stock`/`pytorch`, well below `det`. The analysis (`report`) also compares seeded with det
answer for answer (same Gumbel noise, slightly different logits).

Selection rules (extract): records of shard 0 with kind call, status 200, memo leader or none (distinct request
bodies). test = 64 bodies at step 12 with the lowest memo/sha keys; filler = 64 at step 9 the same way; timing =
the first 256 at step 14 by recorded arrival (m_in).

  python seed_test.py extract --calls '<run>/s0/sys/calls/allsys.r0.*.jsonl' --out prompts.json
  python seed_test.py run --prompts prompts.json --out <dir> [--configs det,seeded,pytorch,stock] [--stub]
  python seed_test.py report --out <dir>
"""
import argparse
import glob
import hashlib
import json
import os
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE = {"attention-backend": "triton", "mem-fraction-static": 0.85, "context-length": 65536,
        "chunked-prefill-size": 4096, "cuda-graph-max-bs": 64, "tool-call-parser": "qwen25", "random-seed": 0,
        "schedule-policy": "lpm", "enable-metrics": True, "enable-cache-report": True}
CONFIGS = {
    "det": {"enable-deterministic-inference": True},
    "seeded": {"sampling-backend": "pytorch", "mw-seeded-sampling": True},
    "pytorch": {"sampling-backend": "pytorch"},
    "stock": {},
}
N_TEST, N_SOLO, N_FILL, N_TIME = 64, 16, 64, 256


def key(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def extract(a):
    by_step = {}
    for f in sorted(glob.glob(a.calls)):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("kind") != "call" or r.get("status") != 200 or r.get("memo") not in (None, "leader"):
                    continue
                body = {k: v for k, v in r["request"].items() if k != "rid"}
                by_step.setdefault(r["step"], []).append(
                    {"src_rid": r["rid"], "branch": r["branch"], "agent": r["agent"], "step": r["step"],
                     "call": r["call"], "m_in": r["m_in"], "key": key(body), "body": body})
    def lowest(step, n):
        seen, out = set(), []
        for x in sorted(by_step[step], key=lambda x: x["key"]):
            if x["key"] not in seen:
                seen.add(x["key"])
                out.append(x)
        return out[:n]
    out = {"source": a.calls, "rules": __doc__.split("Selection rules (extract): ")[1].split("\n\n")[0],
           "test": lowest(12, N_TEST), "filler": lowest(9, N_FILL),
           "timing": sorted(by_step[14], key=lambda x: x["m_in"])[:N_TIME]}
    json.dump(out, open(a.out, "w"))
    print(a.out, {k: len(v) for k, v in out.items() if isinstance(v, list)})


def http(method, url, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:  # noqa: BLE001
        return None, repr(e).encode()


def start_server(name, flags, out, port, stub):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    flags = {**BASE, **flags}
    env = dict(os.environ)
    env.update({"MW_SGL_HOOK_DIR": os.path.join(d, "hook"), "MW_SGL_NO_OUTPUT_INSERT": "1",
                "PYTHONPATH": os.path.join(HERE, "sglang_hooks") + (":" + env["PYTHONPATH"]
                                                                     if env.get("PYTHONPATH") else "")})
    if flags.pop("mw-seeded-sampling", False):
        env["MW_SGL_SEEDED_SAMPLING"] = "1"
    if os.environ.get("MW_HF_HUB_CACHE"):
        env["HF_HUB_CACHE"] = os.environ["MW_HF_HUB_CACHE"]
    if stub:
        cmd = [sys.executable, os.path.join(HERE, "stub_server.py"), "--port", str(port)]
    else:
        cmd = [os.environ.get("MW_SGL_ENV", sys.prefix) + "/bin/python", "-m", "sglang.launch_server",
               "--model-path", MODEL, "--host", "127.0.0.1", "--port", str(port)]
        for k, v in flags.items():
            if v is False or v is None:
                continue
            cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    json.dump({"cmd": cmd, "env": {k: env[k] for k in env if k.startswith(("MW_", "HF_", "PYTHONPATH"))}},
              open(os.path.join(d, "server_cmd.json"), "w"), indent=1)
    log = open(os.path.join(d, "server.log"), "w")
    t = time.monotonic()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"{name}: server exited {p.returncode}; see {d}/server.log")
        st, _ = http("GET", url + "/health", timeout=5)
        if st == 200:
            break
        if time.monotonic() - t > 1200:
            raise RuntimeError(f"{name}: server not ready after 1200 s")
        time.sleep(2)
    return p, url, time.monotonic() - t


def stop(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass


def flush(url):
    for _ in range(120):
        st, _ = http("POST", url + "/flush_cache", timeout=30)
        if st == 200:
            return True
        time.sleep(1)
    return False


def send(url, items, phase, conc, seed_add=0):
    """items: [(tag, body)]; returns records in item order."""
    def one(i_tb):
        i, (tag, body) = i_tb
        b = dict(body)
        b["seed"] = body["seed"] + seed_add
        b["rid"] = f"{phase}.{i}.{tag}"
        t0 = time.monotonic()
        st, out = http("POST", url + "/v1/chat/completions", b)
        t1 = time.monotonic()
        try:
            resp = json.loads(out)
        except ValueError:
            resp = {"raw": out.decode(errors="replace")[:2000]}
        return {"phase": phase, "i": i, "tag": tag, "seed": b["seed"], "rid": b["rid"], "status": st,
                "t_send": t0, "t_recv": t1, "response": resp}
    with ThreadPoolExecutor(max_workers=conc) as ex:
        return list(ex.map(one, enumerate(items)))


def run(a):
    P = json.load(open(a.prompts))
    os.makedirs(a.out, exist_ok=True)
    meta = {"prompts": os.path.abspath(a.prompts), "configs": {}, "host": os.uname().nodename,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "git_rev": os.environ.get("GIT_REV"),
            "base_flags": BASE, "stub": a.stub, "doc": __doc__}
    test = [(x["key"][:12], x["body"]) for x in P["test"]]
    fill = [(x["key"][:12], x["body"]) for x in P["filler"]]
    timing = [(x["key"][:12], x["body"]) for x in P["timing"]]
    mixed = [("T", i, t) for i, t in enumerate(test)] + [("F", i, f) for i, f in enumerate(fill)]
    random.Random(0).shuffle(mixed)
    for name in a.configs.split(","):
        p, url, ready_s = start_server(name, CONFIGS[name], a.out, a.port, a.stub)
        d = os.path.join(a.out, name)
        meta["configs"][name] = {"flags": {**BASE, **CONFIGS[name]}, "ready_s": ready_s, "phases": {}}
        try:
            send(url, test[:4], "warm", 4)  # compile/JIT before anything is timed
            for phase, items, conc, do_flush, seed_add in (
                    ("batch", test, len(test), True, 0),
                    ("solo", test[:N_SOLO], 1, True, 0),
                    ("mixed", [(f"{k}{i}.{t[0]}", t[1]) for k, i, t in mixed], len(mixed), True, 0),
                    ("cached", test, len(test), False, 0),
                    ("seed1", test, len(test), True, 1),
                    ("timing", timing, len(timing), True, 0)):
                if do_flush:
                    flush(url)
                t = time.monotonic()
                recs = send(url, items, phase, conc, seed_add)
                wall = time.monotonic() - t
                with open(os.path.join(d, f"{phase}.jsonl"), "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
                u = [r["response"].get("usage") or {} for r in recs if isinstance(r["response"], dict)]
                meta["configs"][name]["phases"][phase] = {
                    "n": len(recs), "wall_s": wall, "non_200": sum(r["status"] != 200 for r in recs),
                    "prompt_tok": sum(x.get("prompt_tokens") or 0 for x in u),
                    "cached_tok": sum((x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for x in u),
                    "output_tok": sum(x.get("completion_tokens") or 0 for x in u)}
                print(name, phase, json.dumps(meta["configs"][name]["phases"][phase]), flush=True)
        finally:
            stop(p)
        json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
        time.sleep(10)  # let the GPU memory go before the next server
    report(a)


def answer(r):
    """What the agent receives: text plus tool calls (name, arguments); tool-call ids are random in SGLang."""
    try:
        m = r["response"]["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return None
    tc = [(t["function"]["name"], t["function"]["arguments"]) for t in (m.get("tool_calls") or [])]
    return json.dumps([m.get("content"), tc])


def tokens(r):
    try:
        return [t["token"] for t in r["response"]["choices"][0]["logprobs"]["content"]]
    except (KeyError, IndexError, TypeError):
        return None


def load(d, phase):
    f = os.path.join(d, f"{phase}.jsonl")
    if not os.path.exists(f):
        return {}
    out = {}
    for line in open(f):
        r = json.loads(line)
        tag = r["tag"]
        if phase == "mixed":
            if not tag.startswith("T"):
                continue
            tag = tag.split(".", 1)[1]
        out[tag] = r
    return out


def cmp(x, y):
    common = [k for k in x if k in y and x[k]["status"] == 200 and y[k]["status"] == 200]
    same = sum(answer(x[k]) == answer(y[k]) for k in common)
    div = []
    for k in common:
        a, b = tokens(x[k]), tokens(y[k])
        if a is not None and b is not None and a != b:
            n = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b)))
            div.append(n)
    return {"n": len(common), "same_answer_pct": round(100 * same / len(common), 1) if common else None,
            "first_diff_token_median": sorted(div)[len(div) // 2] if div else None}


def report(a):
    meta = json.load(open(os.path.join(a.out, "meta.json")))
    rep = {"configs": {}, "cross": {}}
    ph = {}
    for name in meta["configs"]:
        d = os.path.join(a.out, name)
        ph[name] = {p: load(d, p) for p in ("batch", "solo", "mixed", "cached", "seed1", "timing")}
        r = {f"batch_vs_{p}": cmp(ph[name]["batch"], ph[name][p]) for p in ("solo", "mixed", "cached", "seed1")}
        t = meta["configs"][name]["phases"].get("timing", {})
        r["timing"] = {**t, "out_tok_per_s": round(t["output_tok"] / t["wall_s"], 1) if t.get("wall_s") else None}
        r["ready_s"] = round(meta["configs"][name]["ready_s"], 1)
        patched, seeded_n = set(), 0  # the hook's own log: did the seed patch load and run?
        for f in glob.glob(os.path.join(d, "hook", "kv_*.jsonl")):
            for line in open(f):
                x = json.loads(line)
                if x.get("kind") == "loaded":
                    patched.update(x.get("patched") or [])
                elif x.get("kind") == "seeded_sampling":
                    seeded_n = max(seeded_n, x.get("n", 0))
        r["hook"] = {"seed_patch_loaded": any("seeded sampling" in p for p in patched),
                     "seeded_batches_logged": seeded_n}
        rep["configs"][name] = r
    names = list(ph)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            rep["cross"][f"{x}_vs_{y}_batch"] = cmp(ph[x]["batch"], ph[y]["batch"])
            rep["cross"][f"{x}_vs_{y}_timing"] = cmp(ph[x]["timing"], ph[y]["timing"])
    json.dump(rep, open(os.path.join(a.out, "report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("--calls", required=True)
    e.add_argument("--out", required=True)
    r = sp.add_parser("run")
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--configs", default="det,seeded,pytorch,stock")
    r.add_argument("--port", type=int, default=30500)
    r.add_argument("--stub", action="store_true")
    p = sp.add_parser("report")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"extract": extract, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
