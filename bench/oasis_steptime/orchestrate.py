"""Runs one pilot plan on a GPU node: server blocks, worlds, arms, flushes, CPU telemetry.

A plan (written by make_plans.py) is a list of blocks. A block is one SGLang server launch
(flags = plan defaults + block overrides) with one proxy in front of it, and a list of items:
  warmup     build world W, run its warm-up steps, snapshot at t* (reused if it exists)
  arm        run branches of world W from its snapshot (or a stock world), laid out as
             sequential (one after another), concurrent (all at once) or staggered (branch j
             starts once branch j-1 has finished `stagger_steps` LLM steps); flush the prefix
             cache "before" the arm, before "each" branch, or "none" (keep what the previous
             item left, e.g. the warm-up's KV); `rewarm: true` restores the snapshot's KV before
             the arm (before each branch when flush is "each") by prefilling the warm-up's
             last-step prompts again (2026-11-16, docs/branch_overlap.md: the "warm every branch
             from the snapshot's KV" idea); its cost is recorded in phases.jsonl and lies
             outside the arm's step walls. "each" applies to the sequential layout only
  calibrate  calibrate.py through the proxy (X5, R4.5)
  replay     replay_requests.py: logprob-overhead side arm (R5.5)
  probe      probe.py: checks the SGLang features the pilot relies on
Writes under --out: plan.json, run_meta.json, phases.jsonl (one line per item: times, flush
results, exit codes), cpu.jsonl (per-process CPU every second), and one directory per block
with the server log and config, the proxy's call records and metrics, the server's
per-request export and every client's records.

Usage: python orchestrate.py --plan plans/X.json --out outputs/pilot/<job> [--stub] [--dry-run]
"""
import argparse
import collections
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
TICK = os.sysconf("SC_CLK_TCK")


def mono():
    return time.monotonic()


def http(method, url, body=None, timeout=10):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


def branch_steps(item, plan):
    if item["do"] == "warmup":
        return plan["worlds"][item["world"]].get("warmup_steps", plan["warmup_steps"])
    if item["do"] == "arm":
        return len(item["branches"]) * item.get("steps", plan["steps"])
    if item["do"] == "rounds":
        return len(item["branches"]) * rounds_max_steps(item, plan)
    if item["do"] == "adaptive":
        return len(item["branches"]) * item.get("steps", plan["steps"])
    return 0


def rounds_max_steps(item, plan):
    """LLM steps after the fork that a rounds item runs each branch to; MW_ROUNDS_MAX_STEPS
    overrides it (extend a run on resume without editing the plan)."""
    env = os.environ.get("MW_ROUNDS_MAX_STEPS")
    return int(env) if env else int(item.get("max_steps", plan["steps"]))


def node_tz():
    """IANA name of this node's time zone, or None."""
    if os.environ.get("TZ"):
        return os.environ["TZ"].lstrip(":")
    try:
        return os.path.realpath("/etc/localtime").split("zoneinfo/", 1)[1]
    except (OSError, IndexError):
        return None


class CpuSampler(threading.Thread):
    """Per-process CPU time, RSS and current core for every descendant of this process,
    labelled by the role of the top-level child it descends from (X3)."""

    def __init__(self, path, roles):
        super().__init__(daemon=True)
        self.f, self.roles, self.stop = open(path, "a"), roles, threading.Event()

    def run(self):
        while not self.stop.wait(1.0):
            procs = {}
            for d in os.listdir("/proc"):
                if not d.isdigit():
                    continue
                try:
                    with open(f"/proc/{d}/stat") as f:
                        raw = f.read()
                except OSError:
                    continue
                comm = raw[raw.index("(") + 1:raw.rindex(")")]
                fld = raw[raw.rindex(")") + 2:].split()
                procs[int(d)] = (int(fld[1]), comm, int(fld[11]), int(fld[12]),
                                 int(fld[21]), int(fld[36]))
            me, now = os.getpid(), mono()

            def role(pid):
                seen = 0
                while pid in procs and seen < 64:
                    if pid in self.roles:
                        return self.roles[pid]
                    if procs[pid][0] == me or pid == me:
                        return "orchestrator" if pid == me else None
                    pid, seen = procs[pid][0], seen + 1
                return None
            for pid, (ppid, comm, ut, st, rss, cpu) in procs.items():
                r = role(pid)
                if r is None and pid != me:
                    continue
                self.f.write(json.dumps({"m": round(now, 3), "pid": pid, "ppid": ppid,
                                         "comm": comm, "role": r or "orchestrator",
                                         "utime_s": ut / TICK, "stime_s": st / TICK,
                                         "rss_mb": round(rss * 4096 / 2**20, 1),
                                         "cpu": cpu}) + "\n")
            self.f.flush()


def expand(x):
    """$VARS in plan strings (paths that differ between the VM and Cannon)."""
    if isinstance(x, str):
        return os.path.expandvars(x)
    if isinstance(x, list):
        return [expand(v) for v in x]
    if isinstance(x, dict):
        return {k: expand(v) for k, v in x.items()}
    return x


class Runner:
    def __init__(self, a):
        self.a = a
        with open(a.plan) as f:
            self.plan = expand(json.load(f))
        self.out = os.path.abspath(a.out)
        self.roles = {}
        self.spbs = None  # measured seconds per branch-step
        self.t0 = mono()
        self.server_info = {}
        self.cur_block = None  # the block run_item is in (prefetch hints follow its server flags)

    # ---- setup ----
    def cpus(self):
        allowed = sorted(os.sched_getaffinity(0))
        c = self.plan.get("cpu", {"server": 2, "proxy": 1})
        ns, np_ = c.get("server", 2), c.get("proxy", 1)
        if len(allowed) < ns + np_ + 1:
            return {"allowed": allowed, "server": allowed, "proxy": allowed, "clients": allowed,
                    "note": "too few cores to pin; all processes share them"}
        return {"allowed": allowed, "server": allowed[:ns], "proxy": allowed[ns:ns + np_],
                "clients": allowed[ns + np_:]}

    def spawn(self, cmd, log, role, cpus, env=None, cwd=None):
        e = dict(os.environ, **(env or {}))
        fh = open(log, "a")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=e, cwd=cwd,
                             preexec_fn=lambda: os.sched_setaffinity(0, set(cpus)),
                             start_new_session=True)
        self.roles[p.pid] = role
        return p

    @staticmethod
    def kill(p):
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(30)
                except Exception:  # noqa: BLE001
                    pass

    def port(self, key, default):
        """Plan port plus a per-job offset: jobs that share a node (two gpu_test jobs, each on its
        own MIG slice) would otherwise both use 30000/30010, and the second server, failing to
        bind, leaves its proxy talking to the first job's server (jobs 63159376/63159396,
        2026-11-23). Offset = MW_PORT_OFFSET, else 20 * (SLURM_JOB_ID mod 1000), else 0."""
        off = os.environ.get("MW_PORT_OFFSET")
        if off is None:
            jid = os.environ.get("SLURM_JOB_ID", "")
            off = 20 * (int(jid) % 1000) if jid.isdigit() else 0
        return int(self.plan.get(key, default)) + int(off)

    @staticmethod
    def alive(proc, what):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{what} exited with {proc.returncode}")

    @staticmethod
    def wait_port_free(port, timeout_s=180):
        """The previous block's server can hold its port (and GPU memory) for a while after
        SIGTERM; starting the next one too early fails it. Returns the seconds waited."""
        t = mono()
        while True:
            with socket.socket() as sk:
                try:
                    sk.bind(("127.0.0.1", port))
                    return round(mono() - t, 1)
                except OSError:
                    if mono() - t > timeout_s:
                        raise RuntimeError(f"port {port} still in use after {timeout_s} s")
            time.sleep(1)

    # ---- server and proxy per block ----
    def server_flags(self, block):
        flags = dict(self.plan["server"])
        flags.update(block.get("server", {}))
        frac = flags.pop("max_total_tokens_frac", None)
        if frac is not None:
            base = self.server_info.get("max_total_num_tokens")
            if base is None:
                raise RuntimeError("max_total_tokens_frac needs an earlier block's server info")
            flags["max-total-tokens"] = int(base * frac)
        return flags

    @staticmethod
    def harness_flags(flags):
        """Split the harness's own `mw-*` pseudo-flags off the SGLang flags. `mw-prefetch` =
        queue|hints|both|observe (true = both) turns on sglang_hooks/mw_prefetch.py through
        MW_SGL_PREFETCH; `mw-pf-<name>=v` sets MW_PF_<NAME>. `mw-evict=schedule` (true = schedule)
        sets MW_SGL_EVICT, schedule-aware eviction; `mw-ev-<name>=v` sets MW_EV_<NAME>
        (docs/kv_host_prefetch.md)."""
        flags = dict(flags)
        env = {}
        for k in [k for k in flags if k.startswith("mw-")]:
            v = flags.pop(k)
            if v is False or v is None:
                continue
            if k == "mw-prefetch":
                env["MW_SGL_PREFETCH"] = "both" if v is True else str(v)
            elif k == "mw-evict":
                env["MW_SGL_EVICT"] = "schedule" if v is True else str(v)
            elif k == "mw-load-wait-forward":  # HiCache load-back waits for the forward stream (review 2026-11-27)
                env["MW_SGL_LOAD_WAIT_FORWARD"] = "1"
            elif k == "mw-seeded-sampling":  # request seeds without deterministic mode (sitecustomize.py)
                env["MW_SGL_SEEDED_SAMPLING"] = "1"
            elif k.startswith("mw-ev-"):
                env["MW_EV_" + k[len("mw-ev-"):].replace("-", "_").upper()] = str(v)
            elif k.startswith("mw-pf-"):
                env["MW_PF_" + k[len("mw-pf-"):].replace("-", "_").upper()] = str(v)
            else:
                raise RuntimeError(f"unknown harness flag --{k}")
        return flags, env

    def prefetch_hints_on(self):
        """Clients send next-step schedules when the current block's prefetcher takes hints or
        its eviction is schedule-aware (both read the same hints)."""
        if not self.cur_block:
            return False
        flags = {**self.plan["server"], **self.cur_block.get("server", {})}
        v, ev = flags.get("mw-prefetch"), flags.get("mw-evict")
        return v is True or v in ("hints", "both") or ev is True or ev in ("schedule", "belady")

    def start_server(self, block, bdir, cpus):
        port = self.port("port", 30000)
        flags, mw_env = self.harness_flags(self.server_flags(block))
        export = os.path.join(bdir, "server_requests")
        if self.a.stub:
            cmd = [sys.executable, os.path.join(HERE, "stub_server.py"), "--port", str(port),
                   "--export-dir", export]
            env = {}
        else:
            cmd = [self.plan["server_python"], "-m", "sglang.launch_server",
                   "--model-path", self.plan["model"], "--host", "127.0.0.1", "--port", str(port),
                   "--export-metrics-to-file", "--export-metrics-to-file-dir", export]
            for k, v in flags.items():
                if v is False or v is None:
                    continue
                cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
            env = {"SGLANG_LOG_MS": "1", "SGLANG_LOG_FORWARD_ITERS": "1",
                   "MW_SGL_HOOK_DIR": os.path.join(bdir, "policy_hook"),
                   **({"HF_HUB_CACHE": os.environ["MW_HF_HUB_CACHE"]}  # pack_stage.sh
                      if os.environ.get("MW_HF_HUB_CACHE") else {}),
                   "PYTHONPATH": os.path.join(HERE, "sglang_hooks") +
                   (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
                   **mw_env}
        os.makedirs(export, exist_ok=True)
        port_wait_s = self.wait_port_free(port)
        t = mono()
        p = self.spawn(cmd, os.path.join(bdir, "sglang.log"), "server", cpus, env=env)
        base = f"http://127.0.0.1:{port}"
        while True:
            if p.poll() is not None:
                raise RuntimeError(f"server exited with {p.returncode}; see {bdir}/sglang.log")
            if http("GET", base + "/health", timeout=5)[0] == 200:
                time.sleep(5)  # a server that lost the bind race exits soon after; see port()
                if p.poll() is not None:
                    raise RuntimeError(f"server exited with {p.returncode} after another process "
                                       f"answered on port {port}; see {bdir}/sglang.log")
                break
            if mono() - t > self.plan.get("server_start_timeout_s", 1800):
                raise RuntimeError("server did not come up")
            time.sleep(2)
        info = {"startup_s": round(mono() - t, 1), "port_wait_s": port_wait_s, "cmd": cmd, "env": env, "flags": flags}
        for path in ("/get_server_info", "/server_info", "/get_model_info", "/model_info"):
            st, body = http("GET", base + path)
            if st == 200:
                try:
                    info[path.strip("/")] = json.loads(body)
                except ValueError:
                    info[path.strip("/")] = body
        si = info.get("get_server_info") or info.get("server_info") or {}
        for k in ("max_total_num_tokens", "max_running_requests"):
            v = si.get(k)
            if v is None and isinstance(si.get("internal_states"), list) and si["internal_states"]:
                v = si["internal_states"][0].get(k)
            if v is not None:
                self.server_info[k] = v
        info["capacity"] = dict(self.server_info)
        with open(os.path.join(bdir, "server_config.json"), "w") as f:
            json.dump(info, f, indent=1, default=str)
        return p, base

    def start_proxy(self, block, bdir, upstream, cpus):
        port = self.port("proxy_port", 30010)
        self.wait_port_free(port)
        cmd = [self.plan.get("proxy_python", sys.executable), os.path.join(HERE, "proxy.py"),
               "--upstream", upstream, "--port", str(port), "--out", bdir,
               "--priority", block.get("proxy_priority", "none")]
        p = self.spawn(cmd, os.path.join(bdir, "proxy.log"), "proxy", cpus)
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            if http("GET", base + "/health")[0] == 200 and p.poll() is None:
                return p, base
            time.sleep(0.2)
        raise RuntimeError("proxy did not come up")

    def flush(self, server, deadline_s=120):
        """Flush the prefix cache once the server is idle; SGLang returns 400 while requests
        run (http_server.py:718). Returns every attempt's status."""
        attempts, t = [], mono()
        while mono() - t < deadline_s:
            st, body = http("POST", server + "/flush_cache", timeout=30)
            attempts.append({"m": round(mono(), 3), "status": st, "body": body[:200]})
            if st == 200:
                break
            time.sleep(1)
        return {"ok": bool(attempts) and attempts[-1]["status"] == 200, "attempts": attempts}

    def rewarm(self, server, world, threads=8):
        """Put the snapshot's KV back: replay the warm-up's last LLM step (every agent's prompt,
        as the proxy recorded it) with max_tokens 2, so the prompt is inserted into the radix
        cache after its prefill even when finished-request insertion is off
        (MW_SGL_NO_OUTPUT_INSERT). A branch's first-step prompt extends that prompt, so it hits."""
        import concurrent.futures as cf
        import glob
        import gzip
        files = sorted(glob.glob(os.path.join(self.out, "*", "calls", f"warmup.{world}.jsonl*")))
        rows = []
        for f in files:
            op = gzip.open if f.endswith(".gz") else open
            with op(f, "rt") as fh:
                for line in fh:
                    if line.strip():
                        r = json.loads(line)
                        if r.get("kind") == "call" and r.get("status") == 200 and r.get("step") is not None:
                            rows.append(r)
        if not rows:
            return {"ok": False, "error": f"no warm-up calls for world {world} under {self.out}"}
        last = max(r["step"] for r in rows)
        reqs = []
        for r in rows:
            if r["step"] != last:
                continue
            req = {k: v for k, v in r["request"].items() if k not in ("logprobs", "top_logprobs", "rid", "priority")}
            req["max_tokens"] = 2
            req["stream"] = False
            reqs.append(req)
        t = mono()

        def post(req):
            st, body = http("POST", server + "/v1/chat/completions", req, timeout=600)
            u = {}
            if st == 200:
                try:
                    u = json.loads(body).get("usage") or {}
                except ValueError:
                    pass
            return st, u.get("prompt_tokens") or 0, ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

        with cf.ThreadPoolExecutor(threads) as ex:
            res = list(ex.map(post, reqs))
        return {"ok": bool(res) and all(st == 200 for st, _, _ in res), "n": len(reqs), "step": last,
                "prompt_tokens": sum(p for _, p, _ in res), "cached_tokens": sum(c for _, _, c in res),
                "s": round(mono() - t, 2), "statuses": dict(collections.Counter(st for st, _, _ in res))}

    # ---- items ----
    def client_cmd(self, item, world, sim, branch, mode, bdir, proxy):
        w = self.plan["worlds"][world]
        c = dict(self.plan.get("client", {}))
        c.update(w.get("client", {}))
        c.update(item.get("client", {}))
        cmd = [self.plan.get("client_python", sys.executable),
               os.path.join(HERE, "run_sim.py"), "--mode", mode,
               "--profiles", w.get("profiles", self.plan["profiles"]), "--n-agents", str(w["n_agents"]),
               "--url", proxy, "--model", self.plan["model"], "--sim", sim,
               "--arm", item.get("name", item["do"]), "--repeat", str(item.get("repeat", 0)),
               "--branch", branch, "--world-seed", str(w.get("seed", 7)), "--out", bdir]
        if mode == "warmup":
            cmd += ["--steps", str(w.get("warmup_steps", self.plan["warmup_steps"])),
                    "--snapshot", self.snap_dir(world)]
        else:
            spec = self.plan["branches"][branch]
            cmd += ["--steps", str(item.get("steps", self.plan["steps"])),
                    "--seed-agent", str(spec["seed_agent"])]
            if spec.get("rng_key"):  # shared key = common random numbers across branches
                cmd += ["--rng-key", spec["rng_key"]]
            if mode == "branch":
                cmd += ["--snapshot", self.snap_dir(world)]
        if mode != "warmup" and self.prefetch_hints_on() and "prefetch-hints" not in c:
            cmd.append("--prefetch-hints")
        if os.environ.get("MW_LOCAL_DIR"):  # job.sh: node-local disk for the sim DBs
            cmd += ["--local-dir", os.path.join(os.environ["MW_LOCAL_DIR"], os.path.basename(bdir))]
        for k, v in c.items():
            if v is True:
                cmd.append(f"--{k}")
            elif isinstance(v, (list, dict)):  # e.g. seed-text as a list of posts
                cmd += [f"--{k}", json.dumps(v)]
            elif v not in (False, None):
                cmd += [f"--{k}", str(v)]
        return cmd

    def snap_dir(self, world):
        return os.path.join(self.out, "worlds", world, "snap")

    def run_clients(self, item, bdir, proxy, server, cpus):
        layout = item.get("layout", "sequential")
        flush = item.get("flush", "before")
        mode = "stock" if item.get("stock") else "branch"
        sims = [(f"{item['name']}.r{item.get('repeat', 0)}.{b}", b) for b in item["branches"]]
        flushes, rewarms, codes, gate_wait = [], [], {}, None
        if flush == "before":
            flushes.append(self.flush(server))
        if item.get("rewarm") and not (layout == "sequential" and flush == "each"):
            rewarms.append(self.rewarm(server, item["world"]))

        def start(sim, b, gate=None):
            cmd = self.client_cmd(item, item["world"], sim, b, mode, bdir, proxy)
            if gate:
                cmd += ["--start-gate", gate]
            return self.spawn(cmd, os.path.join(bdir, "clients", f"{sim}.log"),
                              f"client:{sim}", cpus["clients"], cwd=bdir)
        os.makedirs(os.path.join(bdir, "clients"), exist_ok=True)
        if layout == "sequential":
            for sim, b in sims:
                if flush == "each":
                    flushes.append(self.flush(server))
                    if item.get("rewarm"):
                        rewarms.append(self.rewarm(server, item["world"]))
                p = start(sim, b)
                codes[sim] = p.wait()
        else:
            procs = []
            gate = None
            if layout == "concurrent":
                gate = os.path.join(bdir, "gates", f"{item['name']}.r{item.get('repeat', 0)}")
                shutil.rmtree(gate, ignore_errors=True)
                os.makedirs(gate)
            for i, (sim, b) in enumerate(sims):
                if layout == "staggered" and i:
                    prev = os.path.join(bdir, "steps", f"{sims[i - 1][0]}.jsonl")
                    need = 1 + item.get("stagger_steps", 1)  # intervention step + LLM steps
                    while not (os.path.exists(prev) and sum(1 for _ in open(prev)) >= need):
                        if procs[-1][1].poll() is not None:
                            break
                        time.sleep(0.5)
                procs.append((sim, start(sim, b, gate)))
            if gate:
                t = mono()
                while not all(os.path.exists(os.path.join(gate, f"{sim}.ready")) for sim, _ in procs):
                    if any(p.poll() is not None for _, p in procs) or mono() - t > 1800:
                        break
                    time.sleep(0.05)
                open(os.path.join(gate, "go"), "w").close()
                gate_wait = round(mono() - t, 2)
            for sim, p in procs:
                codes[sim] = p.wait()
        return {"sims": [s for s, _ in sims], "flushes": flushes, "rewarms": rewarms, "exit_codes": codes,
                "gate_wait_s": gate_wait,
                "ok": all(c == 0 for c in codes.values()) and all(f["ok"] for f in flushes)
                and all(w["ok"] for w in rewarms)}

    def run_rounds(self, item, block, bdir, proxy, server, cpus):
        """Resumable branches run round-robin in segments of `round_steps` LLM steps, each sim
        checkpointed after every step (run_sim --checkpoint-dir, <block>/ckpt/<sim>/s<step>).
        Every branch advances a segment per round, so all branches' early steps come first. A
        segment starts from the sim's latest checkpoint, so rerunning the plan with the same
        --out resumes a stopped or killed job (a step cut off mid-way is run again); raising
        max_steps (or MW_ROUNDS_MAX_STEPS) extends it. <out>/STOP stops after the running
        segment. Flushes the cache before each segment; with item["flush"] == "first", only before
        the first one, so later branches find what earlier ones left in the cache."""
        rep = item.get("repeat", 0)
        if item.get("flush", "each") not in ("each", "first"):
            raise ValueError(f"rounds flush: {item['flush']}")
        k = int(item.get("round_steps", 10))
        max_steps = rounds_max_steps(item, self.plan)
        with open(os.path.join(self.snap_dir(item["world"]), "snapshot.json")) as f:
            fork = json.load(f)["next_step"]
        last = fork + max_steps  # the fork step is `fork`, its LLM steps fork+1 .. fork+max_steps
        os.makedirs(os.path.join(bdir, "clients"), exist_ok=True)
        segs, stop = [], None
        while stop is None:
            progressed = False
            for b in item["branches"]:
                sim = f"{item['name']}.r{rep}.{b}"
                ck = os.path.join(bdir, "ckpt", sim)
                lp = os.path.join(ck, "latest.json")
                done = json.load(open(lp))["step"] if os.path.exists(lp) else None
                if done is not None and done >= last:
                    continue
                if os.path.exists(os.path.join(self.out, "STOP")):
                    stop = "STOP file"
                    break
                n = min(k, last - (fork if done is None else done))
                if self.spbs is not None and self.a.deadline_s is not None:
                    left = self.a.deadline_s - (mono() - self.t0) - self.plan.get("deadline_margin_s", 900)
                    if n * self.spbs > left:
                        stop = "deadline"
                        break
                mode = "branch" if done is None else "continue"
                cmd = self.client_cmd({**item, "steps": n}, item["world"], sim, b, mode, bdir, proxy)
                if mode == "continue":
                    cmd += ["--snapshot", os.path.join(ck, f"s{done}")]
                cmd += ["--checkpoint-dir", ck]
                rec = {"block": block["id"], "do": "arm", "name": item["name"], "rounds": True,
                       "item": {"repeat": rep}, "sims": [sim], "mode": mode,
                       "from_step": fork if done is None else done + 1, "steps": n,
                       "m_start": mono(), "wall_start": time.time(),
                       "flushes": [self.flush(server)] if item.get("flush", "each") == "each" or not segs else []}
                t = mono()
                p = self.spawn(cmd, os.path.join(bdir, "clients", f"{sim}.log"),
                               f"client:{sim}", cpus["clients"], cwd=bdir)
                rec["exit_codes"] = {sim: p.wait()}
                rec.update(ok=rec["exit_codes"][sim] == 0 and all(f["ok"] for f in rec["flushes"]),
                           m_end=mono(), wall_end=time.time())
                if rec["ok"]:
                    sps = (mono() - t) / max(n, 1)
                    self.spbs = sps if self.spbs is None else max(self.spbs, sps)
                self.phases.write(json.dumps(rec, default=str) + "\n")
                self.phases.flush()
                print(f"[orchestrate] {block['id']}/{sim} {mode} {rec['from_step']}+{n}: "
                      f"ok={rec['ok']} {round(rec['m_end'] - rec['m_start'], 1)} s", flush=True)
                segs.append({"sim": sim, "ok": rec["ok"], "from_step": rec["from_step"], "steps": n})
                progressed = progressed or rec["ok"]
            else:
                if not progressed:
                    stop = "done" if all(s["ok"] for s in segs) or not segs else "no progress"
        return {"segments": len(segs), "stopped": stop, "fork_step": fork, "last_step": last,
                "ok": all(s["ok"] for s in segs)}

    # ---- adaptive branch scheduler (adaptive_sched.py; docs/adaptive_scheduler.md) ----
    def pool_tokens(self, server, item):
        """The server's GPU KV pool in tokens (SGLang max_total_num_tokens), else the item's pool_tokens."""
        st, body = http("GET", server + "/get_server_info")
        if st == 200:
            def find(x):
                if isinstance(x, dict):
                    if isinstance(x.get("max_total_num_tokens"), (int, float)):
                        return int(x["max_total_num_tokens"])
                    for v in x.values():
                        r = find(v)
                        if r:
                            return r
                if isinstance(x, list):
                    for v in x:
                        r = find(v)
                        if r:
                            return r
                return None
            try:
                got = find(json.loads(body))
                if got:
                    return got, "server"
            except ValueError:
                pass
        return int(item["pool_tokens"]), "plan"

    def run_adaptive(self, item, block, bdir, proxy, server, cpus):
        """Run item["branches"] of a world from its snapshot under a branch schedule (docs/adaptive_scheduler.md).

        Every branch is one client process for the whole run, started together with --step-gate; a client parks
        at each step boundary until the executor releases it, so a branch waiting for its turn keeps its state
        in memory (no checkpoint/restart). Group sizes per step come from item["groups"]:
          "all"              every branch runs every step together (the policy the trace replay favours)
          {"fixed": K}       groups of K, run one after another for the whole horizon
          "capacity"         the capacity split tree (adaptive_sched.group_sizes from item["profile"] and the
                             server's KV pool), walked depth-first (order "dfs") or level by level ("bfs")
        Within a group, step s+1 is released when all its branches finished step s (lockstep). item["dispatch"]
        ("agent" | "fcfs") sets the proxy's dispatch order for the item. The cache is flushed once, first.
        Guard (item["guard"], default on): when the server retracts requests during a group-step (KV exhausted
        mid-decode), the remaining steps' profile is scaled by `backoff` and the group re-planned, so groups
        only shrink; with "all"/"fixed" the guard switches to the capacity rule from that point."""
        import adaptive_sched as AS
        m_item0 = mono()  # client_ready_s is measured from here (was from the orchestrator's start)
        rep = item.get("repeat", 0)
        name = f"{item['name']}.r{rep}"
        gate = os.path.join(bdir, "gates", name + ".steps")
        shutil.rmtree(gate, ignore_errors=True)
        os.makedirs(gate)
        os.makedirs(os.path.join(bdir, "clients"), exist_ok=True)
        with open(os.path.join(self.snap_dir(item["world"]), "snapshot.json")) as f:
            fork = json.load(f)["next_step"]
        n_steps = item.get("steps", self.plan["steps"])
        steps = list(range(fork + 1, fork + 1 + n_steps))
        B = len(item["branches"])
        pool, pool_src = self.pool_tokens(server, item)
        C = item.get("capacity_tokens") or AS.capacity(pool, item.get("fill", 0.9), item.get("host_ratio", 0.0),
                                                        item.get("host_weight", 1.0))
        prof = []
        if item.get("profile"):  # aligned by offset from the fork; steps past its horizon repeat its last step
            src = sorted(AS.load_profile(item["profile"]), key=lambda p: p.step)
            prof = [AS.StepProfile(s, src[min(i, len(src) - 1)].W, src[min(i, len(src) - 1)].T,
                                   src[min(i, len(src) - 1)].calls) for i, s in enumerate(steps)]
        rule = item.get("groups", "all")

        def sizes_for(rule, prof):
            if rule == "all":
                return {s: B for s in steps}
            if isinstance(rule, dict) and "fixed" in rule:
                return {s: int(rule["fixed"]) for s in steps}
            if rule == "capacity":
                return AS.group_sizes(prof, C, item.get("k_max", B))
            raise ValueError(f"groups: {rule}")

        how, dispatch = item.get("order", "dfs"), item.get("dispatch", "fcfs")
        guard, backoff = item.get("guard", True), item.get("backoff", 1.25)
        # memo: serve byte-identical calls once (proxy.py --memo; off unless the item says "on")
        st_, body = http("POST", proxy + "/mw/config", {"dispatch": dispatch, "memo": item.get("memo", "off")})
        if st_ != 200:
            raise RuntimeError(f"proxy /mw/config dispatch: {st_} {body[:200]}")
        metrics_path = os.path.join(bdir, "metrics.csv")
        flushes = [self.flush(server)]

        sims = {b: f"{name}.{b}" for b in item["branches"]}
        procs = {}
        for b, sim in sims.items():
            cmd = self.client_cmd({**item, "steps": n_steps}, item["world"], sim, b, "branch", bdir, proxy)
            cmd += ["--step-gate", gate]
            procs[b] = self.spawn(cmd, os.path.join(bdir, "clients", f"{sim}.log"), f"client:{sim}",
                                  cpus["clients"], cwd=bdir)

        def at(b, s):
            return os.path.exists(os.path.join(gate, f"{sims[b]}.at.{s}"))

        def n_calls(b, s):
            """Calls branch b will make in step s, from its gate marker (None from an older client)."""
            try:
                with open(os.path.join(gate, f"{sims[b]}.at.{s}")) as f:
                    return json.load(f).get("n_calls")
            except (OSError, ValueError):
                return None

        def wait_at(bs, s, timeout=None):
            """Wait until every branch in bs parked at step s; returns the branches that died (or timed out)."""
            t = mono()
            while True:
                pend = [b for b in bs if not at(b, s)]
                if not pend:
                    return []
                dead = [b for b in pend if procs[b].poll() is not None]
                if dead:
                    return dead
                if timeout and mono() - t > timeout:
                    return pend
                time.sleep(0.02)

        def window_metrics(w0, w1):
            """Peak used KV tokens and peak retracted-request count the proxy scraped in [w0, w1] (wall)."""
            peak = retract = 0.0
            try:
                with open(metrics_path) as f:
                    hdr = f.readline().strip().split(",")
                    iw, iu = hdr.index("wall"), hdr.index("sglang:num_used_tokens")
                    ir = hdr.index("sglang:num_retracted_reqs")
                    for line in f:
                        r = line.rstrip("\n").split(",")
                        try:
                            w = float(r[iw])
                            if w0 <= w <= w1:
                                peak = max(peak, float(r[iu] or 0))
                                retract = max(retract, float(r[ir] or 0))
                        except (ValueError, IndexError):
                            continue
            except (OSError, ValueError):
                pass
            return peak, retract

        failed = wait_at(list(sims), steps[0], timeout=1800)
        t_ready = mono()
        ok, segs, replans = not failed, [], []
        sizes = sizes_for(rule, prof)
        work = [(list(item["branches"]), steps, 0)]  # (branches, steps left, depth)
        while work and ok:
            bs, st, depth = work.pop(0) if how == "bfs" else work.pop()
            n, children, rest = AS.split(bs, st, sizes)
            if len(bs) == 1:
                n, children, rest = len(st), [], []
            seg = {"branches": bs, "k": len(bs), "start": st[0], "depth": depth, "steps": []}
            w_seg = time.time()
            for s in st[:n]:
                if dispatch == "agent":  # the proxy releases step s's calls once all the group's calls are in
                    exp = {sims[b]: n_calls(b, s) for b in bs}
                    if all(v is not None for v in exp.values()):
                        st_, body = http("POST", proxy + "/mw/expect", {"step": s, "sims": exp})
                        if st_ != 200:
                            raise RuntimeError(f"proxy /mw/expect: {st_} {body[:200]}")
                m0, w0 = mono(), time.time()
                for b in bs:
                    open(os.path.join(gate, f"{sims[b]}.go.{s}"), "w").close()
                # a hung (not dead) client must not stall the item forever (review 2026-11-27)
                bad = wait_at(bs, s + 1, timeout=float(item.get("step_timeout_s", 4 * 3600)))
                w1 = time.time()
                peak, retract = window_metrics(w0, w1)
                seg["steps"].append({"step": s, "m_release": m0, "wall_release": w0, "s": round(mono() - m0, 3),
                                     "peak_used_tokens": peak, "retractions": retract})
                if bad:
                    ok, seg["failed"] = False, bad
                    seg["timed_out"] = [b for b in bad if procs[b].poll() is None]
                    break
                left = [x for x in st if x > s]
                if guard and retract > 0 and left and len(bs) > 1:
                    if not prof:
                        raise RuntimeError("guard needs item['profile'] to re-plan")
                    prof = [AS.StepProfile(p.step, p.W * backoff, p.T * backoff, p.calls) if p.step in left else p
                            for p in prof]
                    rule = "capacity"
                    sizes = {**sizes, **{x: min(sizes[x], v) for x, v in sizes_for(rule, prof).items() if x in left}}
                    replans.append({"after_step": s, "group": len(bs), "retractions": retract,
                                    "sizes": {x: sizes[x] for x in left}})
                    seg["replan"] = replans[-1]
                    rest = left
                    children = [bs]  # re-split below from the new sizes
                    break
            seg.update(n=len(seg["steps"]), wall_start=w_seg, wall_end=time.time(), pool_tokens=pool)
            if seg["n"]:  # a split at its first step (e.g. the root of a fixed-K tree) runs nothing: not a segment
                segs.append(seg)
                self.phases.write(json.dumps({"block": block["id"], "do": "adaptive_segment", "name": item["name"],
                                              **seg}, default=str) + "\n")
                self.phases.flush()
                print(f"[orchestrate] adaptive {item['name']}: {'  ' * depth}{len(bs)} branches steps "
                      f"{st[0]}..{st[0] + seg['n'] - 1} {round(seg['wall_end'] - w_seg, 1)} s"
                      + (" (re-planned)" if seg.get("replan") else ""), flush=True)
            kids = [(c, rest, depth + 1 if c != bs else depth) for c in children if c and rest]
            work += kids if how == "bfs" else kids[::-1]
        codes = {}
        for b, p in procs.items():
            if not ok and p.poll() is None:
                self.kill(p)
            codes[sims[b]] = p.wait()
        http("POST", proxy + "/mw/config", {"dispatch": "fcfs", "memo": "off"})
        return {"sims": list(sims.values()), "flushes": flushes, "exit_codes": codes, "segments": len(segs),
                "groups": item.get("groups", "all"), "dispatch": dispatch, "order": how,
                "pool_tokens": pool, "pool_source": pool_src, "capacity_tokens": C, "fork_step": fork,
                "client_ready_s": round(t_ready - m_item0, 1), "sizes_initial": sizes_for(item.get("groups", "all"), prof)
                if (item.get("groups", "all") != "capacity" or prof) else None,
                "replans": replans, "failed_start": failed,
                "ok": ok and all(c == 0 for c in codes.values()) and all(f["ok"] for f in flushes)}

    def run_item(self, item, block, bdir, proxy, server, cpus):
        self.cur_block = block
        rec = {"block": block["id"], "do": item["do"], "name": item.get("name", item["do"]),
               "item": item, "m_start": mono(), "wall_start": time.time()}
        if item["do"] == "warmup":
            world = item["world"]
            if os.path.exists(os.path.join(self.snap_dir(world), "state.pkl")):
                rec.update(skipped="snapshot exists", ok=True)
            else:
                rec["flushes"] = [self.flush(server)]
                sim = f"warmup.{world}"
                cmd = self.client_cmd({"do": "warmup", "name": "warmup"}, world, sim, "warmup",
                                      "warmup", bdir, proxy)
                os.makedirs(os.path.join(bdir, "clients"), exist_ok=True)
                p = self.spawn(cmd, os.path.join(bdir, "clients", f"{sim}.log"),
                               f"client:{sim}", cpus["clients"], cwd=bdir)
                rec["exit_codes"] = {sim: p.wait()}
                rec["ok"] = rec["exit_codes"][sim] == 0
        elif item["do"] == "arm":
            rec.update(self.run_clients(item, bdir, proxy, server, cpus))
        elif item["do"] == "rounds":
            rec.update(self.run_rounds(item, block, bdir, proxy, server, cpus))
        elif item["do"] == "adaptive":
            rec.update(self.run_adaptive(item, block, bdir, proxy, server, cpus))
        elif item["do"] == "calibrate":
            cmd = [self.plan.get("proxy_python", sys.executable), os.path.join(HERE, "calibrate.py"),
                   "--proxy", proxy, "--server", server, "--model", self.plan["model"],
                   "--out", bdir] + [str(x) for x in item.get("args", [])]
            p = self.spawn(cmd, os.path.join(bdir, "calibrate.log"), "calibrate", cpus["clients"])
            rec["exit_codes"] = {"calibrate": p.wait()}
            rec["ok"] = rec["exit_codes"]["calibrate"] == 0
        elif item["do"] == "replay":
            cmd = [self.plan.get("proxy_python", sys.executable),
                   os.path.join(HERE, "replay_requests.py"), "--proxy", proxy, "--server", server,
                   "--calls", os.path.join(bdir, "calls"), "--out", bdir,
                   "--n", str(item.get("n", 200))]
            p = self.spawn(cmd, os.path.join(bdir, "replay.log"), "replay", cpus["clients"])
            rec["exit_codes"] = {"replay": p.wait()}
            rec["ok"] = rec["exit_codes"]["replay"] == 0
        elif item["do"] == "probe":
            cmd = [self.plan.get("proxy_python", sys.executable), os.path.join(HERE, "probe.py"),
                   "--proxy", proxy, "--server", server, "--model", self.plan["model"],
                   "--block-dir", bdir]
            p = self.spawn(cmd, os.path.join(bdir, "probe.log"), "probe", cpus["clients"])
            rec["exit_codes"] = {"probe": p.wait()}
            rec["ok"] = rec["exit_codes"]["probe"] == 0
        elif item["do"] == "proxy_config":
            st, body = http("POST", proxy + "/mw/config", item["config"])
            rec.update(ok=st == 200, response=body)
        rec.update(m_end=mono(), wall_end=time.time())
        # deadline estimate: the slowest seconds per branch-step seen in a one-at-a-time
        # item (warm-up or sequential arm), so concurrent arms are over-, not under-estimated
        bs = branch_steps(item, self.plan)
        one_at_a_time = item["do"] == "warmup" or (item["do"] != "rounds" and
                                                    item.get("layout", "sequential") == "sequential")
        if bs and one_at_a_time and rec.get("ok") and not rec.get("skipped"):
            s = (rec["m_end"] - rec["m_start"]) / bs
            self.spbs = s if self.spbs is None else max(self.spbs, s)
        return rec

    def budget_ok(self, item):
        if self.a.deadline_s is None or self.spbs is None:
            return True
        need = branch_steps(item, self.plan) * self.spbs
        left = self.a.deadline_s - (mono() - self.t0) - self.plan.get("deadline_margin_s", 900)
        return need <= left

    # ---- main ----
    def run(self):
        os.makedirs(self.out, exist_ok=True)
        shutil.copy(self.a.plan, os.path.join(self.out, "plan.json"))
        cpus = self.cpus()
        meta = {"plan": self.plan.get("name"), "stub": self.a.stub, "cpus": cpus,
                "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "git_rev": os.environ.get("GIT_REV"), "wall_start": time.time(),
                "mono_start": mono(), "python": sys.version,
                "tz": node_tz()}  # sglang.log stamps are naive local time (analyze.py)
        for k, cmd in (("nvidia_smi", ["nvidia-smi", "-L"]),):
            try:
                meta[k] = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
            except Exception as e:  # noqa: BLE001
                meta[k] = repr(e)
        mp = os.path.join(self.out, "run_meta.json")
        if os.path.exists(mp):  # a resumed run: keep every job's record
            mp = os.path.join(self.out, f"run_meta.{os.environ.get('SLURM_JOB_ID') or int(time.time())}.json")
        with open(mp, "w") as f:
            json.dump(meta, f, indent=1)
        sampler = CpuSampler(os.path.join(self.out, "cpu.jsonl"), self.roles)
        sampler.start()
        phases = self.phases = open(os.path.join(self.out, "phases.jsonl"), "a")
        try:
            for block in self.plan["blocks"]:
                bdir = os.path.join(self.out, block["id"])
                os.makedirs(bdir, exist_ok=True)
                srv = prx = None
                done = set()
                try:
                    srv, server = self.start_server(block, bdir, cpus["server"])
                    prx, proxy = self.start_proxy(block, bdir, server, cpus["proxy"])
                    print(f"[orchestrate] block {block['id']} up", flush=True)
                    for i, item in enumerate(block["items"]):
                        done.add(i)
                        self.alive(srv, "server")  # never send an item to someone else's server
                        self.alive(prx, "proxy")
                        if not self.budget_ok(item):
                            rec = {"block": block["id"], "do": item["do"],
                                   "name": item.get("name"), "skipped": "deadline",
                                   "spbs": self.spbs, "m_start": mono()}
                        else:
                            rec = self.run_item(item, block, bdir, proxy, server, cpus)
                        phases.write(json.dumps(rec, default=str) + "\n")
                        phases.flush()
                        print(f"[orchestrate] {block['id']}/{rec.get('name')}: ok={rec.get('ok')} "
                              f"skipped={rec.get('skipped')} "
                              f"{round(rec.get('m_end', mono()) - rec['m_start'], 1)} s", flush=True)
                except Exception as e:  # noqa: BLE001
                    # one failed block (server or proxy start, a crashed item) must not end the
                    # job: record it and every item it did not reach, then go on to the next block
                    err = f"{type(e).__name__}: {e}"
                    print(f"[orchestrate] block {block['id']} failed: {err}", flush=True)
                    for i, item in enumerate(block["items"]):
                        if i not in done or i == max(done, default=-1):
                            phases.write(json.dumps({
                                "block": block["id"], "do": item["do"],
                                "name": item.get("name", item["do"]),
                                "skipped": "block_failed", "error": err,
                                "m_start": mono()}) + "\n")
                    phases.flush()
                finally:
                    self.kill(prx)
                    self.kill(srv)
        finally:
            sampler.stop.set()
            phases.close()


def dry_run(plan):
    total = 0
    for b in plan["blocks"]:
        print(f"block {b['id']}: server {b.get('server', {})} proxy_priority "
              f"{b.get('proxy_priority', 'none')}")
        for it in b["items"]:
            n = branch_steps(it, plan)
            total += n
            print(f"  {it['do']:9} {it.get('name', it.get('world', '')):24} "
                  f"{it.get('layout', ''):10} flush={it.get('flush', '-'):6} "
                  f"branches={it.get('branches', '')} branch-steps={n}")
    print(f"total branch-steps: {total}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stub", action="store_true", help="stub_server.py instead of SGLang")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline-s", type=float, help="skip items that would not finish in time")
    a = p.parse_args()
    if a.dry_run:
        with open(a.plan) as f:
            dry_run(json.load(f))
        return
    Runner(a).run()


if __name__ == "__main__":
    main()
