"""Node-level telemetry for systems figures, sampled beside a run (Michelle, 2026-11-25: "make sure
you're implementing all the telemetry we could need for our systems figures").

The per-call, per-step and per-server records (calls/, agent_steps/, steps/, server_requests/,
policy_hook/, metrics.csv, cpu.jsonl, sglang.log) say what the harness and SGLang did. This adds
what the node did, at 1 s, so figures can show GPU busy time, PCIe (HiCache) traffic, energy, KV
and host-cache occupancy, and interference from processes outside the run:

  gpu_dmon.txt        `nvidia-smi dmon -s pucvmet -d 1 -o DT`: per GPU and second, power, GPU and
                      memory temperature, SM and memory-controller utilisation, clocks, power and
                      thermal violation, framebuffer use, PCIe rx/tx MB/s.
  dcgm.jsonl          every --dcgm-s seconds, the node's DCGM exporter (localhost:9400, run by FASRC
                      on every GPU node): SM active, SM occupancy, tensor-pipe active, DRAM active,
                      PCIe tx/rx bytes/s, power, total energy, clocks, XID, PCIe replays. These
                      profiling counters (DCGM_FI_PROF_*) are hardware-measured, unlike nvidia-smi's
                      "utilization", which only says a kernel was running.
  server_metrics.jsonl  every --metrics-s seconds, each SGLang server's /metrics (scalar series;
                      histogram buckets, HTTP and routing-key series and constant labels dropped):
                      KV token usage, HiCache host tokens used, evicted and loaded-back tokens and
                      their durations, queue lengths, TTFT/ITL/queue-time sums and counts.
  node.jsonl          every second: busy fraction of every core (/proc/stat), so a core shared with
                      a process outside the run shows; every 10 s: memory (/proc/meminfo) and per-
                      NUMA-node allocation counters (numastat); every 30 s: processes not ours using
                      CPU (FASRC's dcgm-exporter, the security agent, slurmstepd), with their core.
  telemetry_meta.json what ran, where, at what rates, and this sampler's own CPU time at exit.

Times: "m" is time.monotonic() (CLOCK_MONOTONIC, the clock every other record on the node uses)
and "wall" is time.time(). Standard library only; runs on Cannon's /usr/bin/python3 (3.6).

Usage: python3 node_telemetry.py --out DIR [--ports 30280,30380] [--ports-from RUN_DIR]
       [--until-gone PID ...] [--dcgm-s 5] [--metrics-s 1]
--ports-from reads each <RUN_DIR>/s*/<block>/server_config.json for the server ports (re-read every
30 s, so servers started later are picked up). The sampler stops on SIGTERM/SIGINT, or once every
--until-gone pid has exited.
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

STOP = threading.Event()


def mono():
    return time.monotonic()


def scrape(url, timeout=3.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def parse_prom(text, keep=None, drop_buckets=True):
    """Prometheus text -> {name{labels}: value}. keep: name prefix filter."""
    out = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        try:
            key, val = line.rsplit(" ", 1)
        except ValueError:
            continue
        name = key.split("{", 1)[0]
        if drop_buckets and name.endswith("_bucket"):
            continue
        if keep and not any(name.startswith(k) for k in keep):
            continue
        try:
            out[key] = float(val)
        except ValueError:
            pass
    return out


class Jsonl(object):
    def __init__(self, path):
        self.f = open(path, "a")
        self.lock = threading.Lock()

    def write(self, rec):
        with self.lock:
            self.f.write(json.dumps(rec) + "\n")
            self.f.flush()


def loop(every, fn):
    nxt = mono()
    while not STOP.is_set():
        try:
            fn()
        except Exception as e:  # noqa: BLE001  keep sampling; record the failure
            sys.stderr.write("[telemetry] %s: %r\n" % (fn.__name__, e))
        nxt += every
        STOP.wait(max(0.0, nxt - mono()))


# --- DCGM exporter --------------------------------------------------------------------------

DCGM_KEEP = ("DCGM_FI_PROF_", "DCGM_FI_DEV_POWER_USAGE", "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION",
             "DCGM_FI_DEV_SM_CLOCK", "DCGM_FI_DEV_MEM_CLOCK", "DCGM_FI_DEV_GPU_UTIL",
             "DCGM_FI_DEV_MEM_COPY_UTIL", "DCGM_FI_DEV_XID_ERRORS", "DCGM_FI_DEV_PCIE_REPLAY_COUNTER",
             "DCGM_FI_DEV_GPU_TEMP", "DCGM_FI_DEV_FB_USED")


def dcgm_compact(vals):
    """{metric{gpu="0",UUID=...}: v} -> {gpu: {metric: v}} (labels other than gpu dropped)."""
    out = {}
    for key, v in vals.items():
        name, _, labels = key.partition("{")
        gpu = None
        for part in labels.rstrip("}").split(","):
            if part.startswith("gpu="):
                gpu = part[4:].strip('"')
        out.setdefault(gpu, {})[name.replace("DCGM_FI_", "")] = v
    return out


# --- SGLang /metrics -----------------------------------------------------------------------

# Dropped: HTTP endpoint counters and routing-key gauges (one series per label combination, no
# serving signal for a single-model, single-rank server); labels that are constant on one server.
SRV_DROP = ("sglang:http_", "sglang:routing_key_", "sglang:cache_config_info")
SRV_CONST_LABELS = ("engine_type", "model_name", "moe_ep_rank", "pp_rank", "tp_rank", "dp_rank")


def short(key):
    """sglang:name{model_name="..",tp_rank="0",stage="x"} -> name{stage="x"}"""
    name, _, labels = key.partition("{")
    name = name.replace("sglang:", "")
    keep = [p for p in labels.rstrip("}").split(",")
            if p and p.split("=", 1)[0] not in SRV_CONST_LABELS]
    return name + ("{" + ",".join(keep) + "}" if keep else "")


# --- /proc ----------------------------------------------------------------------------------

def read_cpu_times():
    """{cpu index: (busy jiffies, total jiffies)} from /proc/stat."""
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if not line.startswith("cpu") or line.startswith("cpu "):
                continue
            p = line.split()
            v = [int(x) for x in p[1:]]
            idle = v[3] + (v[4] if len(v) > 4 else 0)   # idle + iowait
            tot = sum(v[:8])                             # guest time is already in user
            out[int(p[0][3:])] = (tot - idle, tot)
    return out


def meminfo():
    keep = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Shmem", "AnonPages", "Mlocked",
            "HugePages_Total", "HugePages_Free", "Dirty")
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, _, v = line.partition(":")
            if k in keep:
                out[k] = int(v.split()[0])
    return out   # kB (HugePages_*: pages)


def numastat():
    out = {}
    for d in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        try:
            with open(d + "/numastat") as f:
                out[os.path.basename(d)] = {k: int(v) for k, v in (l.split() for l in f if l.strip())}
        except OSError:
            pass
    return out   # pages


def other_procs(me):
    """Processes of other users with CPU time since the last call, and the core they last ran on."""
    rows = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            st = os.stat(d)
            if st.st_uid == me:
                continue
            with open(d + "/stat") as f:
                s = f.read()
            comm = s[s.index("(") + 1:s.rindex(")")]
            rest = s[s.rindex(")") + 2:].split()
            ticks = int(rest[11]) + int(rest[12])   # utime + stime
            rows.append((int(os.path.basename(d)), comm, st.st_uid, ticks, int(rest[36])))
        except (OSError, ValueError, IndexError):
            pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ports", default="")
    ap.add_argument("--ports-from", default="")
    ap.add_argument("--until-gone", type=int, nargs="*", default=[])
    ap.add_argument("--dcgm-url", default="http://127.0.0.1:9400/metrics")
    ap.add_argument("--dcgm-s", type=float, default=5.0)
    ap.add_argument("--metrics-s", type=float, default=1.0)
    ap.add_argument("--no-dmon", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())

    t0 = (mono(), time.time())
    meta = {"started": {"m": t0[0], "wall": t0[1]}, "host": os.uname()[1], "pid": os.getpid(),
            "argv": sys.argv, "affinity": sorted(os.sched_getaffinity(0)),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "rates_s": {"dmon": 1, "dcgm": a.dcgm_s, "server_metrics": a.metrics_s, "cores": 1,
                        "mem_numa": 10, "other_procs": 30}}

    # nvidia-smi dmon, 1 s, as its own process (its output is a fixed-width table)
    dmon = None
    if not a.no_dmon:
        try:
            dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucvmet", "-d", "1", "-o", "DT"],
                                    stdout=open(os.path.join(a.out, "gpu_dmon.txt"), "a"),
                                    stderr=subprocess.STDOUT)
            meta["dmon_pid"] = dmon.pid
        except OSError as e:
            meta["dmon_error"] = repr(e)

    # DCGM exporter
    dcgm = Jsonl(os.path.join(a.out, "dcgm.jsonl"))
    try:
        first = scrape(a.dcgm_url)
        with open(os.path.join(a.out, "dcgm_first_dump.txt"), "w") as f:
            f.write(first)
        meta["dcgm"] = "ok"
    except Exception as e:  # noqa: BLE001
        meta["dcgm"] = "unavailable: %r" % (e,)

    def sample_dcgm():
        if not meta["dcgm"] == "ok":
            return
        m, w = mono(), time.time()
        dcgm.write({"m": m, "wall": w, "gpus": dcgm_compact(parse_prom(scrape(a.dcgm_url), DCGM_KEEP))})

    # SGLang servers
    ports = {}
    for p in filter(None, a.ports.split(",")):
        ports[p] = p

    def find_ports():
        if not a.ports_from:
            return
        for cfg in glob.glob(os.path.join(a.ports_from, "s*", "*", "server_config.json")):
            try:
                cmd = json.load(open(cfg))["cmd"]
                port = cmd[cmd.index("--port") + 1]
                ports[port] = os.path.relpath(os.path.dirname(cfg), a.ports_from)
            except (OSError, ValueError, KeyError):
                pass

    srv = Jsonl(os.path.join(a.out, "server_metrics.jsonl"))
    last_find = [0.0]

    def sample_servers():
        if mono() - last_find[0] > 30:
            find_ports()
            last_find[0] = mono()
        for port, label in sorted(ports.items()):
            m, w = mono(), time.time()
            try:
                vals = parse_prom(scrape("http://127.0.0.1:%s/metrics" % port, 2.0), ("sglang:",))
                vals = {short(k): v for k, v in vals.items()
                        if not k.startswith(SRV_DROP)}
                srv.write({"m": m, "wall": w, "port": port, "server": label, "dt": mono() - m,
                           "v": vals})
            except Exception as e:  # noqa: BLE001  server between blocks or not up yet
                srv.write({"m": m, "wall": w, "port": port, "server": label, "error": type(e).__name__})

    # cores, memory, NUMA, other users' processes
    node = Jsonl(os.path.join(a.out, "node.jsonl"))
    prev = {"cpu": read_cpu_times(), "procs": {}, "procs_m": mono(), "tick": 0}
    hz = os.sysconf("SC_CLK_TCK")
    me = os.getuid()

    def sample_node():
        m, w = mono(), time.time()
        cur = read_cpu_times()
        busy = {}
        for c, (b, t) in cur.items():
            pb, pt = prev["cpu"].get(c, (b, t))
            busy[c] = round((b - pb) / float(t - pt), 3) if t > pt else None
        prev["cpu"] = cur
        rec = {"m": m, "wall": w, "busy": [busy[c] for c in sorted(busy)]}
        prev["tick"] += 1
        if prev["tick"] % 10 == 1:
            rec["mem_kb"] = meminfo()
            rec["numa_pages"] = numastat()
        if prev["tick"] % 30 == 1:
            rows = other_procs(me)
            dt = m - prev["procs_m"]
            top = []
            for pid, comm, uid, ticks, cpu in rows:
                d = ticks - prev["procs"].get(pid, ticks)
                if d > 0 and dt > 0:
                    top.append({"pid": pid, "comm": comm, "uid": uid, "cpu_frac": round(d / hz / dt, 3),
                                "last_core": cpu})
            prev["procs"] = {r[0]: r[3] for r in rows}
            prev["procs_m"] = m
            rec["other_procs"] = sorted(top, key=lambda r: -r["cpu_frac"])[:15]
        node.write(rec)

    find_ports()
    threads = [threading.Thread(target=loop, args=(a.dcgm_s, sample_dcgm)),
               threading.Thread(target=loop, args=(a.metrics_s, sample_servers)),
               threading.Thread(target=loop, args=(1.0, sample_node))]
    for t in threads:
        t.daemon = True
        t.start()
    with open(os.path.join(a.out, "telemetry_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    while not STOP.is_set():
        if a.until_gone and not any(os.path.exists("/proc/%d" % p) for p in a.until_gone):
            break
        STOP.wait(5)
    STOP.set()
    for t in threads:
        t.join(timeout=10)
    if dmon is not None:
        dmon.terminate()
    ru = os.times()
    meta["ended"] = {"m": mono(), "wall": time.time()}
    meta["self_cpu_s"] = round(ru[0] + ru[1], 2)
    meta["ports"] = ports
    with open(os.path.join(a.out, "telemetry_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
