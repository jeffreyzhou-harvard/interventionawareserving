#!/usr/bin/env python3
"""Michelle's OASIS pilot harness (bench/oasis_steptime) on a Modal GPU: the one-branch
rumour-spread check (her next step 1, 2026-11-06).

    modal run scripts/modal_oasis.py --smoke                        # image, both envs, harness imports, plan dry run
    modal run scripts/modal_oasis.py --run-id evict2 --no-output-cache --blocks "mru:radix-eviction-policy=mru;lpm:schedule-policy=lpm"  # one server per block
    modal run --detach scripts/modal_oasis.py --run-id rumour1      # personas, warm-up, ctrl + b1, checks
    modal run --detach scripts/modal_oasis.py --run-id rumour2 --profiles-from rumour1 --seed-text "..."
    IASERVE_MODAL_GPU=L4 modal run --detach scripts/modal_oasis.py --run-id rumour_l4   # sixth of the KV pool: eviction from step 1
    modal run --detach scripts/modal_oasis.py --run-id rumour1_nocache --no-radix-cache --profiles-from rumour1
    modal run --detach scripts/modal_oasis.py --run-id warmfork1 --profiles-from evict2 --no-output-cache \
        --blocks "lpm:schedule-policy=lpm" \
        --arms "k2warm_int=staggered;stagger=1;flush=none;rewarm|iso_int=sequential;flush=each|seqwarm_int=sequential;flush=each;rewarm|k2stag_int=staggered;stagger=1;flush=before|k2_int=concurrent;flush=before"
        # the "warm every branch from the snapshot's KV" test (docs/branch_overlap.md): arms in order,
        # layouts and flushes per arm, rewarm = restore the snapshot's KV by re-prefilling the warm-up's
        # last-step prompts (orchestrate.py); IASERVE_OASIS_MEM_GB="128,176" for --enable-hierarchical-cache
    modal run --detach scripts/modal_oasis.py --determinism-tests --run-id det_0510      # SGLang's own tests + cache_invariance.py
    modal run --detach scripts/modal_oasis.py --run-id group1 --profiles-from evict2 --no-output-cache \
        --follow-graph "ring:k=4,p=0.1,seed=7" --branches ctrl,b1,b2,b10,b12,b17,b19,b22,b24 \
        --blocks "hic:schedule-policy=lpm,enable-hierarchical-cache,hicache-ratio=1.5,hicache-write-policy=write_through" \
        --arms "iso_int=sequential;flush=each|near0_int=concurrent;flush=before;branches=b1+b2|..."
        # branches grouped by seed distance (docs/branch_grouping.md): follow_graph.py plan prints
        # --branches and --arms; group_reuse.py reports cross-branch reuse per grouping
    IASERVE_OASIS_IMAGE=lmsysorg/sglang:v0.5.23 modal run scripts/modal_oasis.py --smoke  # a newer SGLang: smoke first

One container does, in order:
  1. personas  gen_profiles.py (OASIS's generator recipe; bge-m3 retrieval on the CPU, lexical
               fallback) for --n-personas draws on a plain SGLang server, cut to
               profiles_<agents>.csv. Reused from --profiles-from <run_id>, or from this
               run_id's earlier attempt.
  2. the plan  orchestrate.py on a plan like make_plans.base(): probe.py, the warm-up (3 steps,
               agent 0 posts --warmup-text at step 0), then arm `iso_int`: branches ctrl (no
               post) and b1 (agent 1 posts --seed-text at t*), one after the other, prefix cache
               flushed before each; then (unless --no-concurrent) arm `k2_int`: the same branches
               at once. analyze.py's same_work compares every prompt of k2_int with iso_int's:
               on a deterministic server they must be identical (README decision 4), so any
               difference is the system's, not the intervention's. Deterministic triton server
               with the qwen25 tool parser; her A100 memory settings, reduced on a GPU under 40 GB.
  3. checks    analyze.py (her per-arm summary -> pilot/summary.json) and rumour_check.py
               (-> rumour_check.json; the report is printed and copied back).
Results stay in volume iaserve-runs/<run_id>/ (profiles/, pilot/, rumour_check.json) and are
copied to runs/modal/<run_id>/.

The remote call is spawned, not awaited: a local client that loses its network (a DNS blip
cancelled rumour1 one minute after the client's error, 2026-11-06, and most likely the four
"cancelled by user or a failure" suite launches of 2026-11-01) no longer cancels the run. The
client polls for the result and never raises; if it dies, the run finishes on Modal and
`modal run scripts/modal_oasis.py --fetch --run-id <id>` pulls the volume copy and prints the reports.

Her next step 2 (deterministic mode not reproducible): --no-radix-cache runs the same plan with
the prefix cache off, so same_work cannot depend on cached-prefix length and what remains is batch
composition; --determinism-tests starts her deterministic server alone and runs SGLang's own
`sglang.test.test_deterministic` (single, prefix, radix_cache modes) plus cache_invariance.py
(a 12k-token prompt cold, after warming prefixes of several lengths, and inside batches), and
reports whether her scheduler hooks still load on that SGLang. IASERVE_OASIS_IMAGE picks the
SGLang image, e.g. v0.5.23, which has a dozen deterministic-mode fixes after 0.5.10.

Image: lmsysorg/sglang:v0.5.10.post1 (her Cannon stack is 0.5.10.post1) with aiohttp for the
proxy, plus the client env setup_client_env.sh builds (uv venv, Python 3.11, CPU torch,
requirements-client.txt, OASIS ca8caa5 --no-deps) at /opt/oasis-client. The vendored KVFlow
engine is not on this image: this runs her stack, not ours. The harness directory is mounted,
so edits need no rebuild.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

REPO = Path(__file__).resolve().parents[1]
HARNESS_LOCAL = REPO / "bench" / "oasis_steptime"
APP_NAME = "iaserve-oasis"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Her pilots ran on a full A100 80 GB; its KV pool (~420k tokens) holds two 30-agent branches,
# so the concurrent arm's same-work score tests deterministic mode itself rather than eviction.
# An L4 holds about a sixth of that and hits eviction from the first steps.
GPU = os.environ.get("IASERVE_MODAL_GPU", "A100-80GB")
BASE_IMAGE = os.environ.get("IASERVE_OASIS_IMAGE", "lmsysorg/sglang:v0.5.10.post1")
HF_SECRET = os.environ.get("IASERVE_HF_SECRET", "huggingface")  # set to "" to skip
OASIS_REV = "ca8caa52aeec21e0db30926797e765ad07e75015"  # setup_client_env.sh
OASIS_DIR = "/opt/oasis"
CLIENT_ENV = "/opt/oasis-client"
CLIENT_PY = f"{CLIENT_ENV}/bin/python"
REMOTE_REPO = "/repo"
HARNESS = f"{REMOTE_REPO}/bench/oasis_steptime"
# Its own mount point: the v0.5.23 image ships files under /root/.cache/huggingface, and Modal
# refuses to mount a volume on a non-empty path. HF_HOME points here, so the volume layout
# (hub/models--Qwen--...) is the same one the 0.5.10 runs filled.
HF_CACHE_DIR = "/hf-cache"
RUNS_DIR = "/runs"
SERVER_PORT, PROXY_PORT = 30000, 30010
IGNORE = ["**/__pycache__", "**/*.pyc", "**/*.pyo", "**/.pytest_cache", "**/*.egg-info"]

# A believable, fictional rumour (no real place or organisation) and a neutral warm-up post,
# so the control world holds no rumour before the fork.
RUMOUR = ("BREAKING: a friend who works at the city water department just told me they found "
          "contamination in the main reservoir last night and management is keeping it quiet "
          "until after the weekend. Do NOT drink tap water until this is confirmed. Please "
          "share so people know!!")
NEUTRAL = "Hello everyone! New here and curious what people are talking about today."
KEYWORDS = "contaminat,reservoir,tap water,water department"  # rumour_check.py mentions

# orchestrate.py pins processes with os.sched_setaffinity; a sandbox may refuse it, which
# would fail every spawn, so the call becomes best-effort here
ORCHESTRATE_WRAP = """
import os, sys
_sa = getattr(os, "sched_setaffinity", None)
def _safe(pid, cpus):
    try:
        _sa(pid, cpus)
    except Exception:
        pass
os.sched_setaffinity = _safe
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid: set(range(os.cpu_count() or 1))
sys.path.insert(0, sys.argv[1])
import orchestrate
sys.argv = ["orchestrate.py"] + sys.argv[2:]
orchestrate.main()
"""

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .apt_install("git")
    .pip_install("aiohttp>=3.9", "uv")
    .add_local_file(HARNESS_LOCAL / "requirements-client.txt", "/opt/requirements-client.txt", copy=True)
    .run_commands(
        f"git clone -q https://github.com/camel-ai/oasis.git {OASIS_DIR} && git -C {OASIS_DIR} checkout -q {OASIS_REV}",
        f"uv venv -q -p 3.11 {CLIENT_ENV}",
        f"VIRTUAL_ENV={CLIENT_ENV} uv pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu",
        f"VIRTUAL_ENV={CLIENT_ENV} uv pip install -q -r /opt/requirements-client.txt",
        f"VIRTUAL_ENV={CLIENT_ENV} uv pip install -q --no-deps -e {OASIS_DIR}",
        f"{CLIENT_PY} -c 'import oasis, camel, torch; print(\"client ok\", camel.__version__, torch.__version__)'",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_DIR,
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "TZ": "UTC",  # orchestrate.py records it; analyze.py reads sglang.log stamps in it
            "OASIS_DIR": OASIS_DIR,
            "MW_CLIENT_ENV": CLIENT_ENV,
        }
    )
    .add_local_dir(HARNESS_LOCAL, HARNESS, ignore=IGNORE)
)
hf_cache = modal.Volume.from_name("iaserve-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("iaserve-runs", create_if_missing=True)
secrets = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []
app = modal.App(APP_NAME, image=image)


# ----------------------------------------------------------------------------- helpers (container)
def _nvidia_smi(args: Optional[List[str]] = None) -> str:
    try:
        return subprocess.run(["nvidia-smi", *(args or [])], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # pragma: no cover
        return f"nvidia-smi unavailable: {e!r}"


def _gpu_mem_used_mib() -> float:
    out = _nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try:
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def _environment_info(spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    import importlib.metadata as md

    # the image and GPU names come from the launch spec: the container does not see the
    # launcher's IASERVE_* environment variables
    spec = spec or {}
    info: Dict[str, Any] = {"base_image": spec.get("base_image", BASE_IMAGE), "gpu_requested": spec.get("gpu", GPU),
                            "python": sys.version.split()[0], "executable": sys.executable, "client_python": CLIENT_PY}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["gpu_mem_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None
    except Exception as e:
        info["torch"] = f"FAIL: {e!r}"
    for pkg in ("sglang", "sgl-kernel", "transformers", "aiohttp"):
        try:
            info[f"pkg:{pkg}"] = md.version(pkg)
        except md.PackageNotFoundError:
            info[f"pkg:{pkg}"] = None
    r = subprocess.run([CLIENT_PY, "-c", "import camel, oasis, torch, transformers, openai, httpx, sys; "
                        "print(sys.version.split()[0], camel.__version__, torch.__version__, transformers.__version__, openai.__version__)"],
                       capture_output=True, text=True)
    info["client_env"] = (r.stdout.strip() or r.stderr.strip())[-400:]
    r = subprocess.run(["git", "-C", OASIS_DIR, "rev-parse", "HEAD"], capture_output=True, text=True)
    info["oasis_rev"] = r.stdout.strip()
    info["nvidia_smi"] = _nvidia_smi()
    return info


def _stream(cmd: List[str], log: Path, env: Optional[Dict[str, str]] = None, cwd: Optional[str] = None, tag: str = "") -> int:
    """Run a subprocess; every output line goes to the log and to stdout (Modal's log)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== {tag or 'run'}: {' '.join(cmd)}", flush=True)
    with open(log, "a") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, **(env or {})}, cwd=cwd, errors="replace")
        for line in p.stdout:
            fh.write(line)
            print(f"[{tag}] {line.rstrip()}" if tag else line.rstrip(), flush=True)
        rc = p.wait()
    print(f"=== {tag or 'run'} exit {rc}", flush=True)
    return rc


class _Server:
    """A plain SGLang server (persona generation only; orchestrate.py launches its own)."""

    def __init__(self, args: List[str], log_path: Path, port: int = SERVER_PORT):
        self.args, self.log_path, self.port, self.proc, self._log = list(args), log_path, port, None, None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", MODEL, "--host", "127.0.0.1",
               "--port", str(self.port), *self.args]
        print(f"=== launching: {' '.join(cmd)}", flush=True)
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(cmd, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)

    def tail(self, n: int = 60) -> str:
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except FileNotFoundError:
            return ""

    def wait_ready(self, timeout_s: float = 1800) -> None:
        import urllib.request

        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}\n--- log tail ---\n{self.tail()}")
            try:
                if urllib.request.urlopen(f"{self.url}/health", timeout=5).status == 200:
                    break
            except Exception:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"server not ready after {timeout_s:.0f}s\n--- log tail ---\n{self.tail()}")
            time.sleep(3)
        print(f"=== server ready after {time.time() - t0:.0f}s", flush=True)

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            for sig, wait_s in ((signal.SIGTERM, 30), (signal.SIGKILL, 30)):
                try:
                    os.killpg(os.getpgid(self.proc.pid), sig)
                except ProcessLookupError:
                    break
                try:
                    self.proc.wait(timeout=wait_s)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if self._log is not None:
            self._log.close()
        for _ in range(30):
            if _gpu_mem_used_mib() < 1024:
                break
            time.sleep(2)
        print("=== server stopped", flush=True)


def _small_gpu(env_info: Dict[str, Any]) -> bool:
    mem = env_info.get("gpu_mem_gib") or 0
    return mem < 40


def _ensure_profiles(spec: Dict[str, Any], run_dir: Path, env_info: Dict[str, Any]) -> Path:
    """profiles_<agents>.csv under <run_dir>/profiles: copied from --profiles-from, reused from an
    earlier attempt, or generated (gen_profiles.py prompts -> generate -> worlds)."""
    n = spec["agents"]
    pdir = run_dir / "profiles"
    target = pdir / f"profiles_{n}.csv"
    if spec.get("profiles_from"):
        src = Path(RUNS_DIR) / spec["profiles_from"] / "profiles"
        if not (src / "personas.jsonl").exists():
            raise RuntimeError(f"no personas in {src}")
        shutil.copytree(src, pdir, dirs_exist_ok=True)
        print(f"=== personas copied from {src}", flush=True)
    if (pdir / "personas.jsonl").exists() and not target.exists():
        rc = _stream([CLIENT_PY, f"{HARNESS}/gen_profiles.py", "worlds", "--sizes", str(n), "--out", str(pdir),
                      "--seed", str(spec["persona_seed"])], pdir / "gen_worlds.log", cwd=HARNESS, tag="worlds")
        if rc != 0:
            raise RuntimeError("gen_profiles.py worlds failed")
    if target.exists():
        print(f"=== profiles reused: {target}", flush=True)
        return pdir
    pdir.mkdir(parents=True, exist_ok=True)
    gen_meta: Dict[str, Any] = {"n": spec["n_personas"], "embedder": spec["embedder"], "embedder_fallback": False}
    prompts = [CLIENT_PY, f"{HARNESS}/gen_profiles.py", "prompts", "--n", str(spec["n_personas"]), "--out", str(pdir),
               "--oasis-dir", OASIS_DIR, "--seed", str(spec["persona_seed"])]
    rc = _stream(prompts + ["--embedder", spec["embedder"]], pdir / "gen_prompts.log", cwd=HARNESS, tag="prompts")
    if rc != 0 and spec["embedder"] != "lexical":
        print("!!! bge-m3 retrieval failed in the client env; falling back to the lexical embedder", flush=True)
        gen_meta["embedder_fallback"] = True
        rc = _stream(prompts + ["--embedder", "lexical"], pdir / "gen_prompts.log", cwd=HARNESS, tag="prompts")
    if rc != 0:
        raise RuntimeError("gen_profiles.py prompts failed")
    # gen_job.sh's server, sized for the GPU
    srv = _Server(["--attention-backend", "triton", "--mem-fraction-static", "0.85" if _small_gpu(env_info) else "0.88",
                   "--context-length", "8192", "--random-seed", "0", "--enable-cache-report"], pdir / "sglang.log")
    t0 = time.time()
    try:
        srv.start()
        srv.wait_ready()
        hf_cache.commit()
        gen_meta["server_startup_s"] = round(time.time() - t0, 1)
        rc = _stream([CLIENT_PY, f"{HARNESS}/gen_profiles.py", "generate", "--n", str(spec["n_personas"]), "--model", MODEL,
                      "--url", srv.url, "--out", str(pdir), "--seed", str(spec["persona_seed"]), "--concurrency", "32"],
                     pdir / "gen_generate.log", cwd=HARNESS, tag="generate")
        if rc != 0:
            raise RuntimeError("gen_profiles.py generate failed")
        rc = _stream([CLIENT_PY, f"{HARNESS}/gen_profiles.py", "worlds", "--sizes", str(n), "--out", str(pdir),
                      "--seed", str(spec["persona_seed"])], pdir / "gen_worlds.log", cwd=HARNESS, tag="worlds")
        if rc != 0:
            raise RuntimeError("gen_profiles.py worlds failed (too few personas kept? raise --n-personas)")
    finally:
        srv.stop()
    _gzip_file(pdir / "calls.jsonl")
    (pdir / "gen_meta.json").write_text(json.dumps(gen_meta, indent=1))
    runs_vol.commit()
    return pdir


def build_plan(spec: Dict[str, Any], env_info: Dict[str, Any], profiles_dir: str) -> Dict[str, Any]:
    """make_plans.base() for this GPU, with one block: probe, warm-up, the arm."""
    n = spec["agents"]
    world = f"w{n}"
    small = _small_gpu(env_info)
    branches: Dict[str, Any] = {}
    for b in spec["branches"]:
        if b == "ctrl":
            branches[b] = {"seed_agent": -1, "rng_key": "crn", "workload": "intervention"}
        elif b.startswith("b") and b[1:].isdigit():
            branches[b] = {"seed_agent": int(b[1:]), "rng_key": "crn", "workload": "intervention"}
        else:
            raise ValueError(f"branch {b!r}: use ctrl or b<k> (agent k posts the seed)")
    return {
        "name": f"rumour_{spec['run_id']}",
        "model": MODEL,
        "server_python": sys.executable,
        "proxy_python": sys.executable,
        "client_python": CLIENT_PY,
        "profiles": f"{profiles_dir}/profiles_{n}.csv",
        "steps": spec["steps"],
        "warmup_steps": spec["warmup_steps"],
        "worlds": {world: {"n_agents": n, "seed": 7, "profiles": f"{profiles_dir}/profiles_{n}.csv"}},
        "branches": branches,
        "client": {"apply-order": "fixed", "rng": "keyed", "stable-ids": True, "stable-sample": True,
                   "seed-text": spec["seed_text"], "warmup-text": spec["warmup_text"],
                   # a seeded follow graph (follow_graph.py), the same in the warm-up and every branch
                   **({"follow-graph": spec["follow_graph"], "follow-feed": spec["follow_feed"]}
                      if spec.get("follow_graph", "none") != "none" else {})},
        "cpu": {"server": 3, "proxy": 1},
        "server": {
            "enable-deterministic-inference": bool(spec["deterministic"]),
            "attention-backend": "triton",
            "mem-fraction-static": 0.85 if small else 0.88,
            "context-length": spec["context_length"],
            "chunked-prefill-size": 4096,
            "cuda-graph-max-bs": 64 if small else 256,
            "tool-call-parser": "qwen25",
            "random-seed": 0,
            "enable-metrics": True,
            "enable-cache-report": True,
            "decode-log-interval": 1,
            "schedule-policy": "fcfs",
            # next step 2: with the prefix cache off, outputs cannot depend on cached-prefix length
            "disable-radix-cache": not spec.get("radix_cache", True),
            # --server-extra: further flags for every block's server, e.g. disable-overlap-schedule
            **spec.get("server_extra", {}),
        },
        "port": SERVER_PORT,
        "proxy_port": PROXY_PORT,
        "deadline_margin_s": 0,
        "blocks": [{"id": b["id"], **({"server": b["server"]} if b.get("server") else {}),
                    "items": _block_items(spec, world, warmup=(i == 0))}
                   for i, b in enumerate(spec.get("blocks") or [{"id": "fcfs"}])],
    }


def _parse_arms(text: str, branches: List[str], world: str) -> List[Dict[str, Any]]:
    """'k2warm_int=staggered;stagger=1;flush=none;rewarm|iso_int=sequential;flush=each' -> arm
    items, in order. Per arm: name=layout (sequential, concurrent, staggered), then options
    flush=before|each|none, stagger=N (LLM steps branch j-1 finishes before branch j starts),
    rewarm (restore the snapshot's KV first; orchestrate.py), repeat=N, branches=b1+b2 (this arm
    runs only these branches, from --branches; default all). analyze.py needs one sequential arm
    whose name starts with "iso" as the same-work and gain_1 reference; crossover.py reports every
    other arm against it."""
    items: List[Dict[str, Any]] = []
    for spec in text.split("|"):
        spec = spec.strip()
        if not spec:
            continue
        head, *opts = [x.strip() for x in spec.split(";")]
        name, _, layout = head.partition("=")
        layout = layout or "sequential"
        if not name or layout not in ("sequential", "concurrent", "staggered"):
            raise SystemExit(f"--arms: bad arm {spec!r}")
        item: Dict[str, Any] = {"do": "arm", "name": name, "family": name.split("_")[0], "workload": "intervention",
                                "world": world, "branches": list(branches), "layout": layout, "flush": "before", "repeat": 0}
        for o in opts:
            k, _, v = o.partition("=")
            if k == "flush" and v in ("before", "each", "none"):
                item["flush"] = v
            elif k == "stagger":
                item["stagger_steps"] = int(v)
            elif k == "rewarm" and not v:
                item["rewarm"] = True
            elif k == "repeat":
                item["repeat"] = int(v)
            elif k == "branches" and v:
                sub = [b.strip() for b in v.split("+") if b.strip()]
                bad = [b for b in sub if b not in branches]
                if bad or len(set(sub)) != len(sub):
                    raise SystemExit(f"--arms: branches {sub} in {spec!r} must be distinct and in --branches {branches}")
                item["branches"] = sub
            else:
                raise SystemExit(f"--arms: unknown option {o!r} in {spec!r}")
        items.append(item)
    if not any(i["layout"] == "sequential" and i["name"].startswith("iso") for i in items):
        raise SystemExit("--arms: include a sequential arm named iso* (the same-work and gain_1 reference)")
    return items


def _block_items(spec: Dict[str, Any], world: str, warmup: bool) -> List[Dict[str, Any]]:
    """Probe, the warm-up (first block only: its snapshot is shared by the run, as in her
    cross_job plans' fcfs2/fcfs3 blocks), then the arms: --arms when given, else the sequential
    arm and the concurrent arm."""
    k = len(spec["branches"])
    if spec.get("arms"):
        return [{"do": "probe"}, *([{"do": "warmup", "world": world}] if warmup else []),
                *_parse_arms(spec["arms"], spec["branches"], world)]
    return [
        {"do": "probe"},
        *([{"do": "warmup", "world": world}] if warmup else []),
        # "iso" prefix: analyze.py pairs concurrent arms with it (same_work, gain_1)
        {"do": "arm", "name": "iso_int", "family": "iso", "workload": "intervention", "world": world,
         "branches": list(spec["branches"]), "layout": "sequential", "flush": "each", "repeat": 0},
        *([{"do": "arm", "name": f"k{k}_int", "family": f"k{k}", "workload": "intervention", "world": world,
            "branches": list(spec["branches"]), "layout": "concurrent", "flush": "before", "repeat": 0}]
          if spec.get("concurrent") and k > 1 else []),
    ]


def _parse_flags(text: str) -> Dict[str, Any]:
    """'a-flag,other=3' -> {"a-flag": True, "other": "3"} (orchestrate.py renders values as strings)."""
    out: Dict[str, Any] = {}
    for item in text.split(","):
        item = item.strip().lstrip("-")
        if not item:
            continue
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip() if v else True
    return out


def _parse_blocks(text: str) -> List[Dict[str, Any]]:
    """'lru;mru:radix-eviction-policy=mru;mru_lpm:radix-eviction-policy=mru,schedule-policy=lpm'
    -> one block per ';' item, id before ':', that block's server flags after it."""
    blocks: List[Dict[str, Any]] = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        bid, _, flags = item.partition(":")
        bid = bid.strip()
        if not bid or any(c in bid for c in "/ \\.") or bid in {b["id"] for b in blocks}:
            raise SystemExit(f"--blocks: bad or repeated block id {bid!r}")
        blocks.append({"id": bid, "server": _parse_flags(flags)})
    return blocks or [{"id": "fcfs", "server": {}}]


def _gzip_file(p: Path) -> None:
    import gzip

    if not p.exists():
        return
    gz = p.with_suffix(p.suffix + ".gz")
    with open(p, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    with gzip.open(gz, "rb") as f:  # whole, like job.sh's gzip -t
        while f.read(1 << 20):
            pass
    p.unlink()


def _gzip_records(pilot: Path) -> None:
    """job.sh: the per-call records, compressed beside their originals."""
    for pat in ("*/calls/*.jsonl", "*/contexts/*.jsonl", "*/platform_actions/*.jsonl", "*/server_requests/*"):
        for p in pilot.glob(pat):
            if p.is_file() and not p.name.endswith(".gz"):
                _gzip_file(p)


def _tar_bytes(run_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name)
    return buf.getvalue()


# ----------------------------------------------------------------------------- remote functions
@app.function(timeout=20 * 60, volumes={HF_CACHE_DIR: hf_cache, RUNS_DIR: runs_vol}, secrets=secrets)
def smoke_check(spec: Dict[str, Any]) -> Dict[str, Any]:
    info = _environment_info(spec)
    checks: Dict[str, Any] = {}
    r = subprocess.run([CLIENT_PY, "-c", "import world, instrument, run_sim; print(world.OASIS_PATCHES)"],
                       capture_output=True, text=True, cwd=HARNESS)
    checks["harness_imports_in_client_env"] = r.stdout.strip() if r.returncode == 0 else f"FAIL: {r.stderr[-800:]}"
    r = subprocess.run([CLIENT_PY, "-c", "from sentence_transformers import SentenceTransformer; print('ok')"],
                       capture_output=True, text=True)
    checks["sentence_transformers_in_client_env"] = r.stdout.strip() if r.returncode == 0 else f"FAIL: {r.stderr[-400:]}"
    r = subprocess.run([sys.executable, "-c", "import aiohttp, sglang; print(aiohttp.__version__, sglang.__version__)"],
                       capture_output=True, text=True)
    checks["server_env"] = r.stdout.strip() if r.returncode == 0 else f"FAIL: {r.stderr[-400:]}"
    plan = build_plan(spec, {"gpu_mem_gib": 24}, "/x")
    try:  # the server's CLI, with the hook: a wrong flag or value fails here, not after an hour on a GPU
        _adapt_flags(plan["server"], also=["export-metrics-to-file", "export-metrics-to-file-dir"])
        for b in plan["blocks"]:
            if b.get("server"):
                _adapt_flags(b["server"])
        ev = sorted(_server_options()["choices"].get("--radix-eviction-policy", []))
        checks["server_flags"] = f"ok; --radix-eviction-policy choices with the hook: {ev}"
    except Exception as e:  # noqa: BLE001
        checks["server_flags"] = f"FAIL: {e}"
    plan_path = Path("/tmp/smoke_plan.json")
    plan_path.write_text(json.dumps(plan))
    r = subprocess.run([sys.executable, f"{HARNESS}/orchestrate.py", "--plan", str(plan_path), "--out", "/tmp/smoke_out",
                        "--dry-run"], capture_output=True, text=True, cwd=HARNESS)
    checks["orchestrate_dry_run"] = r.stdout.strip() if r.returncode == 0 else f"FAIL: {r.stderr[-800:]}"
    help_text = subprocess.run([CLIENT_PY, f"{HARNESS}/run_sim.py", "--help"],
                               capture_output=True, text=True, cwd=HARNESS).stdout
    checks["run_sim_help"] = all(f in help_text for f in ("seed-text", "follow-graph", "follow-feed"))
    try:
        os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[0]})
        checks["sched_setaffinity"] = f"ok ({len(os.sched_getaffinity(0))} cpus allowed)"
    except Exception as e:  # noqa: BLE001
        checks["sched_setaffinity"] = f"refused, wrapper makes it best-effort: {e!r}"
    checks["proc_available"] = os.path.isdir("/proc/self")
    return {"env": info, "checks": checks, "plan": plan}


_SERVER_OPTS: Dict[str, Any] = {}


def _server_options() -> Dict[str, Any]:
    """What the installed sglang.launch_server accepts, from its --help with sglang_hooks loaded the
    way orchestrate.py loads it (the hook extends --radix-eviction-policy's choices): "opts", every
    --option; "choices", option -> the values it lists. Once per container."""
    import re

    if "opts" not in _SERVER_OPTS:
        hook_dir = Path("/tmp/mw_help_hook")
        hook_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, MW_SGL_HOOK_DIR=str(hook_dir),
                   PYTHONPATH=f"{HARNESS}/sglang_hooks" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
        r = subprocess.run([sys.executable, "-m", "sglang.launch_server", "--help"], capture_output=True, text=True, timeout=900,
                           env=env)
        text = r.stdout + r.stderr
        _SERVER_OPTS["opts"] = set(re.findall(r"--[a-z0-9][a-z0-9-]*", text))
        _SERVER_OPTS["choices"] = {k: {x.strip() for x in v.split(",")}
                                   for k, v in re.findall(r"(--[a-z0-9][a-z0-9-]*) \{([^}]+)\}", text)}
    return _SERVER_OPTS


def _adapt_flags(flags: Dict[str, Any], also: List[str] = ()) -> Dict[str, Any]:
    """Plan flags against this SGLang's CLI: renamed flags are translated (0.5.23 split
    --cuda-graph-max-bs into -decode and -prefill, so the old name is ambiguous); unknown flags, and
    values outside an option's listed choices, raise before the server is launched (evict1 lost two
    blocks to `--radix-eviction-policy mru`, which 0.5.10's CLI refuses without the hook). `also`
    names flags orchestrate.py adds itself."""
    so = _server_options()
    opts, choices = so["opts"], so["choices"]
    out = dict(flags)
    if "--cuda-graph-max-bs" not in opts and "--cuda-graph-max-bs-decode" in opts and "cuda-graph-max-bs" in out:
        out["cuda-graph-max-bs-decode"] = out.pop("cuda-graph-max-bs")
        print("=== server flags: --cuda-graph-max-bs -> --cuda-graph-max-bs-decode", flush=True)
    # mw-* are the harness's own pseudo-flags (orchestrate.py harness_flags, e.g. mw-prefetch=both)
    missing = [k for k in out if f"--{k}" not in opts and not k.startswith("mw-")]
    if missing:
        raise RuntimeError(f"this SGLang has no option(s) {missing}; its CLI lists {len(opts)} options")
    for k, v in out.items():
        allowed = choices.get(f"--{k}")
        if allowed and v is not True and str(v) not in allowed:
            raise RuntimeError(f"this SGLang does not accept --{k} {v}; it lists {sorted(allowed)}")
    for k in also:
        if f"--{k}" not in opts:
            print(f"!!! this SGLang has no --{k}, which orchestrate.py passes; the block will fail", flush=True)
    return out


def _server_cmd_args(flags: Dict[str, Any]) -> List[str]:
    """orchestrate.py's flag rendering."""
    out: List[str] = []
    for k, v in flags.items():
        if v is False or v is None:
            continue
        out += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return out


@app.function(gpu=GPU, cpu=4.0, memory=16 * 1024, timeout=3 * 3600, volumes={HF_CACHE_DIR: hf_cache, RUNS_DIR: runs_vol},
              secrets=secrets)
def run_determinism_tests(spec: Dict[str, Any]) -> bytes:
    """Her deterministic server alone: SGLang's own determinism tests and cache_invariance.py."""
    run_dir = Path(RUNS_DIR) / spec["run_id"]
    det = run_dir / "determinism"
    det.mkdir(parents=True, exist_ok=True)
    env_info = _environment_info(spec)
    (det / "env.json").write_text(json.dumps(env_info, indent=2))
    print(json.dumps({k: v for k, v in env_info.items() if k != "nvidia_smi"}, indent=2), flush=True)
    flags = _adapt_flags(build_plan(spec, env_info, "/x")["server"])
    (det / "server_flags.json").write_text(json.dumps(flags, indent=1))
    hook_dir = det / "policy_hook"
    if spec.get("no_output_cache"):
        os.environ["MW_SGL_NO_OUTPUT_INSERT"] = "1"  # sglang_hooks: generated tokens stay out of the cache
    os.environ.update({"SGLANG_LOG_MS": "1", "MW_SGL_HOOK_DIR": str(hook_dir),
                       "PYTHONPATH": f"{HARNESS}/sglang_hooks" + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")})
    srv = _Server(_server_cmd_args(flags), det / "sglang.log")
    results: Dict[str, Any] = {"image": env_info["base_image"], "sglang": env_info.get("pkg:sglang"), "gpu": env_info.get("gpu"), "tests": {}}
    t0 = time.time()
    try:
        srv.start()
        srv.wait_ready()
        hf_cache.commit()
        results["server_startup_s"] = round(time.time() - t0, 1)
        patched = set()
        for p in hook_dir.glob("kv_*.jsonl"):
            for line in p.read_text().splitlines():
                try:
                    x = json.loads(line)
                except ValueError:
                    continue
                if x.get("kind") == "loaded":
                    patched |= set(x["patched"])
        results["hooks_loaded"] = sorted(patched)
        tests = [
            ("single_t0", [sys.executable, "-m", "sglang.test.test_deterministic", "--test-mode", "single", "--n-trials", "24"]),
            ("single_t0.7", [sys.executable, "-m", "sglang.test.test_deterministic", "--test-mode", "single", "--n-trials", "24", "--temperature", "0.7"]),
            ("prefix", [sys.executable, "-m", "sglang.test.test_deterministic", "--test-mode", "prefix", "--n-start", "1", "--n-trials", "24", "--return-logprob"]),
            ("radix_cache", [sys.executable, "-m", "sglang.test.test_deterministic", "--test-mode", "radix_cache"]),
            ("cache_invariance", [sys.executable, f"{HARNESS}/cache_invariance.py", "--server", srv.url, "--out", str(det / "cache_invariance.json"),
                                  "--temperature", "0.7", "--rounds", "2"]),
        ]
        for name, cmd in tests:
            t1 = time.time()
            log = det / f"{name}.log"
            rc = _stream(cmd, log, cwd=str(det), tag=name)
            text = log.read_text(errors="replace")
            rec: Dict[str, Any] = {"rc": rc, "wall_s": round(time.time() - t1, 1)}
            if name.startswith("single"):
                m = [l for l in text.splitlines() if l.startswith("Total samples")]
                rec["summary"] = m[-1] if m else None
                rec["ok"] = bool(m) and m[-1].strip().endswith("Unique samples: 1")
            elif name == "prefix":
                m = [l for l in text.splitlines() if "Unique samples" in l]
                rec["summary"] = m
                rec["ok"] = bool(m) and all(l.strip().endswith("Unique samples: 1") for l in m) and "✓✓✓" in text
            elif name == "radix_cache":
                rec["ok"] = "TEST PASSED" in text
                rec["summary"] = [l for l in text.splitlines() if "Difference" in l or "match" in l][-6:]
            else:
                try:
                    rec["verdict"] = json.loads((det / "cache_invariance.json").read_text())["verdict"]
                    rec["ok"] = all(rec["verdict"].values())
                except Exception as e:  # noqa: BLE001
                    rec["ok"], rec["error"] = False, repr(e)
            results["tests"][name] = rec
            print(f"=== {name}: ok={rec.get('ok')} {rec.get('summary') or rec.get('verdict')}", flush=True)
    except Exception as e:  # noqa: BLE001
        results["error"] = repr(e)
        print(f"!!! determinism tests failed: {e!r}\n--- server log tail ---\n{srv.tail()}", flush=True)
    finally:
        srv.stop()
        (det / "results.json").write_text(json.dumps(results, indent=1))
        runs_vol.commit()
    return _tar_bytes(det)


# Memory: evict1 (2026-11-07) summed to 35 GB resident at step 12 (scheduler 9 GB, tokenizer and
# detokenizer 6.6 GB each, client 1 GB) and the 32 GB container was killed twice; Modal re-ran it
# from the start (35 min lost, and orchestrate appended the restarted runs to the same records).
# IASERVE_OASIS_MEM_GB="request,limit" raises the container's RAM, e.g. "128,176" for a server with
# --enable-hierarchical-cache (its host KV pool is --hicache-ratio x the device pool, pinned).
_MEM = tuple(int(x) * 1024 for x in os.environ.get("IASERVE_OASIS_MEM_GB", "48,96").split(","))


@app.function(gpu=GPU, cpu=8.0, memory=(_MEM[0], _MEM[-1]), timeout=4 * 3600,
              volumes={HF_CACHE_DIR: hf_cache, RUNS_DIR: runs_vol}, secrets=secrets)
def run_pilot(spec: Dict[str, Any]) -> bytes:
    run_dir = Path(RUNS_DIR) / spec["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "spec.json").write_text(json.dumps(spec, indent=2))
    env_info = _environment_info(spec)
    (run_dir / "env.json").write_text(json.dumps(env_info, indent=2))
    print(json.dumps({k: v for k, v in env_info.items() if k != "nvidia_smi"}, indent=2), flush=True)
    t_all = time.time()
    timings: Dict[str, Any] = {}

    t0 = time.time()
    profiles_dir = _ensure_profiles(spec, run_dir, env_info)
    timings["profiles_s"] = round(time.time() - t0, 1)

    r = subprocess.run([sys.executable, "-m", "sglang.check_env"], capture_output=True, text=True, timeout=600)
    (run_dir / "sglang_check_env.txt").write_text(r.stdout + r.stderr)  # the upstream bug template asks for it
    plan = build_plan(spec, env_info, str(profiles_dir))
    plan["server"] = _adapt_flags(plan["server"], also=["export-metrics-to-file", "export-metrics-to-file-dir"])
    for b in plan["blocks"]:
        if b.get("server"):
            b["server"] = _adapt_flags(b["server"])
    plan_path = run_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1))
    pilot = run_dir / "pilot"
    pilot.mkdir(exist_ok=True)
    local = Path("/tmp") / f"mw_{spec['run_id']}"
    local.mkdir(parents=True, exist_ok=True)
    if spec.get("no_output_cache"):
        os.environ["MW_SGL_NO_OUTPUT_INSERT"] = "1"  # inherited by orchestrate.py's server (sglang_hooks)
    t0 = time.time()
    try:
        rc = _stream([sys.executable, "-c", ORCHESTRATE_WRAP, HARNESS, "--plan", str(plan_path), "--out", str(pilot)],
                     pilot / "orchestrate.log", env={"MW_LOCAL_DIR": str(local), "PROFILES_DIR": str(profiles_dir)},
                     cwd=HARNESS, tag="orchestrate")
    finally:
        runs_vol.commit()
    timings["orchestrate_s"] = round(time.time() - t0, 1)
    timings["orchestrate_rc"] = rc
    phases = []
    if (pilot / "phases.jsonl").exists():
        phases = [json.loads(x) for x in (pilot / "phases.jsonl").read_text().splitlines() if x.strip()]
    for ph in phases:
        print(f"=== phase {ph.get('block')}/{ph.get('name')}: ok={ph.get('ok')} skipped={ph.get('skipped')} "
              f"error={ph.get('error')} exit={ph.get('exit_codes')}", flush=True)
    for p in sorted(pilot.glob("*/sglang.log")):
        tail = "\n".join(p.read_text(errors="replace").splitlines()[-25:])
        print(f"--- {p} tail ---\n{tail}", flush=True)

    t0 = time.time()
    rc_an = _stream([CLIENT_PY, f"{HARNESS}/analyze.py", str(pilot)], pilot / "analyze.log", cwd=HARNESS, tag="analyze")
    timings["analyze_s"], timings["analyze_rc"] = round(time.time() - t0, 1), rc_an
    timings["prefetch_report_rc"] = _stream([CLIENT_PY, f"{HARNESS}/prefetch_report.py", str(pilot)],
                                            pilot / "prefetch_report.log", cwd=HARNESS, tag="prefetch")
    timings["group_reuse_rc"] = _stream([CLIENT_PY, f"{HARNESS}/group_reuse.py", str(pilot)],
                                        pilot / "group_reuse.log", cwd=HARNESS, tag="groups")
    rc_rc = _stream([sys.executable, f"{HARNESS}/rumour_check.py", str(pilot), "--out", str(run_dir / "rumour_check.json"),
                     *(["--keywords", spec["keywords"]] if spec.get("keywords") else [])],
                    run_dir / "rumour_check.log", cwd=HARNESS, tag="rumour")
    timings["rumour_check_rc"] = rc_rc
    _gzip_records(pilot)
    timings["total_s"] = round(time.time() - t_all, 1)
    (run_dir / "timings.json").write_text(json.dumps(timings, indent=1))
    runs_vol.commit()
    return _tar_bytes(run_dir)


# ----------------------------------------------------------------------------- local entrypoint
def _await(call: Any, what: str) -> Optional[bytes]:
    """Poll a spawned call until it returns; transient client errors are logged, never raised
    (raising from the local entrypoint cancels the remote input)."""
    import modal.exception

    print(f"=== {what}: spawned call {call.object_id}; the run survives this client", flush=True)
    t0 = time.time()
    while True:
        try:
            return call.get(timeout=60)
        except TimeoutError:
            print(f"... {what} running, {(time.time() - t0) / 60:.0f} min", flush=True)
        except (modal.exception.RemoteError, modal.exception.FunctionTimeoutError) as e:
            print(f"!!! {what} failed remotely: {e!r}", flush=True)
            return None
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001  network blip: keep polling
            print(f"... {what}: client error {type(e).__name__}: {e}; retrying in 30 s", flush=True)
            time.sleep(30)


def _print_reports(local: Path) -> None:
    rc = local / "rumour_check.json"
    if rc.exists():
        print(json.loads(rc.read_text()).get("report", ""))
    an = local / "pilot" / "analyze.log"
    if an.exists():
        print("\n--- analyze.py ---\n" + "\n".join(an.read_text().splitlines()[-12:]))
    tm = local / "timings.json"
    if tm.exists():
        print(f"\ntimings: {tm.read_text()}")
    res = local / "determinism" / "results.json"
    if res.exists():
        r = json.loads(res.read_text())
        print(json.dumps({k: v for k, v in r.items() if k != "tests"}, indent=1))
        for name, rec in r.get("tests", {}).items():
            print(f"{name:18} ok={rec.get('ok')} {rec.get('summary') or rec.get('verdict') or rec.get('error') or ''}")


def _fetch(run_id: str, out_root: Path) -> Path:
    local = out_root / run_id
    print(f"=== pulling volume iaserve-runs/{run_id} -> {local}", flush=True)
    subprocess.run(["modal", "volume", "get", "--force", "iaserve-runs", run_id, str(out_root)], check=False)
    return local


@app.local_entrypoint()
def main(
    smoke: bool = False,
    run_id: str = "",
    agents: int = 30,
    steps: int = 8,
    warmup_steps: int = 3,
    branches: str = "ctrl,b1",
    seed_text: str = RUMOUR,
    warmup_text: str = NEUTRAL,
    n_personas: int = 48,
    persona_seed: int = 7,
    embedder: str = "BAAI/bge-m3",
    profiles_from: str = "",
    context_length: int = 65536,
    deterministic: bool = True,
    keywords: str = KEYWORDS,
    concurrent: bool = True,
    radix_cache: bool = True,
    determinism_tests: bool = False,
    fetch: bool = False,
    server_extra: str = "",
    no_output_cache: bool = False,
    blocks: str = "",
    arms: str = "",
    follow_graph: str = "none",
    follow_feed: str = "",
) -> None:
    run_id = run_id or time.strftime("rumour_%Y%m%d_%H%M%S")
    spec = {
        "run_id": run_id, "agents": agents, "steps": steps, "warmup_steps": warmup_steps,
        "branches": [b.strip() for b in branches.split(",") if b.strip()],
        "seed_text": seed_text, "warmup_text": warmup_text, "n_personas": n_personas,
        "persona_seed": persona_seed, "embedder": embedder, "profiles_from": profiles_from,
        "context_length": context_length, "deterministic": deterministic, "keywords": keywords,
        "concurrent": concurrent, "radix_cache": radix_cache, "gpu": GPU,
        "server_extra": _parse_flags(server_extra),
        "no_output_cache": no_output_cache,
        # --arms: the arms of every block, in order (_parse_arms); default: iso_int then k<K>_int
        "arms": arms,
        # --blocks: one server per block, each with its own flags on top of the plan's (e.g.
        # "lru;mru:radix-eviction-policy=mru"); every block runs the same arms
        "blocks": _parse_blocks(blocks),
        "base_image": BASE_IMAGE, "model": MODEL,
        # --follow-graph: follows seeded into the warm-up world (follow_graph.py); with one, the
        # in-network feed defaults to newest-first (--follow-feed recent), else a new followee
        # post rarely reaches it (world.set_follow_feed)
        "follow_graph": follow_graph,
        "follow_feed": follow_feed or ("recent" if follow_graph != "none" else "likes"),
    }
    if arms:  # a typo in --arms should fail here, not after the container has booted
        _parse_arms(arms, spec["branches"], "w")
    if follow_graph != "none":  # so should a bad --follow-graph
        import importlib.util
        fg_spec = importlib.util.spec_from_file_location("follow_graph", HARNESS_LOCAL / "follow_graph.py")
        fg = importlib.util.module_from_spec(fg_spec)
        fg_spec.loader.exec_module(fg)
        fg.parse_spec(follow_graph)
        if spec["follow_feed"] not in ("likes", "recent"):
            raise SystemExit(f"--follow-feed {spec['follow_feed']!r}: likes or recent")
    if smoke:
        res = smoke_check.remote(spec)
        print(json.dumps({k: v for k, v in res["env"].items() if k != "nvidia_smi"}, indent=2))
        print(json.dumps(res["checks"], indent=2, default=str))
        bad = [k for k, v in res["checks"].items() if (isinstance(v, str) and v.startswith("FAIL")) or v is False]
        if bad:
            raise SystemExit(f"smoke check failed: {bad}")
        print("smoke check passed")
        return
    out_root = REPO / "runs" / "modal"
    out_root.mkdir(parents=True, exist_ok=True)
    local = out_root / run_id
    if fetch:
        _print_reports(_fetch(run_id, out_root))
        return
    print(f"spec: {json.dumps(spec)}")
    if determinism_tests:
        data = _await(run_determinism_tests.spawn(spec), f"determinism tests {run_id}")
        if data is None:
            _print_reports(_fetch(run_id, out_root))
            return
        local.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            tf.extractall(local, filter="data")
        _print_reports(local)
        print(f"\nresults copied to {local / 'determinism'}")
        return
    data = _await(run_pilot.spawn(spec), f"pilot {run_id}")
    if data is None:
        _print_reports(_fetch(run_id, out_root))
        print(f"partial results (if any) in {local}; resume with: modal run --detach scripts/modal_oasis.py --run-id {run_id}")
        return
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(out_root, filter="data")
    _print_reports(local)
    print(f"\nresults copied to {local}")
