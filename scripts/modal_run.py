#!/usr/bin/env python3
"""Run the engine on a Modal GPU: image bring-up, Track A overlap numbers, SIBLING equivalence.

    modal run scripts/modal_run.py --smoke                  # pull the image, import the engine, parse configs
    modal run scripts/modal_run.py                          # full suite: plain phase, Track A, SIBLING phase
    modal run scripts/modal_run.py --agents 10 --steps 2 --phases plain
    modal run --detach scripts/modal_run.py --run-id suite7 --policy prefix,ngram   # one SIBLING phase per policy
    IASERVE_MODAL_GPU=A100-40GB modal run scripts/modal_run.py --num-steps 8 --policy ngram

Results land in the Modal volume ``iaserve-runs`` under ``<run_id>/`` and are copied back to
``runs/modal/<run_id>/``: ``suite.json`` (the cross-run report), one directory per run with
``summary.json`` and ``branch_*.jsonl``, ``track_a/`` (overlap tables and plots) and the server
logs.

Phases (each launches the engine once with a config from ``configs/server``):

* ``plain``    target-only server. Runs: ``plain_seq`` (reference outputs, Track A donor and
               receiver logs), ``plain_seq_rep`` (identical replicate: timing and output noise floor),
               ``plain_seq_c4`` (same workload at concurrency 4, the batch-composition noise floor
               for output equality), ``plain_sdf`` and ``plain_sdf_exact_cache`` (step-donor-first
               scheduling without / with the client-side exact cache).
* ``sibling``  ``--speculative-algorithm SIBLING``, one phase per ``--policy`` entry (named
               ``sibling`` for a single policy, ``sibling_<policy>`` for several). Runs:
               ``<tag>_nolineage_seq`` (no drafts: the verify path alone must reproduce the reference),
               ``<tag>_lineage_seq`` (branches 1..n draft from branch 0 after it finishes) and its
               replicate ``<tag>_lineage_seq_rep``, and ``<tag>_lineage_sdf`` (donor-first per step).

Every run is compared to the reference run's outputs per (branch, agent, step).

A suite is resumable: re-running with the same ``--run-id`` reuses every run that already has a
``summary.json`` on the volume (pass ``--rerun`` to redo them). If the remote call dies, the
partial results are pulled from the volume into ``runs/modal/<run_id>/``.

The image is the official SGLang release image for the fork's upstream version. The vendored
engine is mounted at ``/repo`` and put first on ``PYTHONPATH``, so it shadows the sglang bundled
with the image and engine edits need no image rebuild. Model weights are cached in the volume
``iaserve-hf-cache``.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

REPO = Path(__file__).resolve().parents[1]
APP_NAME = "iaserve"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GPU = os.environ.get("IASERVE_MODAL_GPU", "L4")
BASE_IMAGE = os.environ.get("IASERVE_SGLANG_IMAGE", "lmsysorg/sglang:v0.5.2rc1-cu126")
HF_SECRET = os.environ.get("IASERVE_HF_SECRET", "huggingface")  # set to "" to skip
REMOTE_REPO = "/repo"
HF_CACHE_DIR = "/root/.cache/huggingface"
RUNS_DIR = "/runs"
PORT = 8001
IGNORE = ["**/__pycache__", "**/*.pyc", "**/*.pyo", "**/.pytest_cache", "**/*.egg-info"]

image = (
    modal.Image.from_registry(BASE_IMAGE)
    .pip_install("httpx>=0.27", "matplotlib>=3.8", "pyyaml")
    .env(
        {
            "PYTHONPATH": f"{REMOTE_REPO}/engine/kvflow/python:{REMOTE_REPO}",
            "HF_HOME": HF_CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(REPO / "engine" / "kvflow" / "python", f"{REMOTE_REPO}/engine/kvflow/python", ignore=IGNORE)
    .add_local_dir(REPO / "iaserve", f"{REMOTE_REPO}/iaserve", ignore=IGNORE)
    .add_local_dir(REPO / "configs", f"{REMOTE_REPO}/configs", ignore=IGNORE)
)
hf_cache = modal.Volume.from_name("iaserve-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("iaserve-runs", create_if_missing=True)
secrets = [modal.Secret.from_name(HF_SECRET)] if HF_SECRET else []
app = modal.App(APP_NAME, image=image)

PLAIN_CONFIG = "configs/server/dev_qwen2.5-1.5b.yaml"
SIBLING_CONFIG = "configs/server/dev_sibling_qwen2.5-1.5b.yaml"
REFERENCE_RUN = "plain_seq"


# ----------------------------------------------------------------------------- plan (local side)
def build_plan(
    *,
    run_id: str,
    model: str,
    branches: List[str],
    agents: int,
    steps: int,
    max_tokens: int,
    concurrency: int,
    phases: List[str],
    num_steps: int,
    policy: str,
    seed: int,
) -> Dict[str, Any]:
    unknown = set(phases) - {"plain", "sibling"}
    if unknown:
        raise SystemExit(f"unknown phases {sorted(unknown)}; choose from plain,sibling")
    policies = [p.strip() for p in policy.split(",") if p.strip()]
    if "sibling" in phases and not policies:
        raise SystemExit("--policy needs at least one SIBLING draft policy (prefix, position, ngram)")
    plan_phases: List[Dict[str, Any]] = []
    if "plain" in phases:
        plan_phases.append(
            {
                "name": "plain",
                "config": PLAIN_CONFIG,
                "extra_args": [],
                "runs": [
                    {"name": "plain_seq", "mode": "sequential"},
                    # Back-to-back replicate of the reference: the timing and output-equality noise
                    # floor under identical settings on the same server.
                    {"name": "plain_seq_rep", "mode": "sequential"},
                    {"name": "plain_seq_c4", "mode": "sequential", "concurrency": 4},
                    {"name": "plain_sdf", "mode": "step-donor-first"},
                    {"name": "plain_sdf_exact_cache", "mode": "step-donor-first", "exact_cache": True},
                ],
                "analyze": [{"run": "plain_seq", "donor": 0, "receivers": list(range(1, len(branches)))}],
            }
        )
    if "sibling" in phases:
        # One server launch per draft policy, all in the same container, so the policies are
        # compared on the same GPU instance (between-container spread on L4 was 15-20%).
        for pol in policies:
            tag = "sibling" if len(policies) == 1 else f"sibling_{pol}"
            plan_phases.append(
                {
                    "name": tag,
                    "config": SIBLING_CONFIG,
                    "extra_args": ["--speculative-num-steps", str(num_steps), "--sibling-draft-policy", pol],
                    "runs": [
                        {"name": f"{tag}_nolineage_seq", "mode": "sequential", "push_lineage": False},
                        {"name": f"{tag}_lineage_seq", "mode": "sequential", "push_lineage": True},
                        {"name": f"{tag}_lineage_seq_rep", "mode": "sequential", "push_lineage": True},
                        {"name": f"{tag}_lineage_sdf", "mode": "step-donor-first", "push_lineage": True},
                    ],
                }
            )
    return {
        "run_id": run_id,
        "model": model,
        "branches": branches,
        "agents": agents,
        "steps": steps,
        "max_tokens": max_tokens,
        "concurrency": concurrency,
        "seed": seed,
        "num_steps": num_steps,
        "policy": policy,
        "reference": REFERENCE_RUN,
        "phases": plan_phases,
        "gpu": GPU,
        "base_image": BASE_IMAGE,
    }


# ----------------------------------------------------------------------------- container helpers
def _nvidia_smi(args: Optional[List[str]] = None) -> str:
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", *(args or [])], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # pragma: no cover - environment dependent
        return f"nvidia-smi unavailable: {e!r}"


def _gpu_mem_used_mib() -> float:
    out = _nvidia_smi(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
    try:
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def _environment_info() -> Dict[str, Any]:
    import importlib.metadata as md

    info: Dict[str, Any] = {
        "base_image": BASE_IMAGE,
        "gpu_requested": GPU,
        "python": sys.version.split()[0],
        "executable": sys.executable,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        info["gpu_mem_gib"] = (
            round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None
        )
    except Exception as e:
        info["torch"] = f"FAIL: {e!r}"
    try:
        import sglang

        info["sglang_file"] = sglang.__file__
        info["sglang_version"] = getattr(sglang, "__version__", None)
        info["engine_shadowed"] = str(sglang.__file__).startswith(REMOTE_REPO)
    except Exception as e:
        info["sglang_file"] = f"FAIL: {e!r}"
    for pkg in ("sgl-kernel", "flashinfer-python", "transformers", "torch", "modal", "httpx"):
        try:
            info[f"pkg:{pkg}"] = md.version(pkg)
        except md.PackageNotFoundError:
            info[f"pkg:{pkg}"] = None
    info["nvidia_smi"] = _nvidia_smi()
    return info


class _Server:
    """The vendored engine as a subprocess (its own session, so the whole tree can be killed)."""

    def __init__(self, config: str, log_path: Path, extra_args: List[str], port: int = PORT):
        self.config = config
        self.log_path = log_path
        self.extra_args = list(extra_args)
        self.port = port
        self.proc = None
        self._log = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> None:
        import subprocess

        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--config",
            str(Path(REMOTE_REPO) / self.config),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            *self.extra_args,
        ]
        print(f"=== launching: {' '.join(cmd)}", flush=True)
        self._log = open(self.log_path, "ab")
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=REMOTE_REPO,
            env={**os.environ, "SIBLING_LOG_INTERVAL": "50"},
        )

    def tail(self, n: int = 80) -> str:
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()
        except FileNotFoundError:
            return ""
        return "\n".join(lines[-n:])

    def wait_ready(self, timeout_s: float = 1500) -> Dict[str, Any]:
        import httpx

        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with code {self.proc.returncode}\n--- log tail ---\n{self.tail()}")
            try:
                if httpx.get(f"{self.url}/health", timeout=5).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() - t0 > timeout_s:
                raise RuntimeError(f"server not ready after {timeout_s:.0f}s\n--- log tail ---\n{self.tail()}")
            time.sleep(3)
        for _ in range(60):  # sglang's own warmup request precedes "fired up"
            if "fired up" in self.tail(200):
                break
            time.sleep(2)
        print(f"=== server ready after {time.time() - t0:.0f}s", flush=True)
        return httpx.get(f"{self.url}/get_server_info", timeout=60).json()

    def stop(self) -> None:
        import signal
        import subprocess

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
        for _ in range(30):  # let the driver release the memory before the next phase
            if _gpu_mem_used_mib() < 1024:
                break
            time.sleep(2)
        print("=== server stopped", flush=True)


def _run_counts(run_out: Path, n_branches: int) -> Dict[str, Any]:
    # One record per (branch, agent, step); ``duplicate_records`` > 0 means the directory still
    # held an interrupted attempt's records (two resumed runs of suite5/suite6 did, which inflated
    # their tok/s until the runner learned to clear a run directory before writing to it).
    from iaserve.bench.compare import run_counts

    return run_counts(run_out, n_branches)


def _compact(summary: Dict[str, Any], run_out: Path, n_branches: int) -> Dict[str, Any]:
    counts = _run_counts(run_out, n_branches)
    wall = summary["wall_total_s"]
    gpu = summary.get("gpu") or {}
    return {
        "wall_total_s": wall,
        "branch_wall_s": summary["branch_wall_s"],
        "throughput_tok_s": (counts["completion_tokens"] / wall) if wall else None,
        "gpu": {k: gpu.get(k) for k in ("peak_mem_mib", "mean_util_pct", "gpu_seconds", "busy_gpu_seconds")},
        "sibling": summary.get("sibling_stats_delta"),
        "exact_cache": summary.get("exact_cache"),
        "output_equality_vs_branch_0": summary.get("output_equality_vs_branch_0"),
        **counts,
    }


def _track_a(run_dir: Path, plan: Dict[str, Any], spec: Dict[str, Any]) -> Dict[str, Any]:
    from iaserve.overlap import analyze as overlap_analyze

    run = run_dir / spec["run"]
    out: Dict[str, Any] = {}
    for r in spec["receivers"]:
        label = f"b{spec['donor']}_vs_b{r}"
        out_dir = run_dir / "track_a" / label
        argv = [
            "--donor", str(run / f"branch_{spec['donor']}.jsonl"),
            "--receiver", str(run / f"branch_{r}.jsonl"),
            "--tokenizer", plan["model"],
            "--out", str(out_dir),
            "--plot",
        ]
        print(f"=== track A {label}: {' '.join(argv)}", flush=True)
        try:
            overlap_analyze.main(argv)
            summary = json.loads((out_dir / "summary.json").read_text())
            out[label] = {"populations": summary["populations"], "per_step": summary["per_step"]}
        except Exception as e:
            out[label] = {"error": repr(e)}
            print(f"!!! track A {label} failed: {e!r}", flush=True)
    return out


def _cross_run_equality(run_dir: Path, results: Dict[str, Any], reference: str, n_branches: int, model: str) -> None:
    from iaserve.bench.compare import _outputs, equality_report
    from iaserve.overlap.metrics import lcp_len

    if reference not in results or results[reference].get("error"):
        print(f"!!! reference run {reference} missing or failed; skipping cross-run equality", flush=True)
        return
    tok = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model)
    except Exception as e:  # pragma: no cover - environment dependent
        print(f"warning: tokenizer unavailable for mismatch depth ({e!r})", flush=True)
    ref = _outputs(run_dir / reference, n_branches)
    for name, res in results.items():
        if res.get("error"):
            continue
        other = _outputs(run_dir / name, n_branches)
        rep = equality_report(ref, other)
        mism = [k for k in ref if k in other and ref[k] != other[k]]
        if tok is not None and mism:
            lcps, lens = [], []
            for k in mism:
                a = tok.encode(ref[k], add_special_tokens=False)
                b = tok.encode(other[k], add_special_tokens=False)
                lcps.append(lcp_len(a, b))
                lens.append(len(a))
            rep["mismatch_mean_lcp_tokens"] = sum(lcps) / len(lcps)
            rep["mismatch_mean_ref_len_tokens"] = sum(lens) / len(lens)
        res["outputs_vs_reference"] = rep


def _tar_bytes(run_dir: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(run_dir, arcname=run_dir.name)
    return buf.getvalue()


# ----------------------------------------------------------------------------- remote functions
@app.function(gpu=GPU, timeout=30 * 60, volumes={HF_CACHE_DIR: hf_cache, RUNS_DIR: runs_vol}, secrets=secrets)
def smoke_check() -> Dict[str, Any]:
    import importlib

    info = _environment_info()
    checks: Dict[str, Any] = {}
    for mod in (
        "sglang.srt.speculative.sibling_chain",
        "sglang.srt.speculative.sibling_registry",
        "sglang.srt.speculative.sibling_worker",
        "sglang.srt.managers.scheduler",
        "sglang.srt.entrypoints.http_server",
        "iaserve.sim.run_branches",
        "iaserve.overlap.analyze",
    ):
        try:
            importlib.import_module(mod)
            checks[mod] = "ok"
        except Exception as e:
            checks[mod] = f"FAIL: {e!r}"
    for name, cfg in (("plain", PLAIN_CONFIG), ("sibling", SIBLING_CONFIG)):
        try:
            from sglang.srt.server_args import prepare_server_args

            sa = prepare_server_args(["--config", f"{REMOTE_REPO}/{cfg}"])
            checks[f"server_args:{name}"] = {
                k: getattr(sa, k, None)
                for k in (
                    "model_path",
                    "speculative_algorithm",
                    "speculative_num_steps",
                    "speculative_num_draft_tokens",
                    "speculative_eagle_topk",
                    "sibling_draft_policy",
                    "disable_cuda_graph",
                    "disable_overlap_schedule",
                    "attention_backend",
                    "max_running_requests",
                    "enable_hierarchical_cache",
                )
            }
        except Exception as e:
            checks[f"server_args:{name}"] = f"FAIL: {e!r}"
    return {"env": info, "checks": checks}


@app.function(gpu=GPU, timeout=4 * 3600, volumes={HF_CACHE_DIR: hf_cache, RUNS_DIR: runs_vol}, secrets=secrets)
def run_suite(plan: Dict[str, Any]) -> bytes:
    import asyncio
    import traceback

    from iaserve.sim.run_branches import ExperimentConfig, run_experiment

    run_dir = Path(RUNS_DIR) / plan["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    env_info = _environment_info()
    (run_dir / "env.json").write_text(json.dumps(env_info, indent=2))
    print(json.dumps({k: v for k, v in env_info.items() if k != "nvidia_smi"}, indent=2), flush=True)
    if env_info.get("engine_shadowed") is False:
        raise RuntimeError(f"vendored engine is not first on PYTHONPATH: sglang at {env_info.get('sglang_file')}")

    n_branches = len(plan["branches"])
    results: Dict[str, Any] = {}
    phases_out: Dict[str, Any] = {}
    track_a: Dict[str, Any] = {}
    t_suite = time.time()
    for phase in plan["phases"]:
        pname = phase["name"]
        server = _Server(phase["config"], run_dir / f"server_{pname}.log", phase.get("extra_args", []))
        phase_rec: Dict[str, Any] = {"config": phase["config"], "extra_args": phase.get("extra_args", [])}
        phases_out[pname] = phase_rec
        try:
            t0 = time.time()
            server.start()
            info = server.wait_ready()
            phase_rec["startup_s"] = time.time() - t0
            phase_rec["server_args"] = {
                k: info.get(k)
                for k in (
                    "model_path", "speculative_algorithm", "speculative_num_steps", "speculative_num_draft_tokens",
                    "sibling_draft_policy", "attention_backend", "disable_cuda_graph", "enable_hierarchical_cache",
                    "max_running_requests", "max_total_num_tokens", "version",
                )
            }
            hf_cache.commit()
            # Warm the server before anything is timed: the first requests after start pay for
            # flashinfer JIT compilation and other lazy initialisation (the first measured run of
            # the first suite ran at less than half the throughput of the later ones).
            warm = ExperimentConfig(
                server=server.url, model=plan["model"], out=run_dir / f"warmup_{pname}",
                branches=list(plan["branches"]), agents=min(4, plan["agents"]), steps=1,
                max_tokens=plan["max_tokens"], seed=plan["seed"], mode="sequential",
                flush_cache=True, concurrency=plan["concurrency"],
            )
            t0 = time.time()
            asyncio.run(run_experiment(warm))
            phase_rec["warmup_s"] = time.time() - t0
            print(f"=== [{pname}] warmup done in {phase_rec['warmup_s']:.1f}s", flush=True)
            for run in phase["runs"]:
                rname = run["name"]
                cfg = ExperimentConfig(
                    server=server.url,
                    model=plan["model"],
                    out=run_dir / rname,
                    branches=list(plan["branches"]),
                    agents=plan["agents"],
                    steps=plan["steps"],
                    max_tokens=plan["max_tokens"],
                    seed=plan["seed"],
                    mode=run["mode"],
                    push_lineage=bool(run.get("push_lineage", False)),
                    flush_cache=True,
                    concurrency=int(run.get("concurrency", plan["concurrency"])),
                    exact_cache=bool(run.get("exact_cache", False)),
                )
                print(
                    f"=== [{pname}] run {rname}: mode={cfg.mode} concurrency={cfg.concurrency} "
                    f"lineage={cfg.push_lineage} exact_cache={cfg.exact_cache}",
                    flush=True,
                )
                prior = cfg.out / "summary.json"
                if prior.exists() and not plan.get("rerun"):
                    # Resume: an earlier invocation with this run_id already completed this run.
                    summary = json.loads(prior.read_text())
                    results[rname] = {"phase": pname, **_compact(summary, cfg.out, n_branches), "resumed": True}
                    print(f"=== [{pname}] {rname} reused from an earlier invocation", flush=True)
                    continue
                t0 = time.time()
                try:
                    summary = asyncio.run(run_experiment(cfg))
                    results[rname] = {"phase": pname, **_compact(summary, cfg.out, n_branches), "elapsed_s": time.time() - t0}
                    print(f"=== [{pname}] {rname} done in {time.time() - t0:.1f}s", flush=True)
                except Exception as e:
                    results[rname] = {"phase": pname, "error": repr(e), "traceback": traceback.format_exc()}
                    print(f"!!! [{pname}] {rname} failed: {e!r}\n--- server log tail ---\n{server.tail()}", flush=True)
                    if server.proc.poll() is not None:
                        break  # the server died; the rest of this phase cannot run
                finally:
                    runs_vol.commit()
            for spec in phase.get("analyze", []):
                if results.get(spec["run"], {}).get("error"):
                    continue
                track_a.update(_track_a(run_dir, plan, spec))
        except Exception as e:
            phase_rec["error"] = repr(e)
            print(f"!!! phase {pname} failed: {e}", flush=True)
        finally:
            server.stop()
            runs_vol.commit()

    _cross_run_equality(run_dir, results, plan["reference"], n_branches, plan["model"])
    suite = {
        "run_id": plan["run_id"],
        "plan": plan,
        "env": {k: v for k, v in env_info.items() if k != "nvidia_smi"},
        "phases": phases_out,
        "results": results,
        "track_a": track_a,
        "suite_wall_s": time.time() - t_suite,
    }
    (run_dir / "suite.json").write_text(json.dumps(suite, indent=2, default=str))
    runs_vol.commit()
    return _tar_bytes(run_dir)


# ----------------------------------------------------------------------------- local entrypoint
def _fmt(x: Any, nd: int = 1) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def print_suite(suite: Dict[str, Any]) -> None:
    ref = suite["plan"]["reference"]
    print(f"\nrun_id={suite['run_id']} gpu={suite['env'].get('gpu')} suite_wall={_fmt(suite.get('suite_wall_s'))}s")
    for pname, ph in suite["phases"].items():
        extra = f" error={ph['error']}" if ph.get("error") else ""
        print(f"phase {pname}: {ph['config']} {' '.join(ph.get('extra_args', []))} startup={_fmt(ph.get('startup_s'))}s warmup={_fmt(ph.get('warmup_s'))}s{extra}")
    hdr = f"{'run':28} {'wall_s':>7} {'tok/s':>7} {'peakMiB':>8} {'vs ' + ref:>14} {'acc/req':>8} {'acc%':>6} {'drafted':>8}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in suite["results"].items():
        if r.get("error"):
            print(f"{name:28} ERROR {r['error'][:90]}")
            continue
        eq = r.get("outputs_vs_reference") or {}
        eq_s = f"{eq.get('mismatched', '-')}/{eq.get('compared', '-')} mism" if eq else "-"
        sib = (r.get("sibling") or {}).get("stats") or {}
        acc = sib.get("accepted_per_verified_req")
        rate = sib.get("draft_acceptance_rate")
        print(
            f"{name:28} {_fmt(r.get('wall_total_s')):>7} {_fmt(r.get('throughput_tok_s'), 0):>7} "
            f"{_fmt((r.get('gpu') or {}).get('peak_mem_mib', {}).get('0') if isinstance((r.get('gpu') or {}).get('peak_mem_mib'), dict) else None, 0):>8} "
            f"{eq_s:>14} {_fmt(acc, 2):>8} {_fmt(rate * 100 if isinstance(rate, (int, float)) else None):>6} {_fmt(sib.get('drafted_tokens')):>8}"
        )
    for label, ta in suite.get("track_a", {}).items():
        if ta.get("error"):
            print(f"track A {label}: ERROR {ta['error']}")
            continue
        pops = ta["populations"]
        for pop in ("input_identical", "input_changed"):
            p = pops.get(pop) or {}
            if not p.get("n"):
                continue
            print(
                f"track A {label} {pop:16} n={p['n']:<4} exact={_fmt(p.get('exact_match_frac'), 3)} "
                f"lcp={_fmt(p.get('mean_lcp'))} prefix_k5 acc/fwd={_fmt(p.get('mean_prefix_k5_accepted_per_forward'), 2)} "
                f"reduction prefix={_fmt(p.get('mean_prefix_k5_forward_reduction'), 3)} ngram={_fmt(p.get('mean_ngram_k5_forward_reduction'), 3)}"
            )


@app.local_entrypoint()
def main(
    smoke: bool = False,
    agents: int = 30,
    steps: int = 4,
    max_tokens: int = 96,
    concurrency: int = 32,
    branches: str = "baseline,warning_label,remove_post",
    phases: str = "plain,sibling",
    num_steps: int = 5,
    policy: str = "prefix",
    model: str = MODEL,
    seed: int = 0,
    run_id: str = "",
    rerun: bool = False,
) -> None:
    if smoke:
        res = smoke_check.remote()
        env = res["env"]
        print(json.dumps({k: v for k, v in env.items() if k != "nvidia_smi"}, indent=2))
        print(env.get("nvidia_smi", ""))
        print(json.dumps(res["checks"], indent=2, default=str))
        bad = [k for k, v in res["checks"].items() if isinstance(v, str) and v.startswith("FAIL")]
        if bad or env.get("engine_shadowed") is False:
            raise SystemExit(f"smoke check failed: {bad or 'engine not shadowed'}")
        print("smoke check passed")
        return

    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    plan = build_plan(
        run_id=run_id,
        model=model,
        branches=[b.strip() for b in branches.split(",") if b.strip()],
        agents=agents,
        steps=steps,
        max_tokens=max_tokens,
        concurrency=concurrency,
        phases=[p.strip() for p in phases.split(",") if p.strip()],
        num_steps=num_steps,
        policy=policy,
        seed=seed,
    )
    plan["rerun"] = rerun
    print(f"plan: {json.dumps({k: v for k, v in plan.items() if k != 'phases'})}")
    print(f"phases: {[p['name'] for p in plan['phases']]}; runs: {[r['name'] for p in plan['phases'] for r in p['runs']]}")
    out_root = REPO / "runs" / "modal"
    out_root.mkdir(parents=True, exist_ok=True)
    local = out_root / run_id
    try:
        data = run_suite.remote(plan)
    except Exception as e:
        # The container was cancelled or crashed. Everything committed so far is on the volume;
        # pull it so the partial runs are inspectable, then re-run with the same --run-id to resume.
        import subprocess

        print(f"!!! remote suite failed: {e!r}\n    pulling partial results from volume iaserve-runs/{run_id}", flush=True)
        subprocess.run(["modal", "volume", "get", "--force", "iaserve-runs", run_id, str(out_root)], check=False)
        print(f"partial results (if any) in {local}; resume with: modal run --detach scripts/modal_run.py --run-id {run_id}")
        raise SystemExit(1)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
        tf.extractall(out_root, filter="data")
    suite = json.loads((local / "suite.json").read_text())
    print_suite(suite)
    print(f"\nresults copied to {local}")
