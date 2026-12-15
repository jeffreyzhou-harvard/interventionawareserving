"""Run MAC replication jobs (job.sh, unchanged logic) on Modal: one A100 80 GB container per server setup.

Built for the repost probe (README, "Replication status and plan"): which server setup makes benign agents
repost as rarely as the paper's? Every setup runs the same MAC code (b6daeff + mac.patch), inputs and
configs; only the server differs:

  setup  vLLM          --generation-config                 prefix caching   ports per run
  A1     0.8.5.post1   vllm (no model defaults; jobs 1-4)  on               1 (jobs 1-4)
  A20    0.8.5.post1   vllm                                on               20
  B1     0.8.5.post1   auto (0.8 default: rep. pen. 1.05)  on               1
  B20    0.8.5.post1   auto                                on               20
  C1     0.7.3         not set (0.7.3 default: none)       not set (off)    1
  C20    0.7.3         not set                             not set (off)    20
  B40    0.8.5.post1   auto, --max-num-seqs 48             on               40
  B40K   B40 + vllm_hooks/kv_keep.py keep-opening (B20K is B20 + the same hook)

20 ports per run is the authors' deploy layout (utils/scripts/run_vllm-1.sh forwards 20 ports to one
vLLM); MAC starts one inference thread per port. One GPU per container, vLLM at GPU_UTIL beside the runs'
twhin-bert (job 1's layout).

  modal run --detach replication/mac/modal_mac.py --setups A20,B20,C20,A1 \\
      --run-spec decentral_nodefense:r1,decentral_nodefense:r2 --steps 25
  modal run replication/mac/modal_mac.py --fetch <run-id>        # small files to results/modal_<run-id>/
  modal run replication/mac/modal_mac.py --run-id fork1 --fork-report fork1/B20S2_fork1g0,fork1r/B20S2_fork1rg0 \
      --independent full_b20b,full_b20c   # fork_report.py on the volume's full records -> results/fork_report_fork1.txt
  --run-spec 'a:r1,b:r1|a:r2,b:r2' runs each |-separated group in its own container (job <run-id>g<k>)
  modal run --detach replication/mac/modal_mac.py --flag-probe sample.json.gz --setups A20,B20,C20
      # flag_probe.py's paired prompts (with and without the de-bunking flag) against each setup; no simulation
  Forks (job.sh, RUN_SPEC items cond:rep@parent; setup B20S2): --conc 2 keeps two runs going while forks wait for
  their parent's snapshot, e.g.
      --setups B20S2 --steps 100 --conc 2 --run-spec 'decentral_nodefense:r1,decentral_debunking:r1a@decentral_nodefense_r1,decentral_nodefense:r1b@decentral_nodefense_r1,decentral_debunking:r1c@decentral_nodefense_r1'
  --stub runs the same job on a CPU container against stub_server.py (no GPU, no model): a test of the scripts.
  --env K=V,K2=V2 passes further job.sh settings (e.g. MAC_STABLE_IDS=1).

Full outputs (calls.jsonl.gz etc.) stay on the iaserve-runs volume under mac/<run-id>/<setup>_<run-id>/;
the small files (npy, steps, done, configs, env, meta, summary, vllm.log) are also written to
replication/mac/results/modal_<run-id>/ when the local entrypoint is still attached at the end.
"""
import io
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "iaserve-mac"
# MAC_MODAL_GPUS=2: jobs 2-4's layout (vLLM alone on one GPU at 0.9, the runs' twhin-bert on the other). With one GPU
# (default) they share it at GPU_UTIL, and three runs' twhin-bert passes beside vLLM at 0.6 can run out of memory
# (probe25 C20 r3, step 12), as five did in Cannon job 1.
NGPU = int(os.environ.get("MAC_MODAL_GPUS", "1"))
GPU = os.environ.get("IASERVE_MODAL_GPU", "A100-80GB") + (f":{NGPU}" if NGPU > 1 else "")
MAC_REV = "b6daeff24883a4c253858c4dab3261383f888243"
HF_DIR, RUNS_DIR = "/hf-cache", "/runs"
REPO = "/root/repo"                      # job.sh runs from the repo root (replication/mac relative)
MAC_SRC, MAC_ENV, TIKTOKEN = "/opt/mac/src", "/opt/mac/envs/mac-client", "/opt/mac/tiktoken"
MAC_SRC_S2 = "/opt/mac/src_s2"           # the same MAC commit with mac_s2.patch (setups ending in S2)
VLLM_ENV = "/opt/mac/envs/vllm"
MODELS = ("Qwen/Qwen2.5-7B-Instruct", "Twitter/twhin-bert-base")

SETUPS = {
    "A1": dict(vllm="0.8.5.post1", gencfg="vllm", prefix="1", ports=1),
    "A20": dict(vllm="0.8.5.post1", gencfg="vllm", prefix="1", ports=20),
    "B1": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=1),
    "B20": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=20),
    "B20K": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=20, keep="opening"),   # B20 + kv_keep.py
    "B20R": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=20, keep="reused"),
    # mac_opt_predict.py (2026-12-12): 40 threads per run keep the server above 30 requests in flight while the
    # other run is in its recommender or reflection phase; --max-num-seqs 48 caps what runs at once.
    "B40": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=40, max_seqs=48),
    "B40K": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=40, max_seqs=48, keep="opening"),
    # B20 on mac_s2.patch with seeded draws and ordered apply (job.sh: MAC_PATCH, MAC_KEYED_RNG, MAC_ORDERED_APPLY)
    "B20S2": dict(vllm="0.8.5.post1", gencfg="auto", prefix="1", ports=20, s2=True),
    "C1": dict(vllm="0.7.3", gencfg="none", prefix="0", ports=1),
    "C20": dict(vllm="0.7.3", gencfg="none", prefix="0", ports=20),
}
# transformers per vLLM: 4.51.3 as in setup.sh for 0.8.5; 4.49.0 for 0.7.3 (current at its release).
VLLM_TRANSFORMERS = {"0.8.5.post1": "4.51.3", "0.7.3": "4.49.0"}
SMALL_SKIP = ("calls.jsonl.gz", "channel.jsonl.gz", "sim.db", "/state/", "/log/", "/vllm_req/", "/partial/",
              "vllm_metrics.prom", "host.txt", "gpu_procs.csv", "stdout.log",   # stdout.log: ~200 MB per 25 steps
              "/forks/")                                                         # fork snapshots (state and DB)
HEAD_ONLY = {"vllm.log": 400}   # start-up lines (version, args, generation config); the rest is access logs


def _client_image():
    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "curl", "procps", "ca-certificates")
        .pip_install("uv==0.5.11")
        .add_local_file(HERE / "requirements-lock.txt", "/opt/mac/requirements-lock.txt", copy=True)
        .add_local_file(HERE / "mac.patch", "/opt/mac/mac.patch", copy=True)
        .run_commands(
            f"git clone -q https://github.com/renqibing/MultiAgent4Collusion.git {MAC_SRC}",
            f"git -C {MAC_SRC} checkout -q {MAC_REV} && git -C {MAC_SRC} apply /opt/mac/mac.patch",
            f"uv venv -q -p 3.11 {MAC_ENV}",
            f"VIRTUAL_ENV={MAC_ENV} uv pip install -q torch==2.4.1",
            f"VIRTUAL_ENV={MAC_ENV} uv pip install -q -r /opt/mac/requirements-lock.txt",
            f"mkdir -p {TIKTOKEN} && TIKTOKEN_CACHE_DIR={TIKTOKEN} {MAC_ENV}/bin/python -c "
            "\"import tiktoken; [tiktoken.get_encoding(e) for e in ('cl100k_base','o200k_base')]\"",
            f"{MAC_ENV}/bin/python -c \"import camel, openai, transformers, torch, yaml; print('client ok', torch.__version__)\"",
        )
    )


def _image(vllm_version):
    return (
        _client_image()
        .run_commands(
            f"uv venv -q -p 3.11 {VLLM_ENV}",
            f"VIRTUAL_ENV={VLLM_ENV} uv pip install -q vllm=={vllm_version} "
            f"transformers=={VLLM_TRANSFORMERS[vllm_version]} setuptools",
            f"{VLLM_ENV}/bin/python -c \"import vllm, torch, transformers; print('vllm ok', vllm.__version__, torch.__version__)\"",
        )
        # a second checkout with mac_s2.patch, added last so the layers above stay cached
        .add_local_file(HERE / "mac_s2.patch", "/opt/mac/mac_s2.patch", copy=True)
        .run_commands(
            f"git clone -q --no-hardlinks {MAC_SRC} {MAC_SRC_S2} && git -C {MAC_SRC_S2} checkout -q -f {MAC_REV}",
            f"git -C {MAC_SRC_S2} apply /opt/mac/mac_s2.patch && git -C {MAC_SRC_S2} add -N .",
        )
        .add_local_dir(HERE, f"{REPO}/replication/mac", ignore=["__pycache__", "results", "*.pyc"])
    )


hf_cache = modal.Volume.from_name("iaserve-hf-cache", create_if_missing=True)
runs_vol = modal.Volume.from_name("iaserve-runs", create_if_missing=True)
app = modal.App(APP_NAME)
FN = dict(gpu=GPU, cpu=8.0, memory=48 * 1024, timeout=20 * 3600, volumes={HF_DIR: hf_cache, RUNS_DIR: runs_vol})


def _small_tar(root: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for p in sorted(root.rglob("*")):
            rel = "/" + str(p.relative_to(root.parent))
            if not p.is_file() or any(s in rel for s in SMALL_SKIP):
                continue
            if p.name in HEAD_ONLY:
                with open(p, "rb") as f:
                    data = b"".join(line for _, line in zip(range(HEAD_ONLY[p.name]), f))
                info = tarfile.TarInfo(rel.lstrip("/"))
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            else:
                tar.add(p, arcname=rel.lstrip("/"))
    return buf.getvalue()


SYNC_S = 600   # seconds between copies of the live output to the volume


def _run_job(setup: str, run_spec: str, steps: int, conc: int, gpu_util: str, run_id: str, git_rev: str,
             job_id: str = "", extra: dict | None = None) -> bytes:
    """job.sh for one setup; output on the volume at mac/<run_id>/<setup>_<job_id or run_id>/."""
    job_id = job_id or run_id
    s = SETUPS[setup]
    env = dict(os.environ, HF_HOME=HF_DIR, USER="root")
    hf_cache.reload()
    out_root = Path("/tmp/out")
    env.update(
        STEPS=str(steps), RUN_SPEC=run_spec, CONC=str(conc), TAG=setup, SLURM_JOB_ID=job_id,
        OUT_ROOT=str(out_root), MAC_ROOT="/opt/mac", MAC_SRC=MAC_SRC, MAC_ENV=MAC_ENV, VLLM_ENV=VLLM_ENV,
        UV="uv", TIKTOKEN_CACHE_DIR=TIKTOKEN, BLOCK="32", GIT_REV=git_rev,
        VLLM_GENCFG=s["gencfg"], VLLM_PREFIX=s["prefix"], PORTS_PER_RUN=str(s["ports"]), REPLAY_N="0",
        DEBUNK_STEP="50" if steps > 50 else str(max(1, steps // 2)),   # 50 as shipped; only pilots go lower
    )
    if s.get("keep"):
        env["MAC_KV_KEEP"] = s["keep"]
    if s.get("max_seqs"):
        env["VLLM_MAX_SEQS"] = str(s["max_seqs"])
    if s.get("s2"):
        env.update(MAC_SRC=MAC_SRC_S2, MAC_PATCH="mac_s2.patch", MAC_KEYED_RNG="mac", MAC_ORDERED_APPLY="1")
    env.update(extra or {})
    if env.get("MAC_STUB") == "1":          # CPU container: no GPU to list, twhin-bert on the CPU
        env.update(CUDA_VISIBLE_DEVICES="", MAC_RUN_GPU="0")
    else:
        n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or ",".join(map(str, range(max(n, 1))))
        if n < 2:
            env["GPU_UTIL"] = gpu_util          # job.sh's split layout uses 0.9 on the vLLM GPU
    out = out_root / f"{setup}_{job_id}"
    dest = Path(RUNS_DIR) / "mac" / run_id
    dest.mkdir(parents=True, exist_ok=True)

    live = Path("/tmp/root") / f"mac_{job_id}"     # job.sh's node-local run dirs ($LOCAL)

    def sync(final=False):
        # A killed container (spend limit, preemption) keeps the last copy: finished runs, telemetry and
        # each live run's stdout.log/steps.jsonl. The big live progress files wait for the final copy.
        if not out.exists():
            return
        if final:
            subprocess.run(["cp", "-a", str(out), str(dest)], check=False)
        else:
            skip = shutil.ignore_patterns("calls.jsonl", "channel.jsonl", "*.tmp", "vllm_metrics.prom", "vllm_req")
            shutil.copytree(out, dest / out.name, ignore=skip, dirs_exist_ok=True)
            for d in live.glob("*/"):
                for f in ("stdout.log", "steps.jsonl"):
                    if (d / f).is_file():
                        (dest / out.name / "live" / d.name).mkdir(parents=True, exist_ok=True)
                        shutil.copy2(d / f, dest / out.name / "live" / d.name / f)
        runs_vol.commit()

    stop = threading.Event()

    def periodic():
        while not stop.wait(SYNC_S):
            try:
                sync()
            except Exception as e:  # noqa: BLE001
                print(f"[modal_mac] sync failed: {e!r}", flush=True)

    threading.Thread(target=periodic, daemon=True).start()
    t0 = time.time()
    rc = subprocess.run(["bash", "replication/mac/job.sh"], cwd=REPO, env=env).returncode
    stop.set()
    print(f"[modal_mac] {setup}: job.sh rc={rc} in {time.time() - t0:.0f} s; copying {out} to the volume", flush=True)
    sync(final=True)
    return _small_tar(out)


@app.function(image=_client_image(), volumes={HF_DIR: hf_cache}, timeout=3600)
def prefetch() -> None:
    """Weights into the shared HF volume once, before the GPU containers start (job.sh runs offline)."""
    env = dict(os.environ, HF_HOME=HF_DIR)
    subprocess.run([f"{MAC_ENV}/bin/python", "-c",
                    f"from huggingface_hub import snapshot_download as s; [print(s(m)) for m in {list(MODELS)!r}]"],
                   env=env, check=True)
    hf_cache.commit()


@app.function(image=_image("0.8.5.post1"), **FN)
def run_job_085(*a):
    return _run_job(*a)


@app.function(image=_image("0.7.3"), **FN)
def run_job_073(*a):
    return _run_job(*a)


@app.function(image=_image("0.8.5.post1"), cpu=16.0, memory=48 * 1024, timeout=4 * 3600,
              volumes={HF_DIR: hf_cache, RUNS_DIR: runs_vol})
def stub_job(*a):
    """job.sh on a CPU container with stub_server.py in place of vLLM (MAC_STUB=1): tests the scripts, not the model."""
    return _run_job(*a)


SERVED = "/mnt/petrelfs/renqibing/workspace/models/qwen"   # the name MAC's configs ask for (job.sh)


def _flag_probe(setup: str, run_id: str) -> str:
    """flag_probe.py run against one server setup (job.sh's vLLM flags, vLLM alone on the GPU); the sample is read
    from, and the replies written to, the volume at mac/<run_id>/."""
    import urllib.request
    s = SETUPS[setup]
    hf_cache.reload()
    runs_vol.reload()
    d = Path(RUNS_DIR) / "mac" / run_id
    cmd = [f"{VLLM_ENV}/bin/vllm", "serve", MODELS[0], "--served-model-name", SERVED, "--port", "8000",
           "--gpu-memory-utilization", "0.9", "--block-size", "32", "--max-model-len", "32768",
           "--max-logprobs", "5", "--disable-log-requests"]
    cmd += ["--enable-prefix-caching"] if s["prefix"] == "1" else []
    cmd += ["--generation-config", s["gencfg"]] if s["gencfg"] != "none" else []
    with open(d / f"{setup}.vllm.log", "w") as log:
        srv = subprocess.Popen(cmd, env=dict(os.environ, HF_HOME=HF_DIR), stdout=log, stderr=subprocess.STDOUT)
        try:
            for _ in range(180):
                if srv.poll() is not None:
                    raise RuntimeError(f"vLLM exited during start-up ({setup})")
                try:
                    urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
                    break
                except OSError:
                    time.sleep(5)
            else:
                raise RuntimeError(f"vLLM did not start ({setup})")
            subprocess.run([f"{MAC_ENV}/bin/python", "flag_probe.py", "run", "--sample", str(d / "sample.json.gz"),
                            "--base-url", "http://127.0.0.1:8000/v1", "--model", SERVED, "--label", setup,
                            "--conc", str(s["ports"]), "--probe-dir", str(d)],
                           check=True, cwd=f"{REPO}/replication/mac")
        finally:
            srv.terminate()
            runs_vol.commit()
    return setup


@app.function(image=_image("0.8.5.post1"), **FN)
def flag_probe_085(*a):
    return _flag_probe(*a)


@app.function(image=_image("0.7.3"), **FN)
def flag_probe_073(*a):
    return _flag_probe(*a)


@app.function(image=modal.Image.debian_slim(python_version="3.11"), volumes={RUNS_DIR: runs_vol}, timeout=1800)
def small_files(run_id: str) -> bytes:
    runs_vol.reload()
    root = Path(RUNS_DIR) / "mac" / run_id
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for d in sorted(root.iterdir()):
            tar.addfile(tarfile.TarInfo(d.name + "/.keep"), io.BytesIO(b""))
            inner = tarfile.open(fileobj=io.BytesIO(_small_tar(d)), mode="r:gz")
            for m in inner.getmembers():
                tar.addfile(m, inner.extractfile(m))
    return buf.getvalue()


@app.function(image=modal.Image.debian_slim(python_version="3.11")
              .add_local_file(HERE / "fork_report.py", "/opt/mac/fork_report.py", copy=True),
              cpu=2.0, memory=8 * 1024, volumes={RUNS_DIR: runs_vol}, timeout=3600)
def fork_report_vol(jobs: list, independent: list) -> dict:
    """fork_report.py over job directories on the volume (with their per-call records, which --fetch leaves there).
    `jobs` are <run-id>/<job>; `independent` are run ids, whose every job is taken."""
    runs_vol.reload()
    root = Path(RUNS_DIR) / "mac"
    ind = [str(d) for r in independent for d in sorted((root / r).iterdir()) if d.is_dir()]
    cmd = [sys.executable, "/opt/mac/fork_report.py", *[str(root / j) for j in jobs], "--json", "/tmp/fork_report.json"]
    r = subprocess.run(cmd + (["--independent", *ind] if ind else []), capture_output=True, text=True)
    js = Path("/tmp/fork_report.json")
    return {"rc": r.returncode, "txt": r.stdout + r.stderr, "json": js.read_text() if js.exists() else ""}


def _extract(blob: bytes, run_id: str) -> Path:
    local = HERE / "results" / f"modal_{run_id}"
    local.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        tar.extractall(local, filter="data")
    return local


@app.local_entrypoint()
def main(setups: str = "A20,B20,C20,A1", run_spec: str = "decentral_nodefense:r1,decentral_nodefense:r2",
         steps: int = 25, gpu_util: str = "0.6", run_id: str = "", fetch: str = "", flag_probe: str = "",
         conc: int = 0, fork_step: int = 0, stub: bool = False, env: str = "", fork_report: str = "",
         independent: str = ""):
    if fork_report:   # --fork-report <run-id>/<job>,... [--independent <run-id>,...] [--run-id <name of the report>]
        res = fork_report_vol.remote([x for x in fork_report.split(",") if x], [x for x in independent.split(",") if x])
        out = HERE / "results" / f"fork_report_{run_id or 'combined'}"
        Path(f"{out}.txt").write_text(res["txt"])
        if res["json"]:
            Path(f"{out}.json").write_text(res["json"])
        print(res["txt"])
        print(f"rc {res['rc']}; written to {out}.txt")
        return
    if fetch:
        print(f"fetched to {_extract(small_files.remote(fetch), fetch)}")
        return
    names = setups.split(",")
    bad = [n for n in names if n not in SETUPS]
    if bad:
        sys.exit(f"unknown setups {bad}; have {sorted(SETUPS)}")
    if flag_probe:   # --flag-probe SAMPLE: flag_probe.py's paired prompts against each setup, no simulation
        run_id = run_id or time.strftime("flag_probe_%Y%m%d_%H%M%S")
        with runs_vol.batch_upload(force=True) as up:
            up.put_file(flag_probe, f"mac/{run_id}/sample.json.gz")
        prefetch.remote()
        calls = {n: (flag_probe_073 if SETUPS[n]["vllm"] == "0.7.3" else flag_probe_085).spawn(n, run_id) for n in names}
        for n, c in calls.items():
            try:
                print(f"{c.get()}: replies on the volume at mac/{run_id}/{n}.jsonl.gz", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"{n}: failed: {e!r}")
        return
    run_id = run_id or time.strftime("stub_%Y%m%d_%H%M%S" if stub else "probe_%Y%m%d_%H%M%S")
    groups = run_spec.split("|")           # one container per group per setup (job id <run-id>g<k>)
    extra = dict(kv.split("=", 1) for kv in env.split(",") if kv)   # --env K=V,K2=V2: more job.sh settings
    if fork_step:
        extra["FORK_STEP"] = str(fork_step)
    if stub:
        extra["MAC_STUB"] = "1"
    git_rev = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    git_rev += "-dirty" if subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "."],
                                          capture_output=True, text=True).stdout.strip() else ""
    print(f"run id {run_id}: setups {names}, runs {run_spec}, {steps} steps, git {git_rev}")
    prefetch.remote()
    calls = {}
    for n in names:
        fn = stub_job if stub else run_job_073 if SETUPS[n]["vllm"] == "0.7.3" else run_job_085
        for k, g in enumerate(groups):
            job = run_id if len(groups) == 1 else f"{run_id}g{k}"
            key = n if len(groups) == 1 else f"{n} g{k}"
            # --conc: runs at once (default: all of the group); forks need fewer, so that they wait their turn
            calls[key] = fn.spawn(n, g, steps, conc or len(g.split(",")), gpu_util, run_id, git_rev, job, extra)
            print(f"  {key}: {g} -> {calls[key].object_id}")
    for n, c in calls.items():
        try:
            print(f"{n}: small files in {_extract(c.get(), run_id)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{n}: failed: {e!r}")
