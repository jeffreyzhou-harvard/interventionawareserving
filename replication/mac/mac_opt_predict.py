"""Predict, without a GPU, which serving optimizations would speed up MAC under the B20 setup.

Inputs are the small files already in git: each job's summary.json and each run's steps.jsonl (results/), plus the
reuse shares kv_policy_sim.py measured on the recorded calls (kv_policy_sim_b20b_2026-11-30.txt). No call records
are needed, so this runs anywhere.

The model (server_load.py's fit over 3,050 busy 10 s intervals of the B20 jobs, mean error 12%):
    server busy seconds = 18.0 ms * engine iterations + 0.065 ms * computed prompt tokens
Engine iterations are estimated as generated tokens / mean requests running (every iteration generates one token per
running request). A job is server-bound when the busy estimate is close to its wall time; then removing D busy
seconds shortens the job by about D. The prediction for a change is

    new wall = wall - (old busy - new busy)          (server-bound jobs)

and it is reported as old wall / new wall (above 1 is faster).

Usage: python mac_opt_predict.py [--results results] [--sim kv_policy_sim_b20b_2026-11-30.txt]
"""
import argparse
import glob
import json
import os
import re
import statistics

ITER_S = 0.018
PROMPT_TOK_S = 0.065e-3
JOBS_PAIRED = ("B20_full_b20bg0", "B20_full_b20bg2", "B20_full_b20bg4")  # central + decentral nodefense, as the smoke


def load_job(job_dir):
    s = json.load(open(os.path.join(job_dir, "summary.json")))
    runs = {}
    for r in s["runs"]:
        steps_path = os.path.join(job_dir, r["run"], "steps.jsonl")
        steps = [json.loads(line) for line in open(steps_path)] if os.path.exists(steps_path) else []
        runs[r["run"]] = dict(tokens=r["tokens"], steps=steps,
                              wall=(steps[-1]["t_end"] - steps[0]["t_start"]) if steps else None)
    prompt = sum(r["tokens"]["prompt"] for r in runs.values())
    gen = sum(r["tokens"]["completion"] for r in runs.values())
    cached = sum(r["tokens"]["cached"] for r in runs.values())
    running = s["server"]["running"]["mean"]
    wall = max(r["wall"] for r in runs.values() if r["wall"])
    return dict(name=os.path.basename(job_dir.rstrip("/")), runs=runs, prompt=prompt, gen=gen, cached=cached,
                running=running, wall=wall, gpu_util=s["meta"].get("gpu_util"))


def busy(job, reuse_share=None, iter_scale=1.0, prompt_scale=1.0):
    """Model busy seconds; reuse_share replaces the measured cached share of prompt tokens."""
    share = job["cached"] / job["prompt"] if reuse_share is None else reuse_share
    iters = job["gen"] / job["running"] * iter_scale
    return ITER_S * iters + PROMPT_TOK_S * job["prompt"] * prompt_scale * (1 - share)


def parse_sim(path):
    """{job: {policy@pool: share}} from kv_policy_sim's text output ('all' column)."""
    out, job = {}, None
    for line in open(path):
        m = re.match(r"== B20_(\S+)", line)
        if m:
            job = "B20_" + m.group(1)
            out[job] = {}
            continue
        m = re.match(r"\s+(measured|inf|vllm @\S+|keep-reused @\S+|keep-opening @\S+|belady @\S+)\s+([\d.]+)%", line)
        if m and job:
            out[job][m.group(1).replace(" ", "")] = float(m.group(2)) / 100
    return out


def parse_load(path):
    """{job: [(band low, intervals, generated tok/s)]} from server_load.py's text output."""
    out, job = {}, None
    for line in open(path):
        m = re.match(r"== B20_(\S+?):", line)
        if m:
            job = "B20_" + m.group(1)
            out[job] = []
            continue
        m = re.match(r"\s+(\d+)-(\d+)\s+(\d+)\s+(\d+)\s", line)
        if m and job:
            out[job].append((int(m.group(1)), int(m.group(3)), float(m.group(4))))
    return out


def first_steps(run, n=12):
    s = run["steps"][:n]
    return s[-1]["t_end"] - s[0]["t_start"]


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--results", default=os.path.join(here, "results"))
    ap.add_argument("--sim", default=os.path.join(here, "kv_policy_sim_b20b_2026-11-30.txt"))
    ap.add_argument("--load", default=os.path.join(here, "server_load_b20b_2026-11-30.txt"))
    a = ap.parse_args()

    jobs = {os.path.basename(d): load_job(d) for d in sorted(glob.glob(os.path.join(a.results, "modal_full_b20*", "B20_*")))}
    sim = parse_sim(a.sim)

    print("== 1. Baseline B20 jobs: is the server the bottleneck?")
    print(f"   {'job':18} {'runs':44} {'wall s':>7} {'busy s':>7} {'busy/wall':>9} {'in flight':>9}")
    for name, j in jobs.items():
        runs = ", ".join(f"{r.split('_r')[0].replace('decentral_', 'dec_').replace('central_', 'cen_')} {v['wall']:.0f}"
                         for r, v in j["runs"].items())
        b = busy(j)
        print(f"   {name[4:]:18} {runs:44} {j['wall']:7.0f} {b:7.0f} {b / j['wall']:9.2f} {j['running']:9.1f}")
    print("   Busy is the model's estimate (mean error 12%). Near 1 means the GPU is rarely idle and less server work is")
    print("   less wall time; section 5 shows the busy time is often spent on small batches.")

    print("\n== 2. The KV-hook smoke test against the full B20 runs (first 12 steps, same run pair)")
    smoke = {os.path.basename(d): load_job(d) for d in sorted(glob.glob(os.path.join(a.results, "modal_keep_smoke1", "*")))}
    for cond in ("central_nodefense", "decentral_nodefense"):
        full = [first_steps(jobs[j]["runs"][r]) for j in JOBS_PAIRED if j in jobs for r in jobs[j]["runs"] if r.startswith(cond)]
        b20 = first_steps(smoke["B20_keep_smoke1"]["runs"][cond + "_r1"])
        b20k = first_steps(smoke["B20K_keep_smoke1"]["runs"][cond + "_r1"])
        mean = statistics.mean(full)
        print(f"   {cond:20} full B20 runs {', '.join(f'{x:.0f}' for x in full)} s (mean {mean:.0f});"
              f" smoke B20 {b20:.0f} s; smoke B20K {b20k:.0f} s")
        print(f"   {'':20} B20K vs smoke B20 {b20 / b20k:.2f}x; B20K vs full-run mean {mean / b20k:.2f}x")
    print("   The smoke's B20 container was slower than all three full runs, so most of its apparent gain is the machine.")

    print("\n== 3. Predicted speed-ups from prefix reuse (kv_policy_sim shares, time model above)")
    print(f"   {'policy and pool':28} " + " ".join(f"{j[4:]:>22}" for j in sim))
    rows = [("vLLM order, 286k (baseline)", "vllm@285k"), ("keep-reused, 286k (B20R)", "keep-reused@285k"),
            ("keep-opening, 286k (B20K)", "keep-opening@285k"), ("vLLM order, 954k", "vllm@954k"),
            ("keep-reused, 954k", "keep-reused@954k"), ("keep-opening, 954k", "keep-opening@954k"),
            ("optimal eviction, 954k", "belady@954k"), ("unbounded cache", "inf")]
    for label, key in rows:
        cells = []
        for jn, shares in sim.items():
            j = jobs[jn]
            old, new = busy(j, shares["vllm@285k"]), busy(j, shares[key])
            cells.append(f"{shares[key] * 100:5.1f}% reuse {j['wall'] / (j['wall'] - (old - new)):5.2f}x")
        print(f"   {label:28} " + " ".join(f"{c:>22}" for c in cells))

    print("\n== 4. Packing: runs of different length paired on one GPU")
    tail_total = run_total = gpu_total = 0.0
    for name, j in jobs.items():
        walls = sorted(v["wall"] for v in j["runs"].values())
        gpu_total += j["wall"]
        run_total += sum(walls)
        if len(walls) == 2:
            tail_total += walls[1] - walls[0]
    print(f"   {len(jobs)} jobs, {gpu_total / 3600:.1f} A100-h; one run alone on the GPU for {tail_total / 3600:.1f} h of it")
    # Alone, a run has 20 requests in flight; the server then generates ~465 tok/s against ~650 at 30-40 in flight
    # (server_load_b20b: 18-22 in flight 458-465 tok/s, 30-99 in flight 632-727). Packing keeps two runs on the GPU
    # until the queue ends, so the tail runs at full throughput except once per container.
    lost = tail_total * (1 - 465 / 650)
    print(f"   at ~465 vs ~650 generated tok/s, the tails cost about {lost / 3600:.1f} A100-h:"
          f" packing would save {lost / gpu_total * 100:.0f} of every 100 A100-h ({gpu_total / (gpu_total - lost):.2f}x)")

    print("\n== 5. Keeping the server full: time spent below 30 requests in flight")
    for jn, bands in parse_load(a.load).items():
        secs = sum(n * 10 for _, n, _ in bands)
        gen = sum(n * 10 * g for _, n, g in bands)
        full = max(g for lo, _, g in bands if lo >= 30)
        low = sum(n * 10 for lo, n, _ in bands if lo < 30)
        # More inference threads per run fill the 18-30 bands (one run's 20 threads busy while the other run is in
        # its recommender or reflection phase, or between steps); bands under 18 are step tails, left as they are.
        saved = sum(n * 10 * (1 - g / full) for lo, n, g in bands if 18 <= lo < 30)
        print(f"   {jn[4:]:12} {low / secs * 100:3.0f} of every 100 s below 30 in flight; mean {gen / secs:4.0f} generated tok/s,"
              f" {full:4.0f} at 30+.  40 threads per run: {secs / (secs - saved):.2f}x;"
              f" every interval at 30+: {full / (gen / secs):.2f}x (bound)")
    print("   A server-side cap (vLLM --max-num-seqs ~48) keeps 2 x 40 threads from filling the 286k KV pool.")

    print("\n== 6. Other knobs")
    j = jobs["B20_full_b20bg0"]
    iters = j["gen"] / j["running"]
    print(f"   prompt tokens per engine iteration: {j['prompt'] / iters:.0f} on average, against vLLM's chunked-prefill"
          f" budget of 2,048: a larger budget removes few iterations (predicted under 1.02x)")
    print("   more than ~30 in flight at once: throughput is flat (725 vs 727 tok/s, server_load_b20b); the gain in"
          " section 5 comes from spending less time below 30, not from going higher")
    print("   a third run per GPU: fills the same gaps as section 5 but adds a twhin-bert copy beside vLLM;"
          " three ran out of GPU memory once (C20 r3)")
    b = busy(j)
    no_lp = j["wall"] / (j["wall"] - 0.023 * b)
    print(f"   no top-5 logprobs (2.3% of server time in the vLLM 0.33 sweep): {no_lp:.2f}x; telemetry only, the paper"
          f" did not request them")


if __name__ == "__main__":
    main()
