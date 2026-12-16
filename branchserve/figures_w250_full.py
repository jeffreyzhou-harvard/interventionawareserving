#!/usr/bin/env python3
"""Systems figures for the sequential baseline run (job 63508559): 251 branches x 10 LLM steps, 4 x A100-SXM4-80GB.

Input: the tables analyze_w250_full.py writes (<run>/analysis_full/). Output: PNG + SVG per figure and figures.json
(captions and headline numbers) in --out. The fig5_reuse entry of figures.json is the data for report Fig. 4
(paper/figures/data/fig5_reuse.json). Needs numpy, pandas, matplotlib.

Usage: python3 branchserve/figures_w250_full.py --tables <w250_full_seq>/analysis_full --out <w250_full_seq>/figures
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical palette in fixed order: GPU i always gets slot i.
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
GPU_COL = {f"s{i}": SLOT[i] for i in range(4)}
GPU_LAB = {"s0": "GPU 0", "s1": "GPU 1", "s2": "GPU 2", "s3": "GPU 3"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})


def save(fig, out, name, meta, caption, numbers=None):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    meta.append({"name": name, "caption": caption, "numbers": numbers or {}})


def read_dmon(path, gpu, t0, t1):
    """nvidia-smi dmon -s pucvmet -o DT lines (node local time, America/New_York) for one GPU between wall t0..t1."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("America/New_York")
    rows, hdr = [], None
    for line in open(path):
        if line.startswith("#Date"):
            hdr = line[1:].split()
            continue
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if hdr is None or len(f) != len(hdr) or int(f[2]) != gpu:
            continue
        t = datetime.strptime(f[0] + f[1], "%Y%m%d%H:%M:%S").replace(tzinfo=tz).timestamp()
        if t0 <= t <= t1:
            r = dict(zip(hdr, f))
            rows.append({"wall": t, "txpci": float(r["txpci"]), "rxpci": float(r["rxpci"]), "sm": float(r["sm"])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T = a.tables
    os.makedirs(a.out, exist_ok=True)
    c = pd.read_csv(os.path.join(T, "calls.csv"))
    st = pd.read_csv(os.path.join(T, "steps.csv"))
    st = st[st.step >= 7]  # step 6 is the fork point (no LLM calls)
    br = pd.read_csv(os.path.join(T, "branches.csv"))
    tel = pd.read_csv(os.path.join(T, "telemetry_5s.csv"))
    win = json.load(open(os.path.join(T, "windows.json")))
    tmeta_start = tel.wall.min()
    meta, numbers = [], {}

    # ---------------- fig1_workload: workload shape ----------------
    g = c.groupby("step")
    q = g.prompt_tokens.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    per_branch = c.groupby(["step", "branch"]).size().groupby("step").mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.6, 1]})
    x = q.index.values
    ax[0].fill_between(x, q[0.1] / 1e3, q[0.9] / 1e3, color=SLOT[0], alpha=0.12, lw=0)
    ax[0].fill_between(x, q[0.25] / 1e3, q[0.75] / 1e3, color=SLOT[0], alpha=0.25, lw=0)
    ax[0].plot(x, q[0.5] / 1e3, color=SLOT[0], marker="o", ms=4)
    ax[0].set_xlabel("simulation step (branch forks after step 6)")
    ax[0].set_ylabel("prompt length (k tokens)")
    ax[0].set_title("Prompts grow with agent memory")
    ax[0].annotate("median", (x[-1], q[0.5].iloc[-1] / 1e3), xytext=(4, 0), textcoords="offset points",
                   va="center", color=INK2, fontsize=8)
    ax[0].annotate("10-90th pct.", (x[-1], q[0.9].iloc[-1] / 1e3), xytext=(4, 0), textcoords="offset points",
                   va="center", color=MUTED, fontsize=8)
    ax[0].set_xlim(x[0] - 0.3, x[-1] + 1.9)
    ax[0].set_ylim(0, None)
    ax[1].bar(per_branch.index, per_branch.values, color=SLOT[0], width=0.7)
    ax[1].set_xlabel("simulation step")
    ax[1].set_ylabel("LLM calls per branch")
    ax[1].set_title("Active agents per step")
    ax[0].set_xticks(range(7, 17))
    ax[1].set_xticks(range(7, 17))
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    numbers["fig1"] = {"median_prompt_step7": int(q[0.5].iloc[0]), "median_prompt_step16": int(q[0.5].iloc[-1]),
                       "p90_prompt_step16": int(q[0.9].iloc[-1]), "calls_total": int(len(c)),
                       "prompt_tokens_total": int(c.prompt_tokens.sum()),
                       "median_completion_tokens": float(c.completion_tokens.median())}
    save(fig, a.out, "fig1_workload", meta,
         "Workload. Left: prompt length per LLM call by step over all 251 branches (median; bands 25-75th and "
         "10-90th percentile). Each agent's prompt carries its memory of earlier steps, so the median prompt grows "
         "2.4x in 10 steps. Right: calls per branch per step (agents are activated by a seeded draw, identical "
         "across branches). Outputs are short (median 115 tokens): 79 prompt tokens per generated token.", numbers["fig1"])

    # ---------------- fig2_branch_time: per-branch makespan ----------------
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    for s in sorted(br.shard.unique()):
        d = np.sort(br[br.shard == s].dur_s.values)
        ax[0].step(d, np.arange(1, len(d) + 1) / len(d), where="post", color=GPU_COL[s], lw=1.8, label=GPU_LAB[s])
    ax[0].set_xlabel("branch wall time (s), 10 steps")
    ax[0].set_ylabel("fraction of branches")
    ax[0].set_title("Per-branch time, by GPU")
    ax[0].legend(loc="lower right", fontsize=8)
    # timeline: branch duration vs start time, telemetry attach marked
    t0 = br.wall_start.min()
    for s in sorted(br.shard.unique()):
        d = br[br.shard == s]
        ax[1].scatter((d.wall_start - t0) / 3600, d.dur_s, s=9, color=GPU_COL[s], lw=0)
    ta = (tmeta_start - t0) / 3600
    ax[1].axvline(ta, color=MUTED, lw=1, ls="--")
    ax[1].annotate("extra telemetry\nattached", (ta, br.dur_s.max()), xytext=(4, -2), textcoords="offset points",
                   va="top", fontsize=7.5, color=INK2)
    ax[1].set_xlabel("branch start (h into job)")
    ax[1].set_ylabel("branch wall time (s)")
    ax[1].set_title("Branch time over the run")
    fig.tight_layout()
    before = br[br.wall_start < tmeta_start].dur_s
    after = br[br.wall_start >= tmeta_start + 60].dur_s
    per_gpu = br.groupby("shard").dur_s.agg(["median", "mean", "std", "count"]).round(1)
    numbers["fig2"] = {"median_s": round(br.dur_s.median(), 1), "mean_s": round(br.dur_s.mean(), 1),
                       "min_s": round(br.dur_s.min(), 1), "max_s": round(br.dur_s.max(), 1),
                       "cv": round(br.dur_s.std() / br.dur_s.mean(), 4),
                       "mean_before_telemetry_s": round(before.mean(), 1), "n_before": int(len(before)),
                       "mean_after_telemetry_s": round(after.mean(), 1), "n_after": int(len(after)),
                       "per_gpu": per_gpu.to_dict(orient="index"),
                       "job_makespan_h": round((br.wall_end.max() - br.wall_start.min()) / 3600, 2)}
    save(fig, a.out, "fig2_branch_time", meta,
         "Per-branch wall time (fork to step 16, cache flushed before each branch). Left: distribution per GPU; "
         "the four GPUs (two per NUMA node) are indistinguishable. Right: each branch's time against when it "
         "started; the dashed line marks when per-second node/GPU telemetry was attached (one extra process); "
         "branch times before and after differ by under 1%.", numbers["fig2"])

    # ---------------- fig3_a100_vs_mig: A100 vs MIG per step (not in the paper) ----------------
    mig = pd.concat([pd.read_csv(os.path.join(T, f)) for f in
                     ("mig_w250_sys_a_steps.csv", "mig_w250_sys_b_steps.csv")])
    mig = mig[mig.step >= 7]
    same = ["b1", "b18", "b28", "b34"]
    a100 = st[st.branch.isin(same)].groupby("step").dur_s.mean()
    a100_all = st.groupby("step").dur_s
    migm = mig.groupby("step").dur_s.mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax[0].plot(migm.index, migm.values, color=SLOT[1], marker="o", ms=4)
    ax[0].plot(a100.index, a100.values, color=SLOT[0], marker="o", ms=4)
    ax[0].annotate("MIG 3g.20gb slice", (migm.index[0], migm.values[0]), xytext=(0, 8), textcoords="offset points",
                   fontsize=8, color=INK2)
    ax[0].annotate("full A100 80GB", (a100.index[0], a100.values[0]), xytext=(0, -13), textcoords="offset points",
                   fontsize=8, color=INK2)
    ax[0].set_xticks(range(7, 17))
    ax[1].set_xticks(range(7, 17))
    ax[0].set_xlabel("simulation step")
    ax[0].set_ylabel("step wall time (s)")
    ax[0].set_title("Same 4 branches, two GPUs")
    ax[0].set_ylim(0, None)
    sp = migm / a100
    ax[1].bar(sp.index, sp.values, color=SLOT[0], width=0.7)
    ax[1].axhline(1, color=MUTED, lw=1)
    ax[1].set_xlabel("simulation step")
    ax[1].set_ylabel("speed-up (MIG time / A100 time)")
    ax[1].set_title("A100 speed-up per step")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    mig_branch = mig.groupby(["branch"]).dur_s.sum() / 2
    numbers["fig3"] = {"mig_branch_mean_s": round(float(mig.groupby(["branch"]).dur_s.sum().mean() / 2), 1),
                       "a100_same_branches_mean_s": round(float(st[st.branch.isin(same)].groupby("branch").dur_s.sum().mean()), 1),
                       "speedup_by_step": sp.round(2).to_dict(),
                       "speedup_total": round(float(migm.sum() / a100.sum()), 2)}
    save(fig, a.out, "fig3_a100_vs_mig", meta,
         "A100-SXM4-80GB (this run) vs one MIG 3g.20gb slice (systems test, jobs 63166995/63167001, mean of the two "
         "runs), same four branches (b1, b18, b28, b34), same server settings (HiCache LRU, ratio 1.5, lpm, "
         "deterministic). The slice has 42 of 108 SMs and a 63k-token KV pool vs 431k; the A100's advantage grows "
         "as prompts outgrow the slice's pool.", numbers["fig3"])

    # ---------------- fig4_latency: request latency decomposition ----------------
    c["prefill_total"] = c.prefill_s
    comp = c.groupby("step")[["queue_time", "prefill_s", "decode_s"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    bottom = np.zeros(len(comp))
    labs = {"queue_time": "queued", "prefill_s": "prefill", "decode_s": "decode"}
    for i, k in enumerate(["queue_time", "prefill_s", "decode_s"]):
        ax[0].bar(comp.index, comp[k], bottom=bottom, color=SLOT[i], width=0.7, label=labs[k],
                  edgecolor="white", linewidth=1)
        bottom += comp[k].values
    ax[0].set_xlabel("simulation step")
    ax[0].set_ylabel("mean per request (s)")
    ax[0].set_title("Where a request's time goes")
    ax[0].legend(ncol=3, loc="upper left", fontsize=8)
    ax[0].grid(axis="x", visible=False)
    ax[0].set_ylim(0, bottom.max() * 1.25)
    # in-flight: requests sent at once per step
    sh = c.groupby(["step"]).apply(lambda d: d.e2e.quantile(0.99) / d.e2e.median(), include_groups=False)
    stepq = st.groupby("step").dur_s.median()
    e2e99 = c.groupby("step").e2e.quantile(0.99)
    ax[1].plot(stepq.index, stepq.values, color=SLOT[0], marker="o", ms=4)
    ax[1].plot(e2e99.index, e2e99.values, color=SLOT[1], marker="o", ms=4)
    ax[1].annotate("step wall time (median)", (stepq.index[0], stepq.values[0]), xytext=(0, 9),
                   textcoords="offset points", fontsize=8, color=INK2)
    ax[1].annotate("slowest request (p99)", (e2e99.index[-1], e2e99.values[-1]), xytext=(-2, -14),
                   textcoords="offset points", fontsize=8, color=INK2, ha="right")
    ax[1].set_xlabel("simulation step")
    ax[1].set_ylabel("seconds")
    ax[1].set_title("Steps end with the slowest call")
    ax[1].set_ylim(0, None)
    fig.tight_layout()
    numbers["fig4"] = {"mean_queue_s": comp.queue_time.round(2).to_dict(), "mean_prefill_s": comp.prefill_s.round(2).to_dict(),
                       "mean_decode_s": comp.decode_s.round(2).to_dict(),
                       "share_queue": round(float(c.queue_time.sum() / (c.queue_time + c.prefill_s + c.decode_s).sum()), 3),
                       "share_prefill": round(float(c.prefill_s.sum() / (c.queue_time + c.prefill_s + c.decode_s).sum()), 3),
                       "share_decode": round(float(c.decode_s.sum() / (c.queue_time + c.prefill_s + c.decode_s).sum()), 3),
                       "aborted_requests": int((c.finish == "abort").sum())}
    save(fig, a.out, "fig4_latency", meta,
         "Request latency inside the server, by step (A100, all branches). Left: mean time a request spends queued "
         "(received to first scheduled), in prefill (scheduled to prefill done, including chunked-prefill "
         "interleaving) and from then to completion ('decode'; this includes iterations the batch spends on other "
         "requests' prefill chunks). A step's ~30 calls arrive together, so queueing (39% of request time) and "
         "decode (57%) dominate; a request's own prefill is ~1 s (4%). Right: the median step lasts as long as "
         "the slowest call of that step (p99 latency): the step barrier sets the pace.", numbers["fig4"])

    # ---------------- fig5_reuse: reuse achieved vs available (report Fig. 4) ----------------
    gs = c.groupby("step")
    pt = gs.prompt_tokens.sum()
    ach = gs.cached_tokens.sum() / pt * 100
    host = gs.cached_host.sum() / pt * 100
    prev = gs.lcp_prev.sum() / pt * 100
    other = gs.lcp_other.sum() / pt * 100
    ctrl = gs.lcp_ctrl.sum() / gs.prompt_tokens.apply(lambda s: s[c.loc[s.index, "lcp_ctrl"].notna()].sum()) * 100
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(other.index, other.values, color=SLOT[2], marker="o", ms=4)
    ax.plot(ctrl.index, ctrl.values, color=SLOT[3], marker="o", ms=4)
    ax.plot(prev.index, prev.values, color=SLOT[1], marker="o", ms=4)
    ax.plot(ach.index, ach.values, color=SLOT[0], marker="o", ms=4)
    # direct labels at the right edge, spread so they do not collide
    ends = sorted([(other.values[-1], "cross-branch: best other branch", SLOT[2]),
                   (prev.values[-1], "within branch: agent's previous prompt", SLOT[1]),
                   (ctrl.values[-1], "cross-branch: control branch", SLOT[3]),
                   (ach.values[-1], "achieved (cache flushed per branch)", SLOT[0])], reverse=True)
    ys = []
    for v, lab, col in ends:
        y = v if not ys else min(v, ys[-1] - 6)
        ys.append(y)
        ax.annotate(lab, (16, v), xytext=(16.35, y), textcoords="data", fontsize=8, color=INK2, va="center",
                    arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8} if abs(y - v) > 1 else None)
    ax.set_xlim(6.6, 16.4 + 5.2)
    ax.set_ylim(0, 105)
    ax.set_xticks(range(7, 17))
    ax.set_xlabel("simulation step")
    ax.set_ylabel("% of prompt tokens")
    ax.set_title("Prefix reuse: achieved vs available")
    fig.tight_layout()
    tot = c.prompt_tokens.sum()
    numbers["fig5"] = {"achieved_pct": round(c.cached_tokens.sum() / tot * 100, 1),
                       "host_tier_pct": round(c.cached_host.sum() / tot * 100, 2),
                       "within_branch_ref_pct": round(c.lcp_prev.sum() / tot * 100, 1),
                       "cross_branch_best_pct": round(c.lcp_other.sum() / tot * 100, 1),
                       "cross_branch_ctrl_pct": round(c.lcp_ctrl.sum() / c.prompt_tokens[c.lcp_ctrl.notna()].sum() * 100, 1),
                       "by_step": pd.DataFrame({"achieved": ach, "host": host, "within": prev, "other": other,
                                                "ctrl": ctrl}).round(1).to_dict(orient="index")}
    save(fig, a.out, "fig5_reuse", meta,
         "Prefix-cache reuse, as a share of all prompt tokens per step. Achieved: tokens SGLang served from cache "
         "(GPU or host tier) with the cache flushed before each branch. Within branch: longest common prefix "
         "with the same agent's previous prompt in the same branch. Cross-branch: longest common prefix with the "
         "same agent's prompt at the same step in the control branch, or in the most similar of the other 250 "
         "branches. Branches start identical and drift apart, but even at step 16 about 47% of prompt tokens "
         "are a prefix some other branch already computed; running branches one at a time discards all of it.",
         numbers["fig5"])

    # ---------------- fig6_anatomy: anatomy of one branch (GPU 0) ----------------
    s = "s0"
    w = pd.read_csv(os.path.join(T, f"window_{s}.csv"))
    srv = w[w.src == "server"].copy()
    bwin = br[(br.shard == s) & (br.wall_start >= win[s]["start"]) & (br.wall_end <= win[s]["end"])]
    bname = bwin.branch.iloc[0]
    b0, b1 = float(bwin.wall_start.iloc[0]), float(bwin.wall_end.iloc[0])
    cs = c[(c.shard == s) & (c.branch == bname)]
    step_starts = cs.groupby("step").received_ts.min()
    dm = read_dmon(os.path.join(T, "gpu_dmon.txt"), gpu=0, t0=b0 - 5, t1=b1 + 5)
    fig, ax = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
    tt = srv.wall - b0
    ax[0].plot(tt, srv.token_usage * 100, color=SLOT[0], lw=1.5)
    ax[0].set_ylabel("GPU KV pool used (%)")
    ax[0].set_title(f"One branch on GPU 0 ({bname}): 1-s samples")
    ax[1].plot(tt, srv.num_queue_reqs, color=SLOT[1], lw=1.5)
    ax[1].plot(tt, srv.num_running_reqs, color=SLOT[0], lw=1.5)
    ax[1].set_ylabel("requests")
    ax[1].legend(["queued", "running"], loc="upper left", fontsize=8, ncol=2)
    ax[2].plot(dm.wall - b0, dm.txpci / 1e3, color=SLOT[0], lw=1.2)
    ax[2].plot(dm.wall - b0, dm.rxpci / 1e3, color=SLOT[1], lw=1.2)
    ax[2].set_ylabel("PCIe (GB/s)")
    ax[2].legend(["GPU to host (KV write-through)", "host to GPU (KV load-back)"], loc="upper left", fontsize=8, ncol=2)
    ax[2].set_xlabel("seconds since branch start (cache flushed)")
    for axx in ax:
        for stp, t in step_starts.items():
            axx.axvline(t - b0, color=MUTED, lw=0.7, ls=":")
    for stp, t in step_starts.items():
        ax[0].annotate(str(stp), (t - b0, 104), xytext=(2, 0), textcoords="offset points", fontsize=7,
                       color=MUTED, va="top")
    ax[0].set_ylim(0, 106)
    ax[1].set_ylim(0, None)
    ax[2].set_ylim(0, None)
    ax[2].set_xlim(-5, b1 - b0 + 5)
    fig.tight_layout()
    setup_s = float(step_starts.iloc[0] - b0)
    tx_gb = float(dm[(dm.wall >= b0) & (dm.wall <= b1)].txpci.sum() / 1e3)
    rx_gb = float(dm[(dm.wall >= b0) & (dm.wall <= b1)].rxpci.sum() / 1e3)
    numbers["fig6"] = {"branch": bname, "shard": s, "branch_s": round(b1 - b0, 1),
                       "peak_kv_pct": round(float(srv[(srv.wall >= b0) & (srv.wall <= b1)].token_usage.max() * 100), 1),
                       "setup_before_first_request_s": round(setup_s, 1),
                       "pcie_tx_GB": round(tx_gb, 1), "pcie_rx_GB": round(rx_gb, 1),
                       "peak_tx_GBs": round(float(dm.txpci.max() / 1e3), 1),
                       "dmon_samples": int(len(dm))}
    save(fig, a.out, "fig6_anatomy", meta,
         "Anatomy of one 10-step branch on GPU 0 (dotted lines: first request of each step, labelled). At each "
         "step ~30 requests arrive together; they are admitted to prefill a few at a time (queued falls as running "
         "rises) and the step ends when the last one finishes decoding. KV use climbs with each step's longer "
         "prompts and reaches 93% at step 16. HiCache write-through copies every newly computed KV block to host "
         "memory: about 220 GB per branch, in 1-s bursts of up to 27 GB/s (near the PCIe 4.0 x16 limit). "
         "Host-to-GPU traffic (KV load-backs) appears in a few bursts. The ~13 s before step 7 is branch set-up "
         "(restore from the fork snapshot, client start) with the GPU idle.", numbers["fig6"])

    # ---------------- fig7_utilisation: utilisation over the telemetry period ----------------
    metrics = [("PROF_SM_ACTIVE", "SM active (%)", 100), ("PROF_PIPE_TENSOR_ACTIVE", "tensor active (%)", 100),
               ("PROF_DRAM_ACTIVE", "DRAM active (%)", 100), ("DEV_POWER_USAGE", "power (W)", 1)]
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.4))
    util = {}
    for j, (k, lab, mul) in enumerate(metrics):
        data = [tel[(tel.shard == s)][k].dropna().values * mul for s in ["s0", "s1", "s2", "s3"]]
        bp = ax[j].boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                           medianprops={"color": INK, "lw": 1.2}, whiskerprops={"color": MUTED},
                           capprops={"color": MUTED})
        for p, s in zip(bp["boxes"], ["s0", "s1", "s2", "s3"]):
            p.set_facecolor(GPU_COL[s])
            p.set_edgecolor("white")
        ax[j].set_xticks([1, 2, 3, 4], ["0", "1", "2", "3"])
        ax[j].set_xlabel("GPU")
        ax[j].set_title(lab, fontsize=8.5)
        ax[j].grid(axis="x", visible=False)
        if mul == 100:
            ax[j].set_ylim(0, 100)
        util[k] = {s: round(float(np.median(d)), 2) for s, d in zip(["s0", "s1", "s2", "s3"], data)}
    ax[0].set_ylabel("5-s means")
    fig.tight_layout()
    numbers["fig7"] = {"median": util, "hours_covered": round((tel.wall.max() - tel.wall.min()) / 3600, 2)}
    save(fig, a.out, "fig7_utilisation", meta,
         "GPU utilisation from DCGM hardware counters, 5-s means over the last ~3.6 h of the run (telemetry "
         "attached 2 h in; DCGM profiling counters refresh about every 25-30 s). Some kernel occupies the SMs ~89% of "
         "the time, yet tensor pipes are active ~28% and DRAM bandwidth ~14%: neither compute nor memory bandwidth "
         "is saturated. Deterministic (batch-invariant) Triton attention and small per-step batches are likely "
         "causes; this run does not isolate them.", numbers["fig7"])

    # ---------------- headline table ----------------
    head = {"branches": int(len(br)), "llm_calls": int(len(c)), "prompt_tokens": int(c.prompt_tokens.sum()),
            "completion_tokens": int(c.completion_tokens.sum()),
            "job_makespan_h": numbers["fig2"]["job_makespan_h"],
            "branch_median_s": numbers["fig2"]["median_s"],
            "computed_prompt_tok_s_per_gpu": round(float((c.prompt_tokens - c.cached_tokens).sum()) /
                                                   float(br.dur_s.sum()), 0),
            "hit_rate_pct": numbers["fig5"]["achieved_pct"], "aborted_requests": numbers["fig4"]["aborted_requests"]}
    json.dump({"headline": head, "figures": meta}, open(os.path.join(a.out, "figures.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(head, indent=1))


if __name__ == "__main__":
    main()
