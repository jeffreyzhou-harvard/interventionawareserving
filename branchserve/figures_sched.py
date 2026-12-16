#!/usr/bin/env python3
"""Figures for the branch-scheduler evaluation (§5.5, Fig. 5a, Appendix C): trace-driven simulation of 63 branches
per A100 shard, calibrated against the sequential run (job 63508559).

Inputs (all written by sched_eval.py / time_model.py from analysis_full/ of that run):
  plans/w250/kv_calib_63508559.json      per-step simulated vs measured hit rate, three cache models
  plans/w250/time_model_63508559.json    NNLS step-time model
  <tables>/calls.csv, <tables>/steps.csv per-branch-step measured durations (time-model fit check)
  <tables>/sched_sweep_v1.json           policies x cache models x arrival orders x 4 shards
  <tables>/sched_cachesize_v1.json       policies x cache sizes x arrival orders (shard s0)
Output: PNG + SVG per figure and figures.json (captions, headline numbers) in --out.
  python branchserve/figures_sched.py --tables outputs/w250_full_seq/analysis_full --out outputs/w250_full_seq/figures_sched
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from figures_w250_full import SLOT, INK, INK2, MUTED, GRID, save  # noqa: E402  (shared style + rcParams)
import time_model as TM  # noqa: E402

SHARDS = ["s0", "s1", "s2", "s3"]
KS = [1, 2, 4, 8, 16, 32, 63]
# fixed colour per entity, never by rank
C_MEAS, C_FIT, C_TWO, C_GPU = INK, SLOT[0], SLOT[1], SLOT[2]
C_AGENT, C_BRANCH, C_SPLIT, C_SEQ = SLOT[0], SLOT[1], SLOT[6], MUTED


def label_end(ax, x, y, text, color=INK2, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=color)


def fig_calibration(calib, out, meta):
    steps = sorted(int(s) for s in calib["shards"]["s1"]["measured_per_step"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sh = calib["shards"]["s1"]  # held out (fit on s0)
    meas = [sh["measured_per_step"][str(s)] for s in steps]
    series = [("fit", C_FIT, f"one LRU tier, C_eff = {calib['c_eff_tokens'] / 1e3:.0f}k tokens (fitted on GPU 0)"),
              ("twotier", C_TWO, "nominal GPU pool + LRU host tier"),
              ("gpu", C_GPU, "nominal GPU pool only")]
    for key, col, lab in series:
        ys = [sh[key]["per_step"][str(s)] for s in steps]
        ax.plot(steps, ys, color=col, lw=2, label=f"{lab}: MAE {sh[key]['step_mae_pp']:.1f} pp")
    ax.plot(steps, meas, color=C_MEAS, lw=0, marker="o", ms=5, label="measured (job 63508559)",
            markeredgecolor="white", markeredgewidth=1.2, zorder=5)
    ax.set_xlabel("simulation step")
    ax.set_ylabel("prefix-cache hit (% of prompt tokens)")
    ax.set_title("The simulator reproduces the measured hit rate per step (GPU 1, held out)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower right", fontsize=7.5)
    maes = {s: round(calib["shards"][s]["fit"]["step_mae_pp"], 2) for s in SHARDS}
    save(fig, out, "sched1_calibration", meta,
         "Per-step prefix-cache hit rate of the sequential run, measured (dots) and replayed through the trace-driven "
         "cache simulator (lines) on GPU 1, which the fit did not see. One effective LRU tier of "
         f"{calib['c_eff_tokens']:,} tokens ({calib['c_eff_over_pool']:.2f}x the {calib['pool_tokens']:,}-token GPU pool) "
         "fitted on GPU 0 matches every shard within 0.8 pp per step; the nominal two-tier and GPU-only models are 3.5 "
         "and 6.9 pp off.", {"step_mae_pp_fit": maes, "c_eff_tokens": calib["c_eff_tokens"]})


def fig_time_model(tm, tables, out, meta):
    rows = TM.load(os.path.join(tables, "calls.csv"), os.path.join(tables, "steps.csv"))
    X = np.array([[1, r[1], r[2], r[3]] for r in rows], float)
    y = np.array([r[4] for r in rows])
    p = X @ np.array([tm["a"], tm["b_computed"], tm["c_cached"], tm["d_maxcomp"]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.scatter(y, p, s=8, color=SLOT[0], alpha=0.35, linewidths=0)
    lim = [0, max(y.max(), p.max()) * 1.04]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")
    ax.set_xlabel("measured step time (s)")
    ax.set_ylabel("predicted step time (s)")
    ax.set_title("Step-time model")
    ins = tm["in_sample"]
    ax.text(0.03, 0.97, f"R² {ins['r2']:.3f}\nMAPE {ins['mape_pct']:.1f}%\n"
            f"total error {ins['total_err_pct']:+.1f}%\n{len(rows):,} branch-steps",
            transform=ax.transAxes, va="top", fontsize=8, color=INK2)
    save(fig, out, "sched2_time_model", meta,
         "Each branch-step of the sequential run: measured duration against the non-negative least-squares model "
         f"t = {tm['b_computed'] * 1e3:.3f} ms x computed tokens + {tm['c_cached'] * 1e3:.3f} ms x cached tokens + "
         f"{tm['d_maxcomp'] * 1e3:.2f} ms x longest completion (intercept fitted as 0 under non-negative least squares, so a schedule with fewer "
         "group-steps gets no credit for skipping per-step overhead). Leave-one-shard-out total error is at most "
         f"{max(v['total_err_pct'] for v in tm['leave_one_shard_out'].values()):.1f}%.",
         {"r2": ins["r2"], "mape_pct": ins["mape_pct"]})


def rows_by(d):
    return {(r["cache"], r["arrival"], r["policy"], r["shard"]): r for r in d["rows"]}


def fig_policy(sweep, out, meta):
    R = rows_by(sweep)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    hrs = lambda arr, pol: np.array([R[("fit", arr, pol, s)]["makespan_s"] / 3600 for s in SHARDS])  # noqa: E731
    nums = {}
    for arr, col, lab in (("agent", C_AGENT, "fixed groups of K, agent-major arrival"),
                          ("branch", C_BRANCH, "fixed groups of K, branch-major arrival")):
        pols = ["seq"] + [f"fixed{k}" for k in KS[1:]]
        m = np.array([hrs(arr, p).mean() for p in pols])
        lo = np.array([hrs(arr, p).min() for p in pols])
        hi = np.array([hrs(arr, p).max() for p in pols])
        ax.fill_between(KS, lo, hi, color=col, alpha=0.15, linewidth=0)
        ax.plot(KS, m, color=col, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.2, label=lab)
        nums[arr] = dict(zip(map(str, KS), np.round(m, 3).tolist()))
    for pol, ls, lab in (("adaptive_dfs", "-", "capacity split tree, DFS"), ("adaptive_bfs", ":", "capacity split tree, BFS")):
        v = hrs("agent", pol).mean()
        ax.axhline(v, color=C_SPLIT, ls=ls, lw=1.5, label=f"{lab} ({v:.2f} h)")
        nums[pol] = round(float(v), 3)
    v = hrs("branch", "seq_flush").mean()
    ax.axhline(v, color=C_SEQ, ls="--", lw=1.5, label=f"sequential as run: flush per branch ({v:.2f} h)")
    nums["seq_flush"] = round(float(v), 3)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel("branches run together (K), of 63 per GPU")
    ax.set_ylabel("predicted makespan per GPU (h)")
    ax.set_title("Bigger groups are faster; splitting as the cache fills is not")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, out, "sched3_policy", meta,
         "Predicted makespan of one GPU's 63 branches x 10 steps (mean over the 4 shards, band = min-max) for fixed "
         "group sizes K run one group after another, under the calibrated cache. Makespan falls monotonically with K: "
         f"all 63 together take {nums['agent']['63']:.2f} h against {nums['seq_flush']:.2f} h for the sequential "
         f"schedule as run. The capacity split tree (groups shrink from 63 to 1 as the predicted working set "
         f"outgrows the cache) takes {nums['adaptive_dfs']:.2f} h (DFS) / {nums['adaptive_bfs']:.2f} h (BFS), worse "
         "than K = 16.", nums)


def fig_per_step(sweep, out, meta):
    R = rows_by(sweep)
    steps = sorted(int(s) for s in R[("fit", "agent", "fixed63", "s0")]["per_step"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sizes = R[("fit", "agent", "adaptive_dfs", "s0")]["sizes"]
    series = [("fixed63", C_AGENT, "all 63 together"), ("fixed16", SLOT[2], "groups of 16"),
              ("adaptive_dfs", C_SPLIT, "capacity split tree (DFS)"), ("seq_flush", C_SEQ, "sequential as run")]
    nums = {}
    for pol, col, lab in series:
        arr = "branch" if pol == "seq_flush" else "agent"
        ps = R[("fit", arr, pol, "s0")]["per_step"]
        ys = [ps[str(s)] for s in steps]
        ax.plot(steps, ys, color=col, lw=2, label=lab)
        nums[pol] = [round(v, 1) for v in ys]
    for s in steps:
        ax.annotate(str(sizes[str(s)] if isinstance(next(iter(sizes)), str) else sizes[s]), (s, 0), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7, color=C_SPLIT)
    ax.text(steps[0] - 0.3, 9, "split-tree group size per step:", fontsize=7, color=C_SPLIT, ha="left", va="bottom")
    ax.set_xlim(steps[0] - 0.5, steps[-1] + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xlabel("simulation step")
    ax.set_ylabel("prefix-cache hit (% of prompt tokens)")
    ax.set_title("Splitting gives up cross-branch reuse at the steps that need it most")
    ax.legend(fontsize=7.5, loc="upper right")
    save(fig, out, "sched4_per_step", meta,
         "Simulated hit rate per step on GPU 0 (calibrated cache, agent-major arrival). Prompts grow every step, so "
         "late steps carry most tokens. The split tree cuts groups to 1-3 branches there; all 63 together keep the "
         "highest hit at every late step: the cache does not thrash, because same-agent calls run back to back and "
         "each agent's shared prefix is reused while resident. Numbers under the axis: the split tree's group size.",
         {**nums, "split_sizes": sizes})


def fig_cachesize(cs, out, meta):
    R = rows_by(cs)
    caches = sorted({r["cache"] for r in cs["rows"]}, key=lambda c: int(c[1:]))
    xs = [int(c[1:]) / 1e3 for c in caches]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    nums = {}
    h = lambda c, arr, pol: R[(c, arr, pol, "s0")]["makespan_s"] / 3600  # noqa: E731
    best_b = [min(h(c, "branch", f"fixed{k}") for k in KS[1:]) for c in caches]
    lines = [("all 63, agent-major", C_AGENT, "-", [h(c, "agent", "fixed63") for c in caches]),
             ("all 63, branch-major", C_BRANCH, "-", [h(c, "branch", "fixed63") for c in caches]),
             ("best fixed K, branch-major", C_BRANCH, ":", best_b),
             ("capacity split tree (DFS)", C_SPLIT, "-", [h(c, "agent", "adaptive_dfs") for c in caches]),
             ("sequential, no flush", C_SEQ, "--", [h(c, "branch", "seq") for c in caches])]
    for lab, col, ls, ys in lines:
        ax.plot(xs, ys, color=col, ls=ls, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1.2,
                label=lab)
        nums[lab] = [round(v, 3) for v in ys]
    ax.axvline(431.283, color=GRID, lw=1.5, zorder=0)
    ax.text(431.283, 4.6, " A100 GPU\n KV pool", fontsize=7, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(xs, [f"{x:.0f}k" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("prefix-cache capacity (tokens)")
    ax.set_ylabel("predicted makespan, GPU 0 (h)")
    ax.set_title("Request order, not group size, decides whether a small cache thrashes")
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, out, "sched5_cachesize", meta,
         "Predicted makespan of GPU 0's 63 branches as the cache shrinks from the calibrated 682k tokens to 63k (about "
         "a MIG slice's pool). With agent-major arrival all 63 together stay near 4.4 h at every size. Arriving "
         "branch by branch (each client sends its step's calls at once), SGLang's longest-prefix-match falls back to "
         "FCFS above 128 waiting requests and large groups thrash: at 63k all 63 take "
         f"{nums['all 63, branch-major'][0]:.2f} h and the best fixed group (K=4) {nums['best fixed K, branch-major'][0]:.2f} h. "
         "The split tree collapses to one branch at a time when the cache is small.", nums)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True)
    ap.add_argument("--plans", default=os.path.join(HERE, "plans", "w250"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = []
    calib = json.load(open(os.path.join(a.plans, "kv_calib_63508559.json")))
    tm = json.load(open(os.path.join(a.plans, "time_model_63508559.json")))
    sweep = json.load(open(os.path.join(a.tables, "sched_sweep_v1.json")))
    cs = json.load(open(os.path.join(a.tables, "sched_cachesize_v1.json")))
    fig_calibration(calib, a.out, meta)
    fig_time_model(tm, a.tables, a.out, meta)
    fig_policy(sweep, a.out, meta)
    fig_per_step(sweep, a.out, meta)
    fig_cachesize(cs, a.out, meta)
    json.dump(meta, open(os.path.join(a.out, "figures.json"), "w"), indent=1, default=str)
    for m in meta:
        print(m["name"], json.dumps(m["numbers"], default=str)[:300])


if __name__ == "__main__":
    main()
