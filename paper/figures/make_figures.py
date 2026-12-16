#!/usr/bin/env python3
"""Figures 1-4 of the report, sized for one column (3.25 in).

Output files and the report figures they are:
  fig1_fork_concept   Fig. 1  fork and agent-major grouping (schematic)
  fig2_token_split    Fig. 2  prompt tokens by what happened to them, per step
  fig4_memory         Fig. 3  cache tokens needed per step against the GPU and host pools
  fig3_reuse_by_step  Fig. 4  prefix reuse by step

Usage: python3 paper/figures/make_figures.py    # writes fig*.pdf and fig*.png next to this file

Inputs in data/, all from the sequential baseline run (job 63508559), so the figures rebuild without the run:
  data/waste_seq.json       branchserve/waste_classify.py seq --analysis <w250_full_seq>/analysis_full
  data/memory_by_step.json  distinct and total 32-token prefix blocks per step on shard s0, computed from
                            branchserve/kv_sim.py's chains.pkl (kv_sim.py extract); no script here writes it
  data/fig5_reuse.json      the fig5_reuse entry of figures.json written by branchserve/figures_w250_full.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
W = 3.25  # ICML column width, inches

# Categorical slots 1-4 (validated: CVD and normal-vision separation pass on white).
REUSED, WITHIN, ACROSS, NEW = "#257de0", "#f47230", "#00b894", "#f2a600"
# The memory figure (Fig. 3) plots other entities: slots 7, 5, 6 (validated as a set).
ONE, ALL, DISTINCT = "#6a4ce2", "#ee7fac", "#008a17"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})
STEPS = list(range(7, 17))


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig2_token_split():
    """Report Fig. 2: prompt tokens per step split into reused, wasted within a branch, wasted across branches, new."""
    w = json.load(open(os.path.join(D, "waste_seq.json")))
    cats = [("hit", "Reused", REUSED), ("own_miss", "Wasted within a branch", WITHIN),
            ("cross", "Wasted across branches", ACROSS), ("new", "New", NEW)]
    tot = sum(w["total"].values())
    fig, ax = plt.subplots(figsize=(W, 2.1))
    bottom = [0.0] * len(STEPS)
    for key, label, col in cats:
        vals = [w["by_step"][str(s)].get(key, 0) / 1e6 for s in STEPS]
        share = 100 * w["total"][key] / tot
        ax.bar(STEPS, vals, bottom=bottom, width=0.72, color=col, edgecolor="white", linewidth=0.6,
               label=f"{label} ({share:.0f}%)")
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(STEPS)
    ax.set_xlabel("Simulation step (fork after step 6)")
    ax.set_ylabel("Prompt tokens (millions)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h[::-1], lab[::-1], frameon=False, loc="upper left", handlelength=1.0, borderaxespad=0.2)
    save(fig, "fig2_token_split")


def fig3_reuse_by_step():
    """Report Fig. 4 (file fig3_reuse_by_step): reusable and achieved prefix reuse per step."""
    f = json.load(open(os.path.join(D, "fig5_reuse.json")))["numbers"]["by_step"]
    series = [("other", "Reusable across branches", ACROSS), ("within", "Reusable within a branch", WITHIN),
              ("achieved", "Served from baseline cache", REUSED)]
    fig, ax = plt.subplots(figsize=(W, 2.0))
    for key, label, col in series:
        ys = [f[str(s)][key] for s in STEPS]
        ax.plot(STEPS, ys, color=col, linewidth=1.5, marker="o", markersize=3, label=label)
        dy = {"other": 4, "within": -4}.get(key, 0)
        ax.annotate(f"{ys[-1]:.0f}%", (STEPS[-1], ys[-1]), xytext=(4, dy), textcoords="offset points",
                    va="center", fontsize=6.5, color=TEXT)
    ax.annotate(f"{f['7']['other']:.1f}%", (7, f["7"]["other"]), xytext=(4, 2), textcoords="offset points",
                va="bottom", fontsize=6.5, color=TEXT)
    ax.set_xticks(STEPS)
    ax.set_xlim(6.6, 17.2)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Simulation step (fork after step 6)")
    ax.set_ylabel("Share of prompt tokens (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.6,
              columnspacing=1.0)
    save(fig, "fig3_reuse_by_step")


def fig4_memory():
    """Report Fig. 3 (file fig4_memory): cache tokens needed per step on one GPU shard."""
    m = json.load(open(os.path.join(D, "memory_by_step.json")))["s0"]
    pool, both = 431_000, 1_077_500  # GPU KV pool; plus the host tier at 1.5x the pool
    series = [("all", "All 63 branches, all tokens", ALL), ("distinct", "All 63 branches, distinct tokens", DISTINCT),
              ("one_med", "One branch (median)", ONE)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for key, label, col in series:
        ys = [m[str(s)][key] for s in STEPS]
        ax.plot(STEPS, ys, color=col, linewidth=1.5, marker="o", markersize=3, label=label)
    for y, label in [(both, "GPU + host: 1.08M"), (pool, "GPU: 431k")]:
        ax.axhline(y, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.annotate(label, (16.9, y), xytext=(0, 2), textcoords="offset points", ha="right", va="bottom",
                    fontsize=6.5, color=TEXT2)
    ax.set_yscale("log")
    ax.set_yticks([1e5, 3e5, 1e6, 3e6, 1e7, 3e7])
    ax.set_yticklabels(["100k", "300k", "1M", "3M", "10M", "30M"])
    ax.minorticks_off()
    ax.set_ylim(9e4, 2.5e8)
    ax.set_xticks(STEPS)
    ax.set_xlim(6.6, 17.0)
    ax.set_xlabel("Simulation step (fork after step 6)")
    ax.set_ylabel("Cache tokens needed (log scale)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.2, ncol=1)
    save(fig, "fig4_memory")


def fig1_concept():
    """Report Fig. 1. Schematic: one history forks into branches; at a step, one agent's calls are grouped across branches."""
    fig, ax = plt.subplots(figsize=(W, 1.75))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.3, 5.4)
    ax.axis("off")
    ys = [4.4, 3.4, 2.4, 1.0]  # three branches, a gap for "...", the last branch
    # shared history and fork
    ax.plot([0.2, 2.0], [2.7, 2.7], color=TEXT, linewidth=2.2, solid_capstyle="round")
    ax.text(1.1, 2.95, "shared history", ha="center", va="bottom", fontsize=6.5, color=TEXT)
    ax.text(1.1, 2.45, "steps 1–5", ha="center", va="top", fontsize=6, color=TEXT2)
    for i, y in enumerate(ys):
        ax.plot([2.0, 2.8, 9.8], [2.7, y, y], color=TEXT2, linewidth=1.0)
    ax.text(3.0, 1.75, "⋮", ha="left", va="center", fontsize=9, color=TEXT2)
    ax.text(1.1, 0.75, "fork (step 6)", ha="center", va="center", fontsize=6, color=TEXT2)
    ax.plot([2.0, 2.0], [0.95, 2.55], color=TEXT2, linewidth=0.5, linestyle=(0, (2, 2)))
    labels = ["control", "branch 1", "branch 2", "branch 250"]
    for y, lab in zip(ys, labels):
        ax.text(9.85, y + 0.12, lab, ha="right", va="bottom", fontsize=6, color=TEXT2)
    # one step's calls for agent a, one per branch: shared prefix + branch-specific tail
    x0, wp, wt, h = 4.6, 1.5, 0.55, 0.42
    for i, y in enumerate(ys):
        ax.add_patch(FancyBboxPatch((x0, y - h / 2), wp, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=ACROSS, edgecolor="white", linewidth=0.8))
        ax.add_patch(FancyBboxPatch((x0 + wp + 0.04, y - h / 2), wt + 0.12 * i, h,
                                    boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=NEW, edgecolor="white", linewidth=0.8))
    # group outline
    ax.add_patch(FancyBboxPatch((x0 - 0.15, ys[-1] - h / 2 - 0.15), wp + wt + 0.75, ys[0] - ys[-1] + h + 0.3,
                                boxstyle="round,pad=0,rounding_size=0.12", facecolor="none",
                                edgecolor=TEXT, linewidth=0.8, linestyle=(0, (3, 2))))
    ax.text(x0 + (wp + wt + 0.45) / 2, ys[0] + h / 2 + 0.25, "step t: agent a's calls, sent as one group",
            ha="center", va="bottom", fontsize=6.5, color=TEXT)
    # legend for the two parts of a prompt
    for ly, col, txt in [(0.42, ACROSS, "shared prefix, computed once"), (0.0, NEW, "branch-specific suffix")]:
        ax.add_patch(FancyBboxPatch((6.6, ly - 0.12), 0.28, 0.24, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=col, edgecolor="none"))
        ax.text(6.98, ly, txt, ha="left", va="center", fontsize=6, color=TEXT)
    save(fig, "fig1_fork_concept")


if __name__ == "__main__":
    fig1_concept()
    fig2_token_split()
    fig3_reuse_by_step()
    fig4_memory()
    print("wrote", sorted(f for f in os.listdir(HERE) if f.endswith(".pdf")))
