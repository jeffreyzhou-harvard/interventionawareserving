"""Figure for the midterm report, section 2.1 (Workload 1): per-step concurrent-over-sequential wall and
cache hit under FCFS and LPM admission, with the two-branch working set over the KV pool on the top axis.

Reads crossover.json files written by bench/oasis_steptime/crossover.py (runs/modal/*, gitignored) and the
per-call records of one block for the working set. Writes docs/figures/w1_crossover.{pdf,png}.

Usage: python docs/figures/make_w1_crossover.py [--extra-fcfs path/to/rumour1_noout_crossover.json]
"""
import argparse
import collections
import glob
import gzip
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
POOL = 448_503  # KV pool in tokens, A100 80 GB, Qwen3-4B, mem-fraction-static 0.88 (sglang.log)

BLUE, ORANGE = "#2a78d6", "#eb6834"   # dataviz reference palette, slots 1 and 2 (validated)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e4df"


def load(path):
    with open(path) as f:
        return json.load(f)


def working_set(block_dir):
    """step -> (two-branch prompt tokens of the sequential arm) / pool."""
    per = collections.defaultdict(int)
    for f in glob.glob(os.path.join(block_dir, "calls", "iso_int.*.jsonl.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("kind") != "call":
                    continue
                per[r["step"]] += (r.get("usage") or {}).get("prompt_tokens", 0)
    return {s: v / POOL for s, v in per.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-fcfs", default=None, help="crossover.json of another FCFS/LRU run (block 'fcfs')")
    ap.add_argument("--out", default=os.path.join(HERE, "w1_crossover"))
    a = ap.parse_args()

    e2 = load(os.path.join(ROOT, "runs/modal/evict2/crossover.json"))
    e1 = load(os.path.join(ROOT, "runs/modal/evict1/crossover.json"))
    series = {  # label -> (colour, main run rows, repeat runs rows)
        "FCFS / LRU (default)": (BLUE, e2["lru"]["rows"], [e1["lru"]["rows"]]),
        "LPM / LRU": (ORANGE, e2["lpm"]["rows"], [e1["lpm"]["rows"]]),
    }
    if a.extra_fcfs:
        series["FCFS / LRU (default)"][2].append(load(a.extra_fcfs)["fcfs"]["rows"])
    ws = working_set(os.path.join(ROOT, "runs/modal/evict2/pilot/lru"))

    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.3, 4.1), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12})
    steps = [r["step"] for r in e2["lru"]["rows"]]
    post = [s - 4 for s in steps]  # steps after the fork (fork after step 4)

    # (a) cumulative wall, concurrent / sequential
    for label, (col, main, reps) in series.items():
        for rows in reps:
            ax1.plot([r["step"] - 4 for r in rows], [r["ratio"] for r in rows], color=col, lw=0.9, alpha=0.4,
                     solid_capstyle="round")
        ax1.plot(post, [r["ratio"] for r in main], color=col, lw=1.8, solid_capstyle="round", label=label)
        ax1.plot(post, [r["ratio"] for r in main], "o", color=col, ms=2.6, mec="white", mew=0.5)
    ax1.axhline(1.0, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax1.text(post[0] - 0.05, 1.015, "sequential = concurrent", color=INK2, fontsize=6.5, va="bottom")
    ax1.set_ylabel("Concurrent / sequential wall\n(cumulative through step)")
    ax1.set_ylim(0.45, 1.55)
    ax1.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])
    ax1.grid(axis="y", color=GRID, lw=0.5)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.11, 1.0), frameon=False, fontsize=6.5, handlelength=1.6,
               borderaxespad=0.2, title="Admission / eviction", title_fontsize=6.5, alignment="left")
    ax1.text(0.01, 0.02, "thin lines: repeat runs", transform=ax1.transAxes, color=INK2, fontsize=6)
    ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, fontsize=8, fontweight="bold", va="top")

    # top axis: working set over pool
    top = ax1.secondary_xaxis("top")
    top.set_xticks(post)
    top.set_xticklabels([f"{ws[s]:.1f}" for s in steps])
    top.set_xlabel("Two-branch prompt tokens per step / KV pool", labelpad=4)
    top.tick_params(length=2)

    # (b) cache hit per step, concurrent arm (mean of two branches) and sequential arm
    for label, (col, main, reps) in series.items():
        con = [sum(r["hit_con"]) / len(r["hit_con"]) for r in main]
        seq = [sum(r["hit_seq"]) / len(r["hit_seq"]) for r in main]
        ax2.plot(post, con, color=col, lw=1.8, solid_capstyle="round")
        ax2.plot(post, con, "o", color=col, ms=2.6, mec="white", mew=0.5)
        ax2.plot(post, seq, color=col, lw=1.1, ls=(0, (3, 1.5)), alpha=0.85)
    # direct labels for line styles
    ax2.text(post[-1] + 0.12, 0.30, "LPM, concurrent", color=ORANGE, fontsize=6.3, va="center")
    ax2.text(post[-1] + 0.12, 0.44, "LPM, sequential", color=ORANGE, fontsize=6.3, va="center")
    ax2.text(post[-1] + 0.12, 0.185, "FCFS, sequential", color=BLUE, fontsize=6.3, va="center")
    ax2.text(post[-1] + 0.12, 0.02, "FCFS, concurrent", color=BLUE, fontsize=6.3, va="center")
    ax2.plot([], [], color=INK2, lw=1.8, label="concurrent arm")
    ax2.plot([], [], color=INK2, lw=1.1, ls=(0, (3, 1.5)), label="sequential arm")
    ax2.legend(loc="upper right", frameon=False, fontsize=6.5, handlelength=1.8, borderaxespad=0.2)
    ax2.set_ylabel("Prefix-cache hit per step\n(cached / prompt tokens)")
    ax2.set_ylim(-0.03, 1.0)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Simulation step after the fork")
    ax2.set_xticks(post)
    ax2.set_xlim(post[0] - 0.3, post[-1] + 0.3)
    ax2.grid(axis="y", color=GRID, lw=0.5)
    ax2.set_axisbelow(True)
    ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold", va="top")

    for ax in (ax1, ax2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2)
    ax1.spines["top"].set_visible(False)
    fig.subplots_adjust(left=0.19, right=0.78, top=0.88, bottom=0.09)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=300)
    print("wrote", a.out + ".pdf/.png")


if __name__ == "__main__":
    main()
