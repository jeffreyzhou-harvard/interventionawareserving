"""Figure for the midterm report, section 2.1 (Workload 1): per-step concurrent-over-sequential wall and
cache hit under FCFS and LPM admission, with the two-branch working set over the KV pool on the top axis.

Reads crossover.json files written by bench/oasis_steptime/crossover.py (runs/modal/*, gitignored) and the
per-call records of one block for the working set. Writes docs/figures/w1_crossover.{pdf,png,svg}.

Styling follows the plot-styling / scientific-figure skills (neuromechanist/research-skills): SciencePlots
"science" + "nature" styles (serif text, which matches the ICML body font), Okabe-Ito colours, text kept as
<text> in the SVG so font sizes can be validated (all >= 6.5 pt), transparent tight bounding box, ICML
column width (3.25 in). Without SciencePlots installed the script falls back to matplotlib defaults with
the same sizes.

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

BLUE, VERMILION = "#0072B2", "#D55E00"  # Okabe-Ito
INK2, GRID = "#444444", "#e6e4df"


def load(path):
    with open(path) as f:
        return json.load(f)


def working_set(block_dir):
    """step -> (two-branch prompt tokens of the sequential arm) / pool."""
    per = collections.defaultdict(int)
    for f in glob.glob(os.path.join(block_dir, "calls", "iso_int.*.jsonl*")):
        with (gzip.open if f.endswith(".gz") else open)(f, "rt") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("kind") != "call":
                    continue
                per[r["step"]] += (r.get("usage") or {}).get("prompt_tokens", 0)
    return {s: v / POOL for s, v in per.items()}


def style():
    try:
        import scienceplots  # noqa: F401  (registers the styles)
        plt.style.use(["science", "nature", "no-latex"])
    except ImportError:
        pass
    plt.rcParams.update({
        "svg.fonttype": "none",
        "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.prop_cycle": plt.cycler(color=[BLUE, VERMILION, "#009E73", "#CC79A7"]),
        "xtick.direction": "out", "ytick.direction": "out", "xtick.top": False, "ytick.right": False,
        "xtick.minor.visible": False, "ytick.minor.visible": False,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-fcfs", default=None, help="crossover.json of another FCFS/LRU run (block 'fcfs')")
    ap.add_argument("--out", default=os.path.join(HERE, "w1_crossover"))
    a = ap.parse_args()
    style()

    e2 = load(os.path.join(ROOT, "runs/modal/evict2/crossover.json"))
    e1 = load(os.path.join(ROOT, "runs/modal/evict1/crossover.json"))
    series = {  # label -> (colour, main run rows, repeat runs rows)
        "FCFS / LRU (default)": (BLUE, e2["lru"]["rows"], [e1["lru"]["rows"]]),
        "LPM / LRU": (VERMILION, e2["lpm"]["rows"], [e1["lpm"]["rows"]]),
    }
    if a.extra_fcfs:
        series["FCFS / LRU (default)"][2].append(load(a.extra_fcfs)["fcfs"]["rows"])
    ws = working_set(os.path.join(ROOT, "runs/modal/evict2/pilot/lru"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.25, 3.9), sharex=True,
                                   gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.1})
    steps = [r["step"] for r in e2["lru"]["rows"]]
    post = [s - 4 for s in steps]  # steps after the fork (fork after step 4)

    # (a) cumulative wall, concurrent / sequential
    for label, (col, main, reps) in series.items():
        for rows in reps:
            ax1.plot([r["step"] - 4 for r in rows], [r["ratio"] for r in rows], color=col, lw=0.7, alpha=0.4)
        ax1.plot(post, [r["ratio"] for r in main], color=col, lw=1.4, marker="o", ms=2.4, mec="white",
                 mew=0.4, label=label)
    ax1.axhline(1.0, color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax1.text(post[0] - 0.05, 1.015, "sequential = concurrent", color=INK2, fontsize=6, va="bottom")
    ax1.set_ylabel("Concurrent / sequential wall\n(cumulative through step)")
    ax1.set_ylim(0.45, 1.55)
    ax1.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])
    ax1.legend(loc="upper left", bbox_to_anchor=(0.1, 1.0), frameon=False, title="Admission / eviction",
               title_fontsize=6.5, alignment="left", handlelength=1.6)
    ax1.text(0.01, 0.03, "thin lines: repeat runs", transform=ax1.transAxes, color=INK2, fontsize=6)
    ax1.text(0.02, 0.96, "(a)", transform=ax1.transAxes, fontsize=8, fontweight="bold", va="top")
    top = ax1.secondary_xaxis("top")
    top.set_xticks(post)
    top.set_xticklabels([f"{ws[s]:.1f}" for s in steps])
    top.set_xlabel("Two-branch prompt tokens per step / KV pool")
    top.tick_params(direction="out")

    # (b) cache hit per step, concurrent arm (mean of two branches) and sequential arm
    for label, (col, main, reps) in series.items():
        con = [sum(r["hit_con"]) / len(r["hit_con"]) for r in main]
        seq = [sum(r["hit_seq"]) / len(r["hit_seq"]) for r in main]
        ax2.plot(post, con, color=col, lw=1.4, marker="o", ms=2.4, mec="white", mew=0.4)
        ax2.plot(post, seq, color=col, lw=0.9, ls=(0, (3, 1.5)), alpha=0.85)
    for y, txt, col in [(0.30, "LPM, concurrent", VERMILION), (0.44, "LPM, sequential", VERMILION),
                        (0.185, "FCFS, sequential", BLUE), (0.02, "FCFS, concurrent", BLUE)]:
        ax2.text(post[-1] + 0.12, y, txt, color=col, fontsize=6, va="center")
    ax2.plot([], [], color=INK2, lw=1.4, label="concurrent arm")
    ax2.plot([], [], color=INK2, lw=0.9, ls=(0, (3, 1.5)), label="sequential arm")
    ax2.legend(loc="upper right", frameon=False, handlelength=1.8)
    ax2.set_ylabel("Prefix-cache hit per step\n(cached / prompt tokens)")
    ax2.set_ylim(-0.03, 1.0)
    ax2.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_xlabel("Simulation step after the fork")
    ax2.set_xticks(post)
    ax2.set_xlim(post[0] - 0.3, post[-1] + 0.3)
    ax2.text(0.02, 0.96, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold", va="top")

    for ax in (ax1, ax2):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)

    for ext in ("svg", "pdf"):
        fig.savefig(f"{a.out}.{ext}", bbox_inches="tight", transparent=True)
    fig.savefig(f"{a.out}.png", bbox_inches="tight", dpi=300, facecolor="white")
    print("wrote", a.out + ".{svg,pdf,png}")


if __name__ == "__main__":
    main()
