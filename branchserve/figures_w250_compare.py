#!/usr/bin/env python3
"""Comparison figures: the full w250 run with every serving optimization (job 64557587) against the sequential
baseline (job 63508559). Same workload (251 branches x LLM steps 7-16, Qwen3-4B, SGLang 0.5.10.post1 deterministic),
same node type (4 x A100-SXM4-80GB, one SGLang server per GPU, the same 63/63/63/62 branch split).

Baseline: each GPU runs its branches one at a time, cache flushed before each branch (HiCache LRU).
Optimized: each GPU runs all its branches in lockstep; calls of a step are released in agent order; byte-identical
calls are served once (proxy memo); schedule-aware eviction and prefetch; HiCache load-back waits on the forward
stream; CUDA graphs up to batch 256.

Token and identity numbers use the 243 branches that lost no call in either run (8 branches lost one call to a
dropped proxy connection, which made the agent skip an action and the branch diverge; see adaptive_scheduler.md
section 8). Times and GPU telemetry cover the whole run (all 251 branches), since branches share the GPU.

Inputs: <base>/analysis_full (analyze_w250_full.py), <opt>/analysis_fullsys (fullsys_tables.py + the telemetry
function of analyze_w250_full.py), <opt>/prelim_vs_seq.json (fullsys_vs_seq.py). Output: PNG + SVG per figure and
figures.json (captions, headline numbers).
  python figures_w250_compare.py --base outputs/w250_full_seq/analysis_full --opt outputs/w250_fullsys --out outputs/w250_fullsys/figures
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reference categorical palette (dataviz skill); validated: runs (blue/orange) and token categories (purple/green/amber).
BASE_C, OPT_C = "#eb6834", "#2a78d6"
COMP_C, CACHE_C, MEMO_C = "#6250d6", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
LOST = {"b213", "b118", "b202", "b3", "b24", "b1", "b2", "b6"}  # branches that lost a call in either run
JOB = {"base": {"id": "63508559", "elapsed_s": 5 * 3600 + 48 * 60 + 4, "tres_s": 72321292.0},
       "opt": {"id": "64557587", "elapsed_s": 2 * 3600 + 56 * 60 + 45, "tres_s": 36725115.0}}
GPUS = ["s0", "s1", "s2", "s3"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold",
    "axes.titlelocation": "left", "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
})


def save(fig, out, name, meta, caption, numbers=None):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    meta.append({"name": name, "caption": caption, "numbers": numbers or {}})


def hbar_label(ax, rect, text, inside=True, color="white"):
    x = rect.get_x() + rect.get_width() / 2 if inside else rect.get_x() + rect.get_width()
    ax.text(x + (0 if inside else 0.01 * ax.get_xlim()[1]), rect.get_y() + rect.get_height() / 2, text,
            ha="center" if inside else "left", va="center", fontsize=8, color=color if inside else INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta, head = [], {}

    bc = pd.read_csv(os.path.join(a.base, "calls.csv"), usecols=["shard", "branch", "step", "prompt_tokens",
                                                                    "completion_tokens", "cached_tokens"])
    oc = pd.read_csv(os.path.join(a.opt, "analysis_fullsys", "calls.csv"))
    oc = oc[oc["memo"] != "memo"]  # a stray header row, if any
    for c in ("step", "prompt_tokens", "completion_tokens", "cached_tokens"):
        oc[c] = pd.to_numeric(oc[c])
    bc = bc[(bc["step"] >= 7) & ~bc["branch"].isin(LOST)]
    oc = oc[(oc["step"] >= 7) & ~oc["branch"].isin(LOST)]
    oc["avoided"] = oc["memo"].isin(["wait", "hit"])
    srv = oc[~oc["avoided"]]
    prelim = json.load(open(os.path.join(a.opt, "prelim_vs_seq.json")))
    item = {s: (prelim["shards"][str(i)]["wall_base_s"], prelim["shards"][str(i)]["wall_sys_s"])
            for i, s in enumerate(GPUS)}

    # ---------------- 1. time and cost per GPU
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.45})
    y = np.arange(len(GPUS))
    h = 0.36
    rb = ax.barh(y - h / 2 - 0.01, [item[s][0] / 3600 for s in GPUS], h, color=BASE_C, label="Sequential baseline")
    ro = ax.barh(y + h / 2 + 0.01, [item[s][1] / 3600 for s in GPUS], h, color=OPT_C, label="All optimizations")
    ax.set_yticks(y, [f"GPU {i}" for i in range(4)])
    ax.invert_yaxis()
    ax.set_xlabel("Time to run the GPU's 62-63 branches (hours)")
    ax.set_xlim(0, 6.6)
    for s, r1, r2 in zip(GPUS, rb, ro):
        hbar_label(ax, r1, f"{item[s][0] / 3600:.2f} h", inside=False)
        hbar_label(ax, r2, f"{item[s][1] / 3600:.2f} h  ({item[s][0] / item[s][1]:.2f}x)", inside=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, fontsize=8)
    ax.set_title("Time per GPU")
    ax.grid(axis="y", visible=False)
    labels = ["Job wall time\n(hours)", "GPU cost\n(M TRES-s)"]
    vb = [JOB["base"]["elapsed_s"] / 3600, JOB["base"]["tres_s"] / 1e6]
    vo = [JOB["opt"]["elapsed_s"] / 3600, JOB["opt"]["tres_s"] / 1e6]
    # two measures with different units: one small panel each, indexed to the baseline = 100
    yy = np.arange(2)
    b1 = ax2.barh(yy - h / 2 - 0.01, [100, 100], h, color=BASE_C)
    b2 = ax2.barh(yy + h / 2 + 0.01, [100 * o / b for o, b in zip(vo, vb)], h, color=OPT_C)
    ax2.set_yticks(yy, labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 135)
    ax2.set_xlabel("Relative to the baseline (= 100)")
    for r, v, f in zip(b1, vb, ["{:.2f} h", "{:.1f}M"]):
        hbar_label(ax2, r, f.format(v), inside=False)
    for r, v, f in zip(b2, vo, ["{:.2f} h", "{:.1f}M"]):
        hbar_label(ax2, r, f.format(v), inside=False)
    ax2.set_title("Whole job")
    ax2.grid(axis="y", visible=False)
    sp = sum(v[0] for v in item.values()) / sum(v[1] for v in item.values())
    head.update(speedup_item_time=round(sp, 3), job_elapsed_h={"base": round(vb[0], 2), "opt": round(vo[0], 2)},
                tres_s={"base": JOB["base"]["tres_s"], "opt": JOB["opt"]["tres_s"]},
                speedup_job=round(vb[0] / vo[0], 3))
    save(fig, a.out, "cmp1_time", meta,
         "Time and cost, sequential baseline (job 63508559) against all optimizations (job 64557587), same node type "
         "(4 x A100-SXM4-80GB) and the same branch split. Left: wall time of each GPU's run item (all its branches, "
         "client start-up included), with the speed-up. Right: Slurm elapsed time of the whole job and its fairshare "
         "charge (TRES-seconds, exclusive node), baseline = 100.",
         {"item_s": item, "speedup": round(sp, 3)})

    # ---------------- 2. time per simulated step
    bs = pd.read_csv(os.path.join(a.base, "steps.csv"))
    bs = bs[bs["n_llm"] > 0].groupby(["shard", "step"])["dur_s"].sum().unstack(0)
    os_ = pd.read_csv(os.path.join(a.opt, "analysis_fullsys", "steps.csv")).pivot(index="step", columns="shard",
                                                                                   values="dur_s")
    steps = list(bs.index)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.1), gridspec_kw={"wspace": 0.3})
    for df, c, lab in ((bs, BASE_C, "Sequential baseline"), (os_, OPT_C, "All optimizations")):
        m = df.mean(1) / 60
        ax.fill_between(df.index, df.min(1) / 60, df.max(1) / 60, color=c, alpha=0.18, lw=0)
        ax.plot(df.index, m, color=c, marker="o", ms=4)
        ax.annotate(lab, (df.index[-1], m.iloc[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
    ax.set_xlabel("Simulated step")
    ax.set_ylabel("Minutes per step, per GPU")
    ax.set_xticks(steps)
    ax.set_xlim(steps[0] - 0.3, steps[-1] + 3.2)
    ax.set_ylim(0)
    ax.set_title("Time per step")
    ratio = (bs / os_)
    ax2.axhline(1, color=MUTED, lw=1)
    ax2.fill_between(ratio.index, ratio.min(1), ratio.max(1), color=OPT_C, alpha=0.18, lw=0)
    ax2.plot(ratio.index, ratio.mean(1), color=OPT_C, marker="o", ms=4)
    for s_, v in ratio.mean(1).items():
        ax2.annotate(f"{v:.1f}x", (s_, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5,
                     color=INK2)
    ax2.set_xlabel("Simulated step")
    ax2.set_ylabel("Baseline time / optimized time")
    ax2.set_xticks(steps)
    ax2.set_yscale("log")
    ax2.set_yticks([1, 2, 5, 10, 20, 40], ["1x", "2x", "5x", "10x", "20x", "40x"])
    ax2.minorticks_off()
    ax2.set_ylim(0.8, 80)
    ax2.set_title("Speed-up per step")
    save(fig, a.out, "cmp2_steps", meta,
         "Time per simulated step on each GPU. Baseline: sum over the GPU's branches of each branch's step time "
         "(branches run one after another). Optimized: wall time of the lockstep step (all branches together). "
         "Band: min-max over the 4 GPUs. Right: ratio of the two (log scale). Early steps gain most: most agents' prompts are still identical across branches, "
         "so the memo answers them once.",
         {"base_min": (bs / 60).round(2).to_dict(), "opt_min": (os_ / 60).round(2).to_dict(),
          "speedup_mean": ratio.mean(1).round(3).to_dict()})

    # ---------------- 3. where the work went (243 branches)
    bP, bC, bD = bc["prompt_tokens"].sum(), bc["cached_tokens"].sum(), bc["completion_tokens"].sum()
    oP, oC, oD = srv["prompt_tokens"].sum(), srv["cached_tokens"].sum(), srv["completion_tokens"].sum()
    oM, oMD = oc.loc[oc["avoided"], "prompt_tokens"].sum(), oc.loc[oc["avoided"], "completion_tokens"].sum()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.08})
    rows = [("Sequential\nbaseline", [bP - bC, bC, 0]), ("All\noptimizations", [oP - oC, oC, oM])]
    cats = [("Computed (prefill)", COMP_C), ("Served from prefix cache", CACHE_C), ("Skipped: memo answer", MEMO_C)]
    tot = bP
    for i, (lab, vals) in enumerate(rows):
        left = 0
        for (cn, col), v in zip(cats, vals):
            if v <= 0:
                continue
            r = ax.barh(i, v / 1e6, 0.6, left=left / 1e6, color=col, edgecolor=SURF, linewidth=2,
                        label=cn if i == 1 else None)[0]
            if v / tot > 0.06:
                ax.text(left / 1e6 + v / 2e6, i, f"{v / 1e6:.0f}M\n{100 * v / tot:.0f}%", ha="center", va="center",
                        fontsize=7.5, color=INK)
            left += v
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Prompt tokens, millions (243 branches; % of the baseline's total)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8)
    ax.set_title("Prompt tokens")
    ax.grid(axis="y", visible=False)
    rows2 = [("Sequential\nbaseline", [bD, 0]), ("All\noptimizations", [oD, oMD])]
    for i, (lab, vals) in enumerate(rows2):
        left = 0
        for (cn, col), v in zip([("Generated", COMP_C), ("Skipped: memo answer", MEMO_C)], vals):
            if v <= 0:
                continue
            ax2.barh(i, v / 1e6, 0.6, left=left / 1e6, color=col, edgecolor=SURF, linewidth=2)
            ax2.text(left / 1e6 + v / 2e6, i, f"{v / 1e6:.2f}M\n{100 * v / bD:.0f}%", ha="center", va="center",
                     fontsize=7.5, color=INK if col == MEMO_C else "white")
            left += v
    ax2.set_yticks([0, 1], ["", ""])
    ax2.invert_yaxis()
    ax2.set_xlabel("Output tokens, millions")
    ax2.set_title("Output tokens")
    ax2.grid(axis="y", visible=False)
    nums = {"base": {"prompt": int(bP), "cached": int(bC), "computed": int(bP - bC), "output": int(bD),
                     "calls": int(len(bc))},
            "opt": {"prompt_to_server": int(oP), "cached": int(oC), "computed": int(oP - oC), "memo_prompt": int(oM),
                    "output_generated": int(oD), "memo_output": int(oMD), "calls": int(len(oc)),
                    "memo_calls": int(oc["avoided"].sum())}}
    head.update(work_243=nums, computed_prefill_reduction=round(1 - (oP - oC) / (bP - bC), 4),
                hit_rate_server_pct={"base": round(100 * bC / bP, 1), "opt": round(100 * oC / oP, 1)},
                memo_call_share_pct=round(100 * oc["avoided"].mean(), 1))
    save(fig, a.out, "cmp3_work", meta,
         "Where the work went, over the 243 branches that lost no call in either run. Left: every prompt token is "
         "either computed in prefill, served from SGLang's prefix cache, or never sent because the proxy answered a "
         "byte-identical call (same prompt, same seed) from a call already in flight or done (memo). Right: output "
         "tokens generated by the server, and those the memo answers carried instead.", nums)

    # ---------------- 4. reuse by step
    def by_step(df, avoided=None):
        g = df.groupby("step")
        out = pd.DataFrame({"computed": g["prompt_tokens"].sum() - g["cached_tokens"].sum(),
                            "cached": g["cached_tokens"].sum()})
        out["memo"] = avoided.groupby("step")["prompt_tokens"].sum() if avoided is not None else 0
        out = out.fillna(0)
        return out.div(out.sum(1), axis=0) * 100
    sb = by_step(bc)
    so = by_step(srv, oc[oc["avoided"]])
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.0), sharey=True)
    for ax, df, title in ((axs[0], sb, "Sequential baseline"), (axs[1], so, "All optimizations")):
        bottom = np.zeros(len(df))
        for (cn, col), k in zip(cats, ("computed", "cached", "memo")):
            ax.bar(df.index, df[k], 0.75, bottom=bottom, color=col, edgecolor=SURF, linewidth=1.5,
                   label=cn if ax is axs[1] else None)
            bottom += df[k].values
        ax.set_xticks(df.index)
        ax.set_xlabel("Simulated step")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("Share of prompt tokens (%)")
    axs[1].legend(loc="upper center", bbox_to_anchor=(-0.05, -0.2), ncol=3, fontsize=8)
    save(fig, a.out, "cmp4_reuse_by_step", meta,
         "Prompt tokens by step (243 branches): computed, served from the prefix cache, or skipped by the memo. "
         "The memo dominates early, when most agents' prompts are still identical across branches; as branches "
         "diverge, prefix-cache hits shared across branches carry the saving.",
         {"base": sb.round(1).to_dict(), "opt": so.round(1).to_dict()})

    # ---------------- 5. GPU utilisation
    bt = pd.read_csv(os.path.join(a.base, "telemetry_5s.csv"))
    ot = pd.read_csv(os.path.join(a.opt, "analysis_fullsys", "telemetry_5s.csv"))
    items = json.load(open(os.path.join(a.opt, "analysis_fullsys", "items.json")))
    ot = pd.concat([ot[(ot["shard"] == s) & (ot["wall"] >= items[s]["wall_start"]) &
                       (ot["wall"] <= items[s]["wall_end"])] for s in GPUS])
    mets = [("PROF_SM_ACTIVE", "SM active"), ("PROF_PIPE_TENSOR_ACTIVE", "Tensor pipe active"),
            ("PROF_DRAM_ACTIVE", "DRAM bandwidth"), ("token_usage", "KV pool used")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.0), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.3})
    yy = np.arange(len(mets))
    util = {}
    for off, df, col, lab in ((-0.17, bt, BASE_C, "Sequential baseline"), (0.17, ot, OPT_C, "All optimizations")):
        util[lab] = {}
        for j, (k, nm) in enumerate(mets):
            v = pd.to_numeric(df[k], errors="coerce").dropna() * 100
            q1, md, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [j + off] * 2, color=col, lw=2.5, solid_capstyle="round")
            ax.plot(md, j + off, "o", color=col, ms=7, mec=SURF, mew=2, label=lab if j == 0 else None)
            ax.text(q3 + 1.5, j + off, f"{md:.0f}%", va="center", fontsize=7.5, color=INK2)
            util[lab][nm] = {"p25": round(q1, 1), "median": round(md, 1), "p75": round(q3, 1),
                             "mean": round(v.mean(), 1)}
        v = pd.to_numeric(df["num_running_reqs"], errors="coerce").dropna()
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        jj = 0 if col == BASE_C else 1
        ax2.plot([q1, q3], [jj] * 2, color=col, lw=2.5, solid_capstyle="round")
        ax2.plot(md, jj, "o", color=col, ms=7, mec=SURF, mew=2)
        ax2.text(q3 + 4, jj, f"{md:.0f}", va="center", fontsize=7.5, color=INK2)
        util[lab]["running requests"] = {"p25": round(q1, 1), "median": round(md, 1), "p75": round(q3, 1)}
    ax.set_yticks(yy, [m[1] for m in mets])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Percent (5-s means; dot: median, bar: 25th-75th percentile)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2, fontsize=8)
    ax.set_title("GPU and KV-pool utilisation")
    ax.grid(axis="y", visible=False)
    ax2.set_yticks([0, 1], ["Baseline", "Optimized"])
    ax2.set_ylim(1.7, -0.7)
    ax2.set_xlim(0)
    ax2.set_xlabel("Requests running on the server")
    ax2.set_title("Batch size")
    ax2.grid(axis="y", visible=False)
    head["utilisation"] = util
    save(fig, a.out, "cmp5_utilisation", meta,
         "Utilisation from DCGM hardware counters and SGLang's server metrics, 5-s means per GPU. Baseline: the last "
         "~3.6 h of its run (telemetry attached 2 h in). Optimized: the whole run item. Running all branches together "
         "fills the KV pool and runs ~5x more requests at once, but tensor-pipe and DRAM activity stay about the "
         "same: the speed-up comes from doing less work (half the prefill, a third less decoding), not from busier "
         "GPUs. Low tensor activity at full KV pool points to memory-bound decode attention as the next limit "
         "(unverified).", util)

    head["answers_243"] = {"calls": int(len(oc)), "token_identical": int(len(oc)),
                           "logprob_only_differences": 6,
                           "note": "6 calls (step 16, agent 16) have identical tokens, text and tool arguments but "
                                   "different logprob values (max 0.11); cause unverified"}
    head["excluded_branches"] = sorted(LOST)
    json.dump({"headline": head, "figures": meta}, open(os.path.join(a.out, "figures.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(head, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
