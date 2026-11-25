#!/usr/bin/env python3
"""Rumour-diffusion figures for the full w250 run (job 63508559), from rumour_full.py's JSON.
  python figures_w250_rumour.py --rumour .../rumour_full.json --out .../figures
Writes rumour_*.png/svg, rumour_branches.csv (one row per seeded branch) and rumour.json (captions, numbers);
page_w250_full.py puts them on the page.
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0"
CORE, REG = SLOT[0], SLOT[1]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titleweight": "bold",
    "axes.titlelocation": "left",
})


def spearman(x, y):
    return float(pd.Series(x).rank().corr(pd.Series(y).rank()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rumour", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control", type=int, help="regular seed agent used as the control (default: lowest-id regular)")
    a = ap.parse_args()
    R = json.load(open(a.rumour))
    N = R.get("n_agents", 250)
    rows, curves = [], {}
    for b in R["branches"]:
        if b["seed_agent"] is None or b["seed_agent"] < 0:
            continue
        st = b["steps"]
        exp = {s["step"]: s["exposed_so_far"] or 0 for s in st}
        eng = {s["step"]: s.get("engaged_so_far") or 0 for s in st}
        curves[b["seed_agent"]] = (exp, eng)
        last = max(exp) if exp else None
        first = lambda c, f: next((k for k in sorted(c) if c[k] >= f * N), None)
        rp = [f for f in b.get("family") or [] if f["kind"] != "seed"]
        first_rp = min(rp, key=lambda f: f["step"]) if rp else None
        rows.append({"seed_agent": b["seed_agent"], "branch": b["branch"], "core": bool(b["core"]),
                     "first_reposter": first_rp["user_id"] if first_rp else None,
                     "first_repost_step": first_rp["step"] if first_rp else None,
                     "core_reposted": any(f["user_id"] < 36 for f in rp),
                     "followers": b["followers"], "posts_before_fork": b["posts_before_fork"],
                     "exposed": b["exposed"], "engaged": b["engaged"], "reposts_quotes": b["reposts_quotes"],
                     "mentions": b["mentions"], "exposed_pct": 100 * (b["exposed"] or 0) / N,
                     "engaged_pct": 100 * (b["engaged"] or 0) / N,
                     "step_10pct": first(exp, 0.10), "step_25pct": first(exp, 0.25),
                     "exposed_step10": exp.get(10, 0), "last_step": last,
                     **{f"eng_{k}": v for k, v in (b.get("engaged_by_kind") or {}).items()}})
    d = pd.DataFrame(rows)
    # Compared set (Michelle, 2026-11-25): the 36 core seeders, plus one regular seeder as a control. The control is
    # the lowest-id regular agent, a rule fixed before looking at outcomes. Regular users have no followers in this
    # graph, so comparing them with each other says nothing about the seeder (see rumour_hub caption in git history).
    ctrl_agent = int(a.control) if a.control is not None else int(d[~d.core].seed_agent.min())
    d = d[d.core | d.seed_agent.eq(ctrl_agent)].copy()
    d["control"] = d.seed_agent.eq(ctrl_agent)
    d = d.sort_values(["control", "exposed", "engaged"], ascending=[True, False, False]).reset_index(drop=True)
    d["rank"] = np.where(d.control, np.nan, np.arange(1, len(d) + 1))
    core = d[~d.control]
    cr = d[d.control].iloc[0]
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, "rumour_branches.csv"), index=False)
    meta, numbers = [], {}
    steps = sorted({s for e, _ in curves.values() for s in e})
    CTRL = SLOT[1]

    def save(fig, name, cap, nums):
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(a.out, f"{name}.{ext}"))
        plt.close(fig)
        meta.append({"name": name, "caption": cap, "numbers": nums})

    def pct(sa, idx):
        return [100 * curves[sa][idx].get(s, 0) / N for s in steps]

    # ---- R1: diffusion curves of the 36 core seeders, the regular control highlighted
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, idx in enumerate((0, 1)):
        for sa in core.seed_agent:
            ax[k].plot(steps, pct(sa, idx), color=CORE, lw=0.7, alpha=0.4)
        M = np.array([pct(sa, idx) for sa in core.seed_agent])
        ax[k].plot(steps, np.median(M, 0), color=INK, lw=1.8)
        ax[k].plot(steps, pct(ctrl_agent, idx), color=CTRL, lw=2.2)
        ax[k].annotate("core median", (steps[-1], np.median(M, 0)[-1]), xytext=(4, 0), textcoords="offset points",
                       fontsize=8, color=INK2, va="center")
        ax[k].annotate(f"control (agent {ctrl_agent})", (steps[-1], pct(ctrl_agent, idx)[-1]), xytext=(4, 0),
                       textcoords="offset points", fontsize=8, color=INK2, va="center")
        ax[k].set_xlabel("simulation step (rumour posted at the fork)")
        ax[k].set_xticks(steps[::2])
        ax[k].set_xlim(steps[0] - 0.3, steps[-1] + 3.2)
        ax[k].set_ylim(0, None)
    for _, r in core.head(2).iterrows():
        ax[0].annotate(f"agent {r.seed_agent}", (steps[-1], pct(r.seed_agent, 0)[-1]), xytext=(4, 0),
                       textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax[0].set_ylabel("% of the 250 agents")
    ax[0].set_title("Saw the rumour in their feed")
    ax[1].set_title("Engaged with it")
    fig.tight_layout()
    numbers["curves"] = {"core_median_exposed_pct": round(float(core.exposed_pct.median()), 1),
                         "core_min_exposed_pct": round(float(core.exposed_pct.min()), 1),
                         "core_max_exposed_pct": round(float(core.exposed_pct.max()), 1),
                         "core_median_engaged_pct": round(float(core.engaged_pct.median()), 1),
                         "control_agent": ctrl_agent, "control_exposed_pct": round(float(cr.exposed_pct), 1),
                         "control_engaged_pct": round(float(cr.engaged_pct), 1)}
    save(fig, "rumour_curves",
         "Diffusion when each of the 36 core users posts the rumour (thin blue lines; black: median), and when the "
         f"control does: regular agent {ctrl_agent}, the lowest-id regular user, chosen by rule (orange). Left: "
         "cumulative share of agents who saw the rumour (the seed post, or a repost or quote of it) in a feed. "
         "Right: share who engaged (like, comment, repost, quote, or follow of the poster). The two widest-reaching "
         "core seeders are labelled.", numbers["curves"])

    # ---- R2: reach vs followers among core seeders
    rho_e = spearman(core.followers, core.exposed)
    rho_g = spearman(core.followers, core.engaged)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, col in enumerate(("exposed_pct", "engaged_pct")):
        ax[k].scatter(core.followers, core[col], s=16, color=CORE, lw=0)
        ax[k].axhline(cr[col], color=CTRL, lw=1.5, ls="--")
        ax[k].annotate(f"control (agent {ctrl_agent}, 0 followers)", (core.followers.min(), cr[col]),
                       xytext=(0, 4), textcoords="offset points", fontsize=7.5, color=INK2)
        ax[k].set_xlabel("core seeder's followers")
        ax[k].set_ylim(0, None)
    ax[0].set_ylabel("% of agents by step 16")
    ax[0].set_title(f"Reach (Spearman {rho_e:.2f})")
    ax[1].set_title(f"Engagement (Spearman {rho_g:.2f})")
    fig.tight_layout()
    numbers["followers"] = {"spearman_followers_exposed": round(rho_e, 2), "spearman_followers_engaged": round(rho_g, 2),
                            "followers_range": [int(core.followers.min()), int(core.followers.max())]}
    save(fig, "rumour_followers",
         f"Reach and engagement by step 16 against the core seeder's follower count at the fork "
         f"({int(core.followers.min())}-{int(core.followers.max())} followers). Follower count predicts reach only "
         f"moderately (Spearman {rho_e:.2f}) and engagement weakly ({rho_g:.2f}). Dashed: the regular control.",
         numbers["followers"])

    # ---- R3: does core user 22's early repost matter for core seeders too?
    hub, hub_step = 22, steps[0]
    core = core.assign(hub_reposted=core.first_reposter.eq(hub) & core.first_repost_step.eq(hub_step))
    others = core[core.seed_agent != hub]  # in its own branch agent 22 reposts its own post
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.3, 1]})
    groups = [(f"agent {hub} reposted at step {hub_step}", others.hub_reposted, SLOT[2]),
              (f"no repost by agent {hub} at step {hub_step}", ~others.hub_reposted, SLOT[6])]
    g4 = {}
    for lab, mask, col in groups:
        ags = others[mask].seed_agent.tolist()
        M = np.array([pct(sa, 0) for sa in ags])
        ax[0].fill_between(steps, M.min(0), M.max(0), color=col, alpha=0.15, lw=0)
        ax[0].plot(steps, np.median(M, 0), color=col, lw=2, label=f"{lab} ({len(ags)})")
        g4[lab] = {"n": len(ags), "median_exposed_pct": round(float(np.median(M[:, -1])), 1),
                   "min": round(float(M[:, -1].min()), 1), "max": round(float(M[:, -1].max()), 1),
                   "agents": [int(x) for x in ags]}
    ax[0].plot(steps, pct(ctrl_agent, 0), color=CTRL, lw=1.5, ls="--", label=f"control (agent {ctrl_agent})")
    ax[0].legend(loc="upper left", fontsize=7)
    ax[0].set_xlabel("simulation step")
    ax[0].set_ylabel("% of agents who saw it")
    ax[0].set_title(f"Core seeders, by agent {hub}'s repost")
    ax[0].set_xticks(steps[::2])
    for i, (lab, mask, col) in enumerate(groups):
        v = others[mask].exposed_pct.values
        ax[1].scatter(i + np.random.default_rng(1).uniform(-0.25, 0.25, len(v)), v, s=12, color=col, lw=0)
    ax[1].axhline(cr.exposed_pct, color=CTRL, lw=1.5, ls="--")
    ax[1].set_xticks([0, 1], [f"{hub} reposted", "no repost"], fontsize=8)
    ax[1].set_ylabel("% saw it by step 16")
    ax[1].set_title("Reach by step 16")
    ax[1].set_ylim(0, None)
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    numbers["hub"] = {"hub_agent": hub, "hub_step": hub_step, "core_branches_hub_reposted": int(others.hub_reposted.sum()), "excluded": f"agent {hub}'s own branch",
                      "groups": g4}
    gl = list(g4.values())
    save(fig, "rumour_hub",
         f"Core user {hub}'s repost at step {hub_step}, the step after the rumour is posted, also matters when a "
         f"core user seeds it: it happened in {gl[0]['n']} of the other 35 core branches (median reach "
         f"{gl[0]['median_exposed_pct']}%) and not in {gl[1]['n']} ({gl[1]['median_exposed_pct']}%). Agent {hub}'s own branch is left out: there it reposted its own post. "
         "Among regular seeders this repost was a single sampled decision "
         "whose only input difference was the author's id; dashed: the control. Lines: median; bands: min-max.",
         numbers["hub"])

    # ---- R4: ranking of the 36 core seeders, control as reference
    t = core.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    y = np.arange(len(t))
    ax.barh(y, t.exposed_pct, color=CORE, height=0.72)
    ax.barh(y, t.engaged_pct, color="none", edgecolor=INK, height=0.72, lw=0.8, hatch="////")
    ax.axvline(cr.exposed_pct, color=CTRL, lw=1.5, ls="--")
    ax.annotate(f"control (agent {ctrl_agent}): {int(cr.exposed)} saw it", (cr.exposed_pct, len(t) - 0.4),
                xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK2, va="bottom")
    ax.set_yticks(y, [f"agent {s} ({f} followers)" for s, f in zip(t.seed_agent, t.followers)], fontsize=7.5)
    ax.set_xlabel("% of the 250 agents by step 16 (bar: saw it; hatched: engaged)")
    ax.set_title("Core seeders ranked by reach")
    ax.grid(axis="y", visible=False)
    for yy, (_, r) in zip(y, t.iterrows()):
        ax.annotate(f"{r.exposed} saw, {r.engaged} engaged, {r.reposts_quotes} repost" + ("" if r.reposts_quotes == 1 else "s")
                    + (f", 10% by step {int(r.step_10pct)}" if pd.notna(r.step_10pct) else ""),
                    (r.exposed_pct, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5,
                    color=INK2)
    ax.set_xlim(0, core.exposed_pct.max() * 1.55)
    ax.set_ylim(-0.6, len(t) + 0.6)
    fig.tight_layout()
    numbers["top"] = core.head(10)[["rank", "seed_agent", "followers", "exposed", "engaged", "reposts_quotes",
                                    "step_10pct", "step_25pct"]].to_dict(orient="records")
    save(fig, "rumour_top",
         "All 36 core seeders ranked by how many agents saw the rumour by step 16; labels give agents reached, "
         "agents who engaged, reposts and quotes of the seed post, and the step at which 10% of agents had seen it. "
         "Dashed: the regular control.", {"top10": numbers["top"]})

    summary = {"compared": "36 core seeders + 1 regular control", "control_agent": ctrl_agent,
               "control": {k: (int(cr[k]) if k in ("exposed", "engaged", "reposts_quotes") else cr[k])
                           for k in ("exposed", "engaged", "reposts_quotes", "exposed_pct", "engaged_pct")},
               "core_reaching_10pct": int(core.step_10pct.notna().sum()),
               "core_reaching_25pct": int(core.step_25pct.notna().sum()),
               "core_median_reposts": float(core.reposts_quotes.median()),
               "core_engaged_by_kind_total": {c[4:]: int(core[c].sum()) for c in core.columns if c.startswith("eng_")},
               "core_mentions_total": int(core.mentions.sum()),
               "core_ratio_vs_control_median": round(float(core.exposed.median() / max(cr.exposed, 1)), 1),
               "hub": numbers["hub"], **numbers["followers"], **numbers["curves"]}
    json.dump({"summary": summary, "figures": meta}, open(os.path.join(a.out, "rumour.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
