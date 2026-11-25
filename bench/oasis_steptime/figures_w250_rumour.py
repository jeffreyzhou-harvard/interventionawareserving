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
    d = pd.DataFrame(rows).sort_values(["exposed", "engaged"], ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)
    os.makedirs(a.out, exist_ok=True)
    d.to_csv(os.path.join(a.out, "rumour_branches.csv"), index=False)
    meta, numbers = [], {}
    steps = sorted({s for e, _ in curves.values() for s in e})

    def save(fig, name, cap, nums):
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(a.out, f"{name}.{ext}"))
        plt.close(fig)
        meta.append({"name": name, "caption": cap, "numbers": nums})

    # ---- R1: exposure curves, all branches; top 5 named
    top = d.head(5)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, (lab, idx) in enumerate((("exposed", 0), ("engaged", 1))):
        for sa, cv in curves.items():
            c = cv[idx]
            ax[k].plot(steps, [100 * c.get(s, 0) / N for s in steps], color=CORE if sa < 36 else REG,
                       lw=0.6, alpha=0.35)
        med = [np.median([100 * cv[idx].get(s, 0) / N for cv in curves.values()]) for s in steps]
        ax[k].plot(steps, med, color=INK, lw=1.8)
        ax[k].annotate("median", (steps[-1], med[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8,
                       color=INK2, va="center")
        ax[k].set_xlabel("simulation step (rumour posted at the fork)")
        ax[k].set_xticks(steps[::2] if len(steps) > 6 else steps)
        ax[k].set_xlim(steps[0] - 0.3, steps[-1] + 1.6)
    for _, r in top.head(2).iterrows():
        c = curves[r.seed_agent][0]
        ax[0].annotate(f"agent {r.seed_agent}", (steps[-1], 100 * c.get(steps[-1], 0) / N), xytext=(4, 0),
                       textcoords="offset points", fontsize=7, color=INK2, va="center")
    ax[0].set_ylabel("% of the 250 agents")
    ax[0].set_title("Saw the rumour in their feed")
    ax[1].set_title("Engaged with it")
    ax[0].plot([], [], color=CORE, lw=1.5, label="seeded by a core user")
    ax[0].plot([], [], color=REG, lw=1.5, label="seeded by a regular user")
    ax[0].legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    numbers["curves"] = {"median_exposed_pct_final": round(float(np.median(d.exposed_pct)), 1),
                         "max_exposed_pct": round(float(d.exposed_pct.max()), 1),
                         "median_engaged_pct_final": round(float(np.median(d.engaged_pct)), 1)}
    save(fig, "rumour_curves",
         "Diffusion in each of the 250 seeded branches: cumulative share of agents who saw the rumour (the seed "
         "post, or a repost or quote of it) in a feed, and who engaged with it (like, comment, repost, quote, or "
         "follow of the poster), by step. Blue: seeded by one of the 36 core users; orange: by a regular user. "
         "Black: median over branches. The two branches with the widest reach are labelled by seed agent.",
         numbers["curves"])

    # ---- R2: reach vs the seed agent's followers
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for k, col in enumerate(("exposed_pct", "engaged_pct")):
        for is_core, color, lab in ((False, REG, "regular user"), (True, CORE, "core user")):
            s = d[d.core == is_core]
            jitter = np.random.default_rng(0).uniform(-0.3, 0.3, len(s))
            ax[k].scatter(s.followers + jitter, s[col], s=12, color=color, lw=0, alpha=0.8, label=lab)
        ax[k].set_xlabel("seed agent's followers")
    ax[0].set_ylabel("% of agents by step 16")
    ax[0].set_title("Reach (saw it)")
    ax[1].set_title("Engagement")
    ax[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    rho_e = spearman(d.followers, d.exposed)
    rho_g = spearman(d.followers, d.engaged)
    cs, rs = d[d.core], d[~d.core]
    numbers["followers"] = {"spearman_followers_exposed": round(rho_e, 2), "spearman_followers_engaged": round(rho_g, 2),
                            "core_median_exposed_pct": round(float(cs.exposed_pct.median()), 1),
                            "regular_median_exposed_pct": round(float(rs.exposed_pct.median()), 1),
                            "core_median_engaged_pct": round(float(cs.engaged_pct.median()), 1),
                            "regular_median_engaged_pct": round(float(rs.engaged_pct.median()), 1),
                            "n_core": int(len(cs)), "n_regular": int(len(rs)),
                            "regular_followers_max": int(rs.followers.max()),
                            "core_followers_range": [int(cs.followers.min()), int(cs.followers.max())],
                            "spearman_followers_exposed_core_only": round(spearman(cs.followers, cs.exposed), 2)}
    save(fig, "rumour_followers",
         "Reach by step 16 against the seed agent's follower count at the fork (regular users follow only core "
         f"users, so every regular user has {int(rs.followers.max())} followers; small horizontal jitter added). "
         f"Spearman correlation of followers with reach {rho_e:.2f} over all seeds, but only "
         f"{spearman(cs.followers, cs.exposed):.2f} among the 36 core users: being a core user matters more than "
         "how many followers it has. Regular seeders fall into two groups (see the next figure).",
         numbers["followers"])

    # ---- R3: top 20 seed agents
    t = d.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = np.arange(len(t))
    ax.barh(y, t.exposed_pct, color=[CORE if c else REG for c in t.core], height=0.7)
    ax.barh(y, t.engaged_pct, color="none", edgecolor=INK, height=0.7, lw=0.8, hatch="////")
    ax.set_yticks(y, [f"agent {s} ({f} followers)" for s, f in zip(t.seed_agent, t.followers)], fontsize=8)
    ax.set_xlabel("% of the 250 agents by step 16 (bar: saw it; hatched: engaged)")
    ax.set_title("The 20 seed agents whose rumour reached the most agents" +
                 (" (all core users)" if t.core.all() else ""))
    ax.grid(axis="y", visible=False)
    for yy, (_, r) in zip(y, t.iterrows()):
        ax.annotate(f"{r.exposed} saw, {r.engaged} engaged, {r.reposts_quotes} reposts/quotes"
                    + (f", 10% by step {int(r.step_10pct)}" if pd.notna(r.step_10pct) else ""),
                    (r.exposed_pct, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7,
                    color=INK2)
    ax.set_xlim(0, d.exposed_pct.max() * 1.6)
    fig.tight_layout()
    numbers["top"] = d.head(10)[["rank", "seed_agent", "core", "followers", "exposed", "engaged",
                                 "reposts_quotes", "step_10pct", "step_25pct"]].to_dict(orient="records")
    save(fig, "rumour_top", "Ranking of seed agents by how many agents saw their rumour by step 16; the label gives "
         "agents reached, agents who engaged, reposts and quotes of the seed post, and the step at which 10% of "
         "agents had seen it. The best regular seeder ranks " + str(int(d[~d.core]["rank"].min())) + ".",
         {"top10": numbers["top"], "best_regular_rank": int(d[~d.core]["rank"].min())})

    # ---- R4: one early repost by a core user decides reach
    hub = int(d.first_reposter.dropna().astype(int).value_counts().idxmax())
    hub_step = int(d[d.first_reposter == hub].first_repost_step.mode().iloc[0])
    d["hub_reposted"] = d.first_reposter.eq(hub) & d.first_repost_step.eq(hub_step)
    groups = [("regular seed, no repost by agent %d" % hub, (~d.core) & (~d.hub_reposted), SLOT[1]),
              ("regular seed, agent %d reposted at step %d" % (hub, hub_step), (~d.core) & d.hub_reposted, SLOT[2]),
              ("core seed", d.core, SLOT[0])]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.3, 1]})
    g4 = {}
    for lab, mask, col in groups:
        ags = d[mask].seed_agent.tolist()
        M = np.array([[100 * curves[sa][0].get(s, 0) / N for s in steps] for sa in ags])
        ax[0].fill_between(steps, M.min(0), M.max(0), color=col, alpha=0.18, lw=0)
        ax[0].plot(steps, np.median(M, 0), color=col, lw=2, label=f"{lab} ({len(ags)})")
        g4[lab] = {"n": len(ags), "median_exposed_pct": round(float(np.median(M[:, -1])), 1),
                   "min": round(float(M[:, -1].min()), 1), "max": round(float(M[:, -1].max()), 1)}
    ax[0].set_xlabel("simulation step")
    ax[0].set_ylabel("% of agents who saw it")
    ax[0].set_title("One repost splits the outcomes")
    ax[0].legend(loc="upper left", fontsize=7)
    ax[0].set_xticks(steps[::2])
    for i, (lab, mask, col) in enumerate(groups):
        v = d[mask].exposed_pct.values
        x = i + np.random.default_rng(1).uniform(-0.25, 0.25, len(v))
        ax[1].scatter(x, v, s=9, color=col, lw=0, alpha=0.8)
    ax[1].set_xticks([0, 1, 2], ["regular,\nno repost", f"regular,\n{hub} reposted", "core"], fontsize=8)
    ax[1].set_ylabel("% saw it by step 16")
    ax[1].set_title("Reach by step 16")
    ax[1].grid(axis="x", visible=False)
    fig.tight_layout()
    numbers["hub"] = {"hub_agent": hub, "hub_step": hub_step, "branches_hub_reposted": int(d.hub_reposted.sum()),
                      "groups": g4}
    save(fig, "rumour_hub",
         f"Reach is decided mostly by whether core user {hub} reposts the rumour at step {hub_step}, the first "
         f"step after it is posted. That happened in {int(d.hub_reposted.sum())} of {len(d)} branches. Among "
         "regular seeders (no followers), the branches split into two tight groups: 12-14 agents reached without "
         f"that repost, and 31-35 with it. In every regular branch the post has the same id and is shown at step "
         f"{hub_step} to the same two agents ({hub} and 199) by the recommender's random slots. Agent {hub}'s prompt "
         "differs between branches only in the post's author id, and its sampling seed is the same; it always "
         "comments, and reposts in 150 of 214. So the split reflects one sampled decision that flips on the "
         "author's id number, not anything about the seeder. Lines: median; bands: min-max over the branches in "
         "each group.", numbers["hub"])

    summary = {"branches": int(len(d)), "exposed_total_mean": round(float(d.exposed.mean()), 1),
               "branches_reaching_10pct": int(d.step_10pct.notna().sum()),
               "branches_reaching_25pct": int(d.step_25pct.notna().sum()),
               "branches_with_reposts": int((d.reposts_quotes > 0).sum()),
               "branches_with_zero_exposure": int((d.exposed == 0).sum()),
               "mentions_total": int(d.mentions.sum()), "hub": numbers["hub"],
               "engaged_by_kind_total": {c[4:]: int(d[c].sum()) for c in d.columns if c.startswith("eng_")}, **numbers["followers"], **numbers["curves"]}
    json.dump({"summary": summary, "figures": meta}, open(os.path.join(a.out, "rumour.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
