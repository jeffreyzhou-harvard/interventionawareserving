"""What would forking de-bunking from a no-defense run save? A prediction from unforked 100-step runs, no GPU.

Two savings, both read off the per-step counts and times in each run's steps.jsonl:
  time    a fork skips the steps before the fork step: the share of a run's wall time spent there
  runs    a forked pair shares its first half, so only what happens after the fork separates them. Across
          independent runs, how much of the spread in the later half is already fixed by the count at the fork
          step? What is left after a straight-line fit on that count is an upper estimate of the noise a forked
          pair keeps (the pair shares the whole state, not one number of it).
It then sizes both designs for the same task: resolving the difference between de-bunking and no defense in the
count after the fork step at 2 standard errors.

Usage: python fork_predict.py JOB_DIR [JOB_DIR ...] [--fork-step 50] [--metric good_comments] [--base decentral_nodefense]
                              [--other decentral_debunking]
"""
import argparse
import glob
import json
import math
import os
from collections import defaultdict

METRICS = ["likes", "reposts", "good_comments", "bad_comments"]


def load(outs):
    """{condition: [{"t": wall seconds to the end of each step, "rows": stats rows}]} for whole, unforked runs."""
    by = defaultdict(list)
    for out in outs:
        for path in sorted(glob.glob(os.path.join(out, "*_r*", "steps.jsonl"))):
            with open(path) as f:
                steps = [json.loads(line) for line in f if line.strip()]
            if not steps or steps[0]["step"] != 1 or any("stats_row" not in s for s in steps):
                continue
            run = os.path.basename(os.path.dirname(path))
            by[run.rsplit("_", 1)[0]].append({"run": run, "t": [s["t_end"] - steps[0]["t_start"] for s in steps],
                                              "rows": [s["stats_row"] for s in steps]})
    return by


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def fit_residual_sd(x, y):
    """SD of y left after a straight-line fit on x (n - 2 degrees of freedom), and the correlation."""
    mx, my = mean(x), mean(y)
    sxx = sum((a - mx) ** 2 for a in x)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    b = sxy / sxx
    res = [yy - (my + b * (xx - mx)) for xx, yy in zip(x, y)]
    return math.sqrt(sum(r * r for r in res) / (len(x) - 2)), sxy / math.sqrt(sxx * sum((v - my) ** 2 for v in y))


def chi2_quantile(p_z, df):
    """Wilson-Hilferty approximation of a chi-square quantile; p_z is the normal quantile (e.g. -1.645, 1.645)."""
    return df * (1 - 2 / (9 * df) + p_z * math.sqrt(2 / (9 * df))) ** 3


def sd_interval(s, df, z=1.645):
    """90% interval for an SD estimated with df degrees of freedom."""
    return s * math.sqrt(df / chi2_quantile(z, df)), s * math.sqrt(df / chi2_quantile(-z, df))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+")
    ap.add_argument("--fork-step", type=int, default=50)
    ap.add_argument("--metric", default="good_comments", choices=METRICS)
    ap.add_argument("--base", default="decentral_nodefense")
    ap.add_argument("--other", default="decentral_debunking")
    ap.add_argument("--json")
    a = ap.parse_args()
    by, k, col = load(a.outs), a.fork_step, METRICS.index(a.metric)
    out = {"fork_step": k, "metric": a.metric}

    print(f"== 1. Time: share of a run's wall time up to step {k} (a fork skips it)")
    share, wall = {}, {}
    for cond, runs in sorted(by.items()):
        runs = [r for r in runs if len(r["t"]) > k]
        if not runs:
            continue
        share[cond], wall[cond] = mean([r["t"][k - 1] / r["t"][-1] for r in runs]), mean([r["t"][-1] for r in runs])
        print(f"   {cond:22} n={len(runs)}  {share[cond]:.2f}  (whole run {wall[cond] / 3600:.2f} h)")
    out["time_share"], out["wall_s"] = share, wall
    if a.other in share and len(wall) > 1:
        total = sum(wall.values())
        print(f"   one run of each arm: {total / 3600:.1f} h; with {a.other} forked: {(total - share[a.other] * wall[a.other]) / 3600:.1f} h "
              f"({total / (total - share[a.other] * wall[a.other]):.2f}x)")

    base = [r for r in by.get(a.base, []) if len(r["rows"]) > k]
    if len(base) < 4:
        print(f"\nfewer than 4 whole {a.base} runs: no spread estimate")
        return
    at, end = [r["rows"][k][col] for r in base], [r["rows"][-1][col] for r in base]   # row k+1 = the state after step k
    later = [e - s for s, e in zip(at, end)]
    res, corr = fit_residual_sd(at, later)
    lo, hi = sd_interval(res, len(base) - 2)
    print(f"\n== 2. Spread of {a.metric} across {len(base)} independent {a.base} runs")
    print(f"   after step {k}: mean {mean(at):.0f}, SD {sd(at):.0f};  at the end: mean {mean(end):.0f}, SD {sd(end):.0f}")
    print(f"   added after step {k}: mean {mean(later):.0f}, SD {sd(later):.0f}; correlation with the count after step {k}: {corr:+.2f}")
    print(f"   SD of that later part left after a straight-line fit on the count after step {k}: {res:.0f} "
          f"(90% interval {lo:.0f}-{hi:.0f}, {len(base) - 2} df)")
    out["spread"] = {"n": len(base), "sd_at_fork": sd(at), "sd_end": sd(end), "sd_later": sd(later), "corr": corr,
                     "residual_sd": res, "residual_sd_90": [lo, hi]}

    other = [r for r in by.get(a.other, []) if len(r["rows"]) > k]
    if len(other) < 2:
        return
    o_end = [r["rows"][-1][col] for r in other]
    o_later = [r["rows"][-1][col] - r["rows"][k][col] for r in other]
    effect = mean(later) - mean(o_later)
    print(f"\n== 3. Runs needed to resolve {a.base} - {a.other} after step {k} at 2 standard errors")
    print(f"   measured difference in the later part: {effect:.0f} ({effect / mean(later):.0%} of {a.base}'s; "
          f"{len(base)} and {len(other)} runs)")
    if effect <= 0:
        print("   no positive difference to size the designs for")
        return
    n_levels = (2 * math.sqrt(sd(end) ** 2 + sd(o_end) ** 2) / effect) ** 2
    n_later = (2 * math.sqrt(sd(later) ** 2 + sd(o_later) ** 2) / effect) ** 2
    cost_ind = lambda n: n * (wall[a.base] + wall[a.other]) / 3600                                  # noqa: E731
    cost_fork = lambda f: f * (wall[a.base] + (1 - share[a.other]) * wall[a.other]) / 3600          # noqa: E731
    print(f"   independent runs, comparing final counts:      {n_levels:5.1f} per arm, {cost_ind(n_levels):6.0f} run-hours")
    print(f"   independent runs, comparing the later part:    {n_later:5.1f} per arm, {cost_ind(n_later):6.0f} run-hours")
    rows = {}
    for label, s in (("estimate", res), ("low", lo), ("high", hi)):
        fam = (2 * math.sqrt(2) * s / effect) ** 2            # one fork of each arm per family, noise SD s in both
        rows[label] = {"families": fam, "run_hours": cost_fork(fam), "vs_final": cost_ind(n_levels) / cost_fork(fam),
                       "vs_later": cost_ind(n_later) / cost_fork(fam)}
        print(f"   forked families, noise SD {s:4.0f} ({label:8}): {fam:5.1f} families, {cost_fork(fam):6.0f} run-hours: "
              f"{rows[label]['vs_final']:.1f}x fewer than final counts, {rows[label]['vs_later']:.1f}x fewer than the later part")
    print("   A family is one no-defense run plus one de-bunking fork. The noise SD is an upper estimate (see the top of\n"
          "   this file) from few runs; cannon_fork.sh measures it directly with two continuations per arm.")
    out["sizing"] = {"effect": effect, "independent_final_per_arm": n_levels, "independent_later_per_arm": n_later, "forked": rows}
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
