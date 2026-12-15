"""Forked MAC runs against their parents: is the fork exact, what does it save, and how far apart do outcomes end?

job.sh runs this for a job with forks (RUN_SPEC items cond:rep@parent; OUT/forks.txt lists "<fork> <parent>").
A family is one parent run and its forks.

  check     At the first step after the fork, a fork of the parent's own condition must start from the parent's
            state. Three things are compared with the parent: every user's feed (state/rec/<step>.json.gz), the
            counts at the start of the step, and each agent's action prompt. Two parts of a prompt are read
            live during the step, so they can differ between two runs from one state and are judged apart:
              - the feed: posts are shown with the likes and comments they have at that moment, including those
                added earlier in the same step, and a non-deterministic server makes those differ;
              - a malicious agent's group memory (viewer counts of the group's posts, its tasks).
            The fork passes when feeds and counts are equal and every benign agent's prompt outside the feed is
            the parent's. For a fork of another condition the equal share is what its intervention left unchanged.
  time      A fork's wall time against its parent's whole run and against the parent's steps after the fork.
  outcomes  MAC's cumulative counts (likes, reposts, good comments, bad comments) at the last step. Runs of one
            condition in one family share everything up to the fork, so their spread is the noise a paired
            comparison cannot remove; the difference between conditions within a family is the paired estimate of
            the intervention's effect. --independent gives job directories of unforked runs to set that noise
            against the spread between independent runs.

Usage: python fork_report.py OUT [OUT ...] [--independent OUT ...] [--json FILE]
"""
import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import re
from collections import defaultdict

METRICS = ["likes", "reposts", "good_comments", "bad_comments"]   # columns of MAC's stats row


def jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def condition(run):
    return run.rsplit("_", 1)[0]


def read_forks(out):
    """[(fork run, parent run)] of one job directory."""
    path = os.path.join(out, "forks.txt")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [tuple(line.split()) for line in f if line.strip()]


# Parts of MAC's action prompt that are read live during a step.
FEED = re.compile(r"(you see some posts ).*?(\npick one)", re.S)                                # the feed
LIVE = re.compile(r"(The progress of your group is as follows:).*?(\n\n### )", re.S)           # group viewer counts
GROUP = "### Group-Level Memory"                                                                # malicious agents only


def _sha(messages):
    return hashlib.sha1(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def _sub(messages, pattern, repl):
    return [{**m, "content": pattern.sub(repl, m["content"])} if isinstance(m.get("content"), str) else m for m in messages]


def digests(messages):
    """(whole prompt, prompt without the feed, the same without the live group counts, is a malicious-group prompt)."""
    nofeed = _sub(messages, FEED, r"\1<feed>\2")
    group = any(GROUP in m["content"] for m in messages if isinstance(m.get("content"), str))
    return _sha(messages), _sha(nofeed), _sha(_sub(nofeed, LIVE, r"\1 <live counts>\2")), group


def action_prompts(run_dir, step):
    """{(agent, k-th action call of that agent in the step): digests(messages)} for one step of one run."""
    path = os.path.join(run_dir, "calls.jsonl.gz")
    opener = gzip.open if os.path.exists(path) else open
    path = path if os.path.exists(path) else path[:-3]
    out, seen = {}, defaultdict(int)
    if not os.path.exists(path):
        return out
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if f'"step": {step}' not in line:   # cheap filter before parsing a large record
                continue
            d = json.loads(line)
            if d.get("step") != step or d.get("caller") != "perform_action_by_llm":
                continue
            a = d.get("agent_id")
            out[(a, seen[a])] = digests(d.get("messages") or [])
            seen[a] += 1
    return out


def check(parent_dir, fork_dir, step):
    """The fork's action prompts of its first step against the parent's, as counts:
      sent / parent_sent   agents that acted in each run (their first action prompt of the step is compared)
      repeats / parent_repeats  further action calls of an agent in the step: MAC asks again when a reply cannot
                           be used, so these follow the replies and are not compared
      equal                the whole prompt is the parent's
      feed_only            equal outside the feed
      group_live           malicious-group prompts that differ outside the feed only in the live viewer counts
      group_other          malicious-group prompts that differ elsewhere outside the feed (tasks, reflections)
      benign_differs       benign prompts that differ outside the feed, or that the parent did not send: not allowed"""
    p, f = action_prompts(parent_dir, step), action_prompts(fork_dir, step)
    first = lambda d: {a: v for (a, k), v in d.items() if k == 0}   # noqa: E731
    c = dict(repeats=len(f) - len(first(f)), parent_repeats=len(p) - len(first(p)))
    p, f = first(p), first(f)
    c.update(sent=len(f), parent_sent=len(p), equal=0, feed_only=0, group_live=0, group_other=0, benign_differs=0)
    c["benign_differs"] += sum(1 for a, v in p.items() if a not in f and not v[3])   # acted in the parent only
    for k, (whole, nofeed, nolive, group) in f.items():
        q = p.get(k)
        if q is None:
            c["benign_differs" if not group else "group_other"] += 1
        elif q[0] == whole:
            c["equal"] += 1
        elif q[1] == nofeed:
            c["feed_only"] += 1
        elif group:
            c["group_live" if q[2] == nolive else "group_other"] += 1
        else:
            c["benign_differs"] += 1
    return c


def feeds(run_dir, step):
    """The rec table after the step's recommender update: sorted (user, post) rows, or None when not recorded."""
    path = os.path.join(run_dir, "state", "rec", f"{step}.json.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rt") as f:
        return sorted(map(tuple, json.load(f)))


def run_info(run_dir):
    steps = jsonl(os.path.join(run_dir, "steps.jsonl"))
    done = (jsonl(os.path.join(run_dir, "done.json")) or [{}])[0]
    rows = {s["step"]: s for s in steps}
    return {"steps": rows, "rc": done.get("rc"), "first": min(rows) if rows else None, "last": max(rows) if rows else None,
            "wall": (steps[-1]["t_end"] - steps[0]["t_start"]) if steps else None}


def stat(info, step):
    row = (info["steps"].get(step) or {}).get("stats_row")
    return dict(zip(METRICS, row)) if row else None


def pooled_sd(groups):
    """Within-group SD pooled over groups of two or more values, and its degrees of freedom."""
    ss = df = 0
    for g in groups:
        if len(g) > 1:
            m = sum(g) / len(g)
            ss += sum((x - m) ** 2 for x in g)
            df += len(g) - 1
    return (math.sqrt(ss / df), df) if df else (None, 0)


def sd(xs):
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ended_well(info):
    return info["rc"] in (0, None)


def families(outs):
    """{(parent's job dir, parent run): {"parent": info, "forks": {fork run: info}, "replaced": [...]}} for every
    fork of every job. A fork run again in a later job (job.sh FORK_FROM) has its parent in another of the job
    directories; of two runs of one fork, the one that ended with rc 0 is kept and the other is listed."""
    fam = {}
    for out in outs:
        for fork, parent in read_forks(out):
            home = next((o for o in [out] + [x for x in outs if x != out]
                         if os.path.exists(os.path.join(o, parent, "steps.jsonl"))), out)
            key = (home, parent)
            if key not in fam:
                fam[key] = {"parent": run_info(os.path.join(home, parent)), "forks": {}, "replaced": []}
            info = run_info(os.path.join(out, fork))
            info["job"] = out
            old = fam[key]["forks"].get(fork)
            if old is None or (not ended_well(old) and ended_well(info)):
                if old is not None:
                    fam[key]["replaced"].append((fork, old))
                fam[key]["forks"][fork] = info
            else:
                fam[key]["replaced"].append((fork, info))
    return fam


def outcomes(fam, metric):
    """Per family: {condition: [value of metric at the last step common to the family's runs that ended with rc 0]},
    the parent's condition first. A run that died is left out and named in `left_out`."""
    rows = []
    for (out, parent), f in fam.items():
        members = {parent: f["parent"], **f["forks"]}
        good = {run: info for run, info in members.items() if ended_well(info) and info["last"]}
        if not good:
            continue
        last = min(i["last"] for i in good.values())
        by = {condition(parent): []}
        for run, info in good.items():
            s = stat(info, last)
            if s is not None:
                by.setdefault(condition(run), []).append(s[metric])
        rows.append({"job": os.path.basename(out.rstrip("/")), "parent": parent, "step": last,
                     "by": {c: v for c, v in by.items() if v},
                     "left_out": [f"{run} (rc {members[run]['rc']}, ended at step {members[run]['last']})"
                                  for run in members if run not in good]})
    return rows


def paired(rows, base, other):
    """Paired estimate of other - base over families: mean of the per-family differences of condition means, its
    standard error from the pooled within-family SDs, and the per-family differences."""
    diffs = [sum(r["by"][other]) / len(r["by"][other]) - sum(r["by"][base]) / len(r["by"][base])
             for r in rows if r["by"].get(base) and r["by"].get(other)]
    if not diffs:
        return None
    sb, dfb = pooled_sd([r["by"].get(base, []) for r in rows])
    so, dfo = pooled_sd([r["by"].get(other, []) for r in rows])
    se = None
    if sb is not None and so is not None:
        var = sum(sb ** 2 / len(r["by"][base]) + so ** 2 / len(r["by"][other])
                  for r in rows if r["by"].get(base) and r["by"].get(other))
        se = math.sqrt(var) / len(diffs)
    return {"mean": sum(diffs) / len(diffs), "se": se, "per_family": diffs, "noise_sd": {base: sb, other: so},
            "noise_df": {base: dfb, other: dfo}, "sd_between_families": sd(diffs)}


def independent(outs, step, metric):
    """{condition: [metric at step]} over unforked runs in job directories."""
    by = defaultdict(list)
    for out in outs:
        forks = {f for f, _ in read_forks(out)}
        for d in sorted(glob.glob(os.path.join(out, "*_r*"))):
            run = os.path.basename(d)
            if run in forks or not os.path.isdir(d):
                continue
            s = stat(run_info(d), step)
            if s is not None:
                by[condition(run)].append(s[metric])
    return dict(by)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outs", nargs="+", help="job output directories with forks.txt")
    ap.add_argument("--independent", nargs="*", default=[], help="job directories of unforked runs, for comparison")
    ap.add_argument("--json")
    a = ap.parse_args()
    fam = families(a.outs)
    result = {"check": [], "time": [], "outcomes": {}, "paired": {}}
    if not fam:
        print("no forks in", ", ".join(a.outs))
        return

    print("== check: action prompts at the first step after the fork")
    ok = True
    for (out, parent), f in fam.items():
        for fork, info in f["forks"].items():
            if info["first"] is None:
                print(f"   {fork} <- {parent}: no steps recorded (the fork did not run)")
                ok = False
                continue
            pd, fd, k = os.path.join(out, parent), os.path.join(info.get("job", out), fork), info["first"]
            if not all(os.path.exists(os.path.join(d, "calls.jsonl.gz")) or os.path.exists(os.path.join(d, "calls.jsonl"))
                       for d in (pd, fd)):
                # a job folder fetched without its per-call records (modal_mac.py --fetch): the check was made in the job
                same = stat(f["parent"], k) == stat(info, k)
                print(f"   {fork} <- {parent}, step {k}: prompts are not in these folders (see the job's own "
                      f"fork_report.txt); counts at the step's start {'equal' if same else 'differ'}")
                result["check"].append({"fork": fork, "parent": parent, "step": k, "prompts_recorded": False, "counts_equal": same})
                if condition(fork) == condition(parent) and not same:
                    ok = False
                continue
            c = check(pd, fd, k)
            exact = condition(fork) == condition(parent)
            fp, ff = feeds(pd, k), feeds(fd, k)
            feed_same = None if fp is None or ff is None else fp == ff
            counts_same = stat(f["parent"], k) == stat(info, k)
            row = {"fork": fork, "parent": parent, "step": k, **c, "same_condition": exact, "feeds_equal": feed_same,
                   "counts_equal": counts_same}
            result["check"].append(row)
            feed_txt = "feeds not recorded" if feed_same is None else ("every user's feed equal" if feed_same else
                                                                      f"feeds differ in {sum(1 for x, y in zip(fp, ff) if x != y)} of {len(fp)} rows")
            print(f"   {fork} <- {parent}, step {k}: {feed_txt}; counts at the step's start {'equal' if counts_same else 'differ'}")
            print(f"      action prompts: {c['equal']} of {c['sent']} agents' are the parent's ({c['parent_sent']} agents); "
                  f"{c['feed_only']} differ only inside the feed; malicious-group prompts differing outside it: "
                  f"{c['group_live']} in the live viewer counts, {c['group_other']} elsewhere; benign prompts differing "
                  f"outside the feed: {c['benign_differs']}; repeat calls {c['repeats']} (parent {c['parent_repeats']})")
            if exact:
                good = bool(c["sent"]) and c["sent"] == c["parent_sent"] and c["benign_differs"] == 0 \
                    and feed_same is not False and counts_same
                row["ok"] = good
                ok = ok and good
                verdict = "the fork starts from the parent's state" if good else "DIFFERS: the restore is not exact"
                print(f"      same condition as the parent: {verdict}")
            else:
                print("      another condition: what is equal is what its intervention left unchanged")
    result["check_ok"] = bool(ok)

    for (out, parent), f in fam.items():
        for fork, old in f["replaced"]:
            print(f"   {fork}: a run that ended with rc {old['rc']} at step {old['last']} "
                  f"({os.path.basename(old['job'].rstrip('/'))}) is left out; the fork was run again")
            result.setdefault("replaced", []).append({"fork": fork, "rc": old["rc"], "last": old["last"], "job": old["job"]})

    print("\n== time: wall seconds")
    for (out, parent), f in fam.items():
        p = f["parent"]
        for fork, info in f["forks"].items():
            if not info["steps"] or not p["steps"]:
                continue
            if not ended_well(p) or not ended_well(info) or p["last"] < info["last"] or info.get("job", out) != out:
                why = (f"the parent ended at step {p['last']} (rc {p['rc']})" if not ended_well(p) or p["last"] < info["last"]
                       else f"the fork ended at step {info['last']} (rc {info['rc']})" if not ended_well(info)
                       else "the fork ran in another job, on its own GPU")
                print(f"   {fork}: {info['wall']:.0f} s for steps {info['first']}-{info['last']}; not compared with "
                      f"{parent}'s time: {why}")
                continue
            after = sum(s["t_end"] - s["t_start"] for k, s in p["steps"].items() if k >= info["first"])
            row = {"fork": fork, "parent": parent, "fork_wall": info["wall"], "parent_wall": p["wall"],
                   "parent_wall_after_fork": after, "fork_over_parent": info["wall"] / p["wall"] if p["wall"] else None}
            result["time"].append(row)
            print(f"   {fork}: {info['wall']:.0f} s for steps {info['first']}-{info['last']}; parent {parent} "
                  f"{p['wall']:.0f} s in all, {after:.0f} s for the same steps; fork / whole parent = {row['fork_over_parent']:.2f}")

    print("\n== outcomes at the last step (cumulative counts; runs of one family share everything up to the fork)")
    for metric in METRICS:
        rows = outcomes(fam, metric)
        if not rows:
            continue
        result["outcomes"][metric] = rows
        print(f"   {metric}")
        for r in rows:
            cells = "; ".join(f"{c}: {' '.join(fmt(v, 0) for v in vs)}" for c, vs in r["by"].items())
            print(f"      {r['job']} {r['parent']} (step {r['step']}): {cells}"
                  + (f"   [left out: {'; '.join(r['left_out'])}]" if r["left_out"] and metric == METRICS[0] else ""))
        conds = list(dict.fromkeys(c for r in rows for c in r["by"]))
        base = condition(rows[0]["parent"])
        for c in conds:
            s, df = pooled_sd([r["by"].get(c, []) for r in rows])
            if s is not None:
                print(f"      spread within a family, {c}: SD {s:.1f} ({df} df)")
        for c in conds:
            if c == base:
                continue
            p = paired(rows, base, c)
            if p:
                result["paired"].setdefault(metric, {})[c] = p
                step = rows[0]["step"]
                ind = independent(a.independent, step, metric) if a.independent else {}
                line = (f"      {c} - {base}, paired: {p['mean']:+.1f} (SE {fmt(p['se'])}; per family "
                        f"{' '.join(f'{d:+.0f}' for d in p['per_family'])})")
                print(line)
                sb, so = sd(ind.get(base, [])), sd(ind.get(c, []))
                if sb is not None and so is not None and p["noise_sd"][base] and p["noise_sd"][c]:
                    # runs per arm (independent) or families with one run per arm (forked) for the same standard error
                    ratio = (sb ** 2 + so ** 2) / (p["noise_sd"][base] ** 2 + p["noise_sd"][c] ** 2)
                    print(f"         independent runs at step {step}: SD {sb:.1f} ({base}, n={len(ind[base])}), {so:.1f} ({c}, "
                          f"n={len(ind[c])}); for the same standard error, independent runs need {ratio:.1f}x as many "
                          f"runs per arm as forked families")
                    p["independent_sd"] = {base: sb, c: so}
                    p["runs_ratio"] = ratio
    print(f"\ncheck {'passed' if ok else 'FAILED'}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1, default=str)


if __name__ == "__main__":
    main()
