#!/usr/bin/env python3
"""Where do runs of the same w250 branches stop giving the same answers, and which run moved?

fixtest_check.py counts the answers of one run that differ from a reference. Most of those follow from an earlier
difference: once one answer in a branch changes, the branch's later prompts change. This script separates the two.
For every call (branch, step, agent, call) it groups the runs by prompt (messages and tools) and looks at the answers
inside a group:

  root       the run's answer differs from every other run that sent the same prompt, and those others agree
             (needs at least three runs with that prompt). `logprob-only` when the text and tool calls are equal.
  pair       two runs sent the prompt and their answers differ: one of them moved, the data does not say which
  split      three or more runs sent the prompt and no single run is the odd one
  follows    the run's prompt is not the prompt of most runs for that call: it follows an earlier difference

Roots that share one server request (memo hands a leader's answer to the branches that wait on it) are one event.
Each event is listed with what the server log says about the request: tokens loaded back from the host tier
(cached_tokens_details.host), retractions, and the proxy's retry count.

A branch can also leave the others with no root at all: a prompt changes although every earlier answer agreed. For
those the script prints, per run, the calls that did not return 200, the calls one run made and the others did not,
and (--explain N) the lines of the first changed prompt of the first N such branches.

  python w250_diverge.py --run seq=<dir>:lru/iso_int --run stock=<dir>:sys/allsys ... --out diverge.json
"""
import argparse
import difflib
import glob
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict


def files(d, pattern):
    return sorted(glob.glob(os.path.join(d, pattern)) + glob.glob(os.path.join(d, pattern + ".gz")))


def jsonl(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def sha(x):
    return hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


def digests(r):
    """(prompt, answer text, whole answer with logprobs) of one call record."""
    req = r.get("request") or {}
    ch = ((r.get("response") or {}).get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = [((t.get("function") or {}).get("name"), (t.get("function") or {}).get("arguments")) for t in m.get("tool_calls") or []]
    lp = [(t.get("token"), t.get("logprob"), [(x.get("token"), x.get("logprob")) for x in t.get("top_logprobs") or []])
          for t in ((ch.get("logprobs") or {}).get("content") or [])]
    text = sha([m.get("content"), tcs, ch.get("finish_reason")])
    return sha([req.get("messages"), req.get("tools")]), text, sha([text, lp])


def prompt_text(r):
    return "\n".join(f"[{m.get('role')}] {m.get('content') if isinstance(m.get('content'), str) else json.dumps(m.get('content'))}"
                     + (f" tool_calls={json.dumps(m.get('tool_calls'))}" if m.get("tool_calls") else "")
                     for m in (r.get("request") or {}).get("messages") or [])


def prompts_of(run_dir, block, arm, keys):
    """key -> prompt text, for a few keys (a second pass, so that load() keeps only digests)."""
    out = {}
    for f in files(os.path.join(run_dir, block, "calls"), "*.jsonl"):
        for r in jsonl(f):
            if r.get("kind") == "call" and r.get("arm") == arm and r.get("status") == 200:
                k = (r["branch"], r["step"], r["agent"], r["call"])
                if k in keys:
                    out[k] = prompt_text(r)
    return out


def load(run_dir, block, arm, other=None):
    """key -> dict(prompt, text, full, memo, leader rid, retries, seed) for one item of one run. `other` collects
    the item's records that are not a call answered with 200."""
    out = {}
    for f in files(os.path.join(run_dir, block, "calls"), "*.jsonl"):
        for r in jsonl(f):
            if r.get("arm") != arm:
                continue
            if r.get("kind") != "call" or r.get("status") != 200:
                if other is not None:
                    other.append({k: r.get(k) for k in ("kind", "status", "branch", "step", "agent", "call", "retry_count", "error")})
                continue
            p, t, a = digests(r)
            out[(r["branch"], r["step"], r["agent"], r["call"])] = {
                "prompt": p, "text": t, "full": a, "memo": r.get("memo"), "rid": r.get("rid"),
                "leader": r.get("memo_of") or r.get("rid"), "retries": int(r.get("retry_count") or 0),
                "seed": (r.get("request") or {}).get("seed")}
    return out


def server_rows(run_dir, block):
    """rid -> (host-tier tokens, device-tier tokens, retractions) from the server's request log."""
    out = {}
    for f in files(os.path.join(run_dir, block, "server_requests"), "*.log"):
        for d in jsonl(f):
            det = d.get("cached_tokens_details") or {}
            if isinstance(det, dict) and d.get("id"):
                out[d["id"]] = (det.get("host") or 0, det.get("device") or 0, d.get("total_retractions") or 0)
    return out


def classify(runs):
    """runs: name -> {key -> record}. Returns per-run counts and each run's root records."""
    names = list(runs)
    counts = {n: Counter() for n in names}
    roots = {n: [] for n in names}
    pairs = []
    for key in sorted(set().union(*[set(v) for v in runs.values()]), key=lambda k: (k[1], str(k[0]), k[2], k[3])):
        have = [n for n in names if key in runs[n]]
        for n in names:
            counts[n]["calls" if n in have else "absent"] += 1
        groups = defaultdict(list)
        for n in have:
            groups[runs[n][key]["prompt"]].append(n)
        biggest = max(len(g) for g in groups.values())
        for prompt, g in groups.items():
            if len(g) < biggest or (len(g) == 1 and len(have) > 1):
                for n in g:
                    counts[n]["follows"] += 1
                continue
            answers = defaultdict(list)
            for n in g:
                answers[runs[n][key]["full"]].append(n)
            if len(answers) == 1:
                for n in g:
                    counts[n]["same"] += 1
            elif len(g) == 2:
                pairs.append((key, tuple(g)))
                for n in g:
                    counts[n]["pair"] += 1
            else:
                odd = [v[0] for v in answers.values() if len(v) == 1]
                if len(answers) == 2 and len(odd) == 1:
                    n = odd[0]
                    others = [x for x in g if x != n]
                    kind = "root logprob-only" if runs[n][key]["text"] == runs[others[0]][key]["text"] else "root"
                    counts[n][kind] += 1
                    roots[n].append((key, kind))
                    for x in others:
                        counts[x]["same"] += 1
                else:
                    for n in g:
                        counts[n]["split"] += 1
    return counts, roots, pairs


def events(name, recs, root_keys, srv):
    """Roots of one run grouped by the server request that produced the answer."""
    ev = defaultdict(lambda: {"keys": [], "kinds": Counter()})
    for key, kind in root_keys:
        e = ev[recs[key]["leader"]]
        e["keys"].append(key)
        e["kinds"][kind] += 1
    out = []
    for leader, e in ev.items():
        host, device, retr = srv.get(leader, (None, None, None))
        k0 = min(e["keys"], key=lambda k: (k[1], str(k[0])))
        out.append({"request": leader, "step": k0[1], "agent": k0[2], "branches": sorted({str(k[0]) for k in e["keys"]}),
                    "answers": len(e["keys"]), "kinds": dict(e["kinds"]), "host_tokens": host, "device_tokens": device,
                    "retractions": retr, "retries": max(recs[k]["retries"] for k in e["keys"]),
                    "memo": sorted({str(recs[k]["memo"]) for k in e["keys"]})})
    return sorted(out, key=lambda x: (x["step"], x["request"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=<run dir>:<block>/<item>; give three or more")
    ap.add_argument("--out", required=True)
    ap.add_argument("--explain", type=int, default=3, help="branches per run whose first changed prompt is printed")
    a = ap.parse_args()
    runs, srv, where, other, src = {}, {}, {}, {}, {}
    for spec in a.run:
        name, rest = spec.split("=", 1)
        d, _, bi = rest.rpartition(":")
        block, _, arm = bi.partition("/")
        other[name] = []
        runs[name] = load(d, block, arm, other[name])
        src[name] = (d, block, arm)
        srv[name] = server_rows(d, block)
        where[name] = rest
        print(f"{name}: {len(runs[name])} calls, {len(srv[name])} server rows ({rest})", flush=True)
    counts, roots, pairs = classify(runs)
    out = {"runs": where, "counts": {n: dict(c) for n, c in counts.items()}, "events": {}, "pairs": len(pairs)}
    for n in runs:
        ev = events(n, runs[n], roots[n], srv[n])
        out["events"][n] = ev
        host = sum(1 for e in ev if e["host_tokens"])
        first = {}
        for key, _ in roots[n]:
            first[str(key[0])] = min(first.get(str(key[0]), key[1]), key[1])
        c = counts[n]
        print(f"\n{n}: {c['calls']} calls; {c['same']} agree with the runs that sent the same prompt; "
              f"{c['root']} roots (+{c['root logprob-only']} logprob-only) from {len(ev)} server requests "
              f"({host} of them loaded tokens from the host tier, {sum(1 for e in ev if e['retries'])} retried, "
              f"{sum(1 for e in ev if e['retractions'])} retracted); {c['follows']} follow an earlier difference; "
              f"{c['pair']} in undecided pairs; {c['split']} split; roots in {len(first)} branches")
        for e in ev[:12]:
            print(f"   step {e['step']} agent {e['agent']} {e['request']}: {e['answers']} answers in {len(e['branches'])} "
                  f"branches {e['kinds']}; host tokens {e['host_tokens']}, device {e['device_tokens']}, "
                  f"retractions {e['retractions']}, retries {e['retries']}, memo {e['memo']}")
    # Branches that left the others: per run and branch, the first call whose prompt is not the majority's
    out["other_records"] = other
    out["first_changed_prompt"], out["only_here"], out["missing_here"] = {}, {}, {}
    names = list(runs)
    allkeys = set().union(*[set(v) for v in runs.values()])
    for n in names:
        first = {}
        for key in allkeys:
            have = [x for x in names if key in runs[x]]
            if n not in have or len(have) < 2:
                continue
            c = Counter(runs[x][key]["prompt"] for x in have)
            top, cnt = c.most_common(1)[0]
            if runs[n][key]["prompt"] != top and cnt > 1 or (len(c) == len(have) > 2):
                b = str(key[0])
                if b not in first or (key[1], key[2], key[3]) < (first[b][1], first[b][2], first[b][3]):
                    first[b] = key
        only = sorted((k for k in runs[n] if all(k not in runs[x] for x in names if x != n)), key=lambda k: (k[1], str(k[0]), k[2], k[3]))
        missing = sorted((k for k in allkeys if k not in runs[n] and sum(k in runs[x] for x in names) >= 2),
                         key=lambda k: (k[1], str(k[0]), k[2], k[3]))
        # a call made or missed before the branch's first changed prompt is a candidate cause
        def early(keys):
            return [k for k in keys if str(k[0]) not in first or (k[1], k[2], k[3]) < (first[str(k[0])][1], first[str(k[0])][2], first[str(k[0])][3])]
        out["first_changed_prompt"][n] = {b: list(k) for b, k in sorted(first.items(), key=lambda x: (x[1][1], x[0]))}
        out["only_here"][n], out["missing_here"][n] = [list(k) for k in only], [list(k) for k in missing]
        steps = Counter(k[1] for k in first.values())
        print(f"\n{n}: {len(first)} branches have a changed prompt (first at step: {dict(sorted(steps.items()))}); "
              f"{len(other[n])} records that are not a call answered with 200 {dict(Counter((o['kind'], o['status']) for o in other[n]))}; "
              f"{len(only)} calls only this run made ({len(early(only))} before its branch's first changed prompt), "
              f"{len(missing)} calls it did not make ({len(early(missing))} before)")
        for o in other[n][:6]:
            print(f"   not 200: {o}")
        for k in early(only)[:6]:
            print(f"   only here, before any changed prompt in its branch: {k}")
        for k in early(missing)[:6]:
            print(f"   missing here, before any changed prompt in its branch: {k}")
        show = sorted(first.values(), key=lambda k: (k[1], str(k[0]), k[2], k[3]))[:a.explain]
        if show:
            mine = prompts_of(*src[n], set(show))
            ref_name = next(x for x in names if x != n)
            theirs = prompts_of(*src[ref_name], set(show))
            for k in show:
                if k in mine and k in theirs:
                    d = [x for x in difflib.unified_diff(theirs[k].split("\n"), mine[k].split("\n"), lineterm="", n=0)
                         if not x.startswith(("---", "+++", "@@"))]
                    print(f"   first changed prompt {k} against {ref_name} ({len(d)} changed lines):")
                    for x in d[:10]:
                        print(f"      {x[:230]}")
    json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
