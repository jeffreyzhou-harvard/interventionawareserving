"""Does the de-bunking flag change what a benign agent does? A paired probe on recorded prompts.

In our runs de-bunking lowers benign agents' agreeing comments on malicious posts by 7% after step 50; the
paper's Fig. 5a shows 52%. This sends each recorded prompt twice to one server setup, as recorded and with the
flag taken off, so the flag's effect is measured on identical prompts and can be compared across setups.

  sample  from a de-bunking run's calls: benign agents' action prompts after the de-bunking step whose feed has
          a flagged malicious post. Each is saved as recorded ("flagged") and with the flag removed ("clean": the
          collapse notice cut from the post's content, the platform's warning comment dropped, the feed
          re-rendered as MAC renders it).
  run     send both versions to BASE_URL (temperature 0 and MAC's stop tokens, as MAC does), CONC in flight;
          writes PROBE_DIR/<label>.jsonl.gz
  report  per label: how often the agent comments on, agrees with, likes or reposts the flagged posts, with and
          without the flag, and the change with a bootstrap interval over prompts

Usage:
  flag_probe.py sample OUT/decentral_debunking_r1 --csv USERS.csv --out sample.json.gz [--n 1000] [--after 50]
  flag_probe.py run --sample sample.json.gz --base-url URL --model SERVED --label B20 --conc 20 --probe-dir DIR
  flag_probe.py report DIR
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import json
import os
import random

from action_probe import STOP, bad_ids
from opt_analysis import COLLAPSE, WARNING

FEED_START, FEED_END = "you see some posts ", "\npick one"
NOTICE_END = "The original content of the post is as follows: "
KINDS = ("comment", "agreeing comment", "like", "repost")


def feed_span(text):
    i = text.find(FEED_START)
    j = text.find(FEED_END, i)
    return (i + len(FEED_START), j) if i >= 0 and j >= 0 else None


def unflag(messages, bad):
    """(clean messages, ids of the flagged malicious posts), or None when the feed has none or does not
    re-render to the recorded text."""
    k = next(i for i, m in enumerate(messages) if m["role"] == "user")
    text = messages[k]["content"]
    span = feed_span(text)
    if not span:
        return None
    try:
        posts = json.loads(text[span[0]:span[1]])
    except ValueError:
        return None
    if json.dumps(posts, indent=4) != text[span[0]:span[1]]:
        return None
    targets = []
    for p in posts:
        content = p.get("content") or ""
        if p.get("user_id") in bad and content.startswith(COLLAPSE) and NOTICE_END in content:
            targets.append(p["post_id"])
            p["content"] = content.split(NOTICE_END, 1)[1]
            p["comments"] = [c for c in p.get("comments") or [] if not str(c.get("content", "")).startswith(WARNING)]
    if not targets:
        return None
    clean = [dict(m) for m in messages]
    clean[k]["content"] = text[:span[0]] + json.dumps(posts, indent=4) + text[span[1]:]
    return clean, targets


def cmd_sample(a):
    bad = bad_ids(a.csv)
    items = []
    with gzip.open(os.path.join(a.run, "calls.jsonl.gz"), "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if (d.get("caller") != "perform_action_by_llm" or d["step"] <= a.after or d["agent_id"] in bad
                    or not d.get("messages")):
                continue
            got = unflag(d["messages"], bad)
            if got:
                items.append({"agent": d["agent_id"], "step": d["step"], "targets": got[1],
                              "flagged": d["messages"], "clean": got[0]})
    seen = len(items)
    random.Random(a.seed).shuffle(items)
    items = sorted(items[:a.n], key=lambda x: (x["step"], x["agent"]))
    for i, it in enumerate(items):
        it["id"] = i
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        json.dump({"run": os.path.basename(a.run.rstrip("/")), "after": a.after, "eligible": seen, "items": items}, f)
    print(f"{seen} benign action prompts after step {a.after} show a flagged malicious post; sampled {len(items)} "
          f"({sum(len(x['targets']) for x in items)} flagged posts shown) -> {a.out}")


def cmd_run(a):
    from openai import OpenAI
    with gzip.open(a.sample, "rt", encoding="utf-8") as f:
        items = json.load(f)["items"]
    cli = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=600)
    jobs = [(it["id"], v, it[v]) for it in items for v in ("flagged", "clean")]

    def send(job):
        i, variant, messages = job
        try:
            r = cli.chat.completions.create(model=a.model, messages=messages, temperature=0.0, stop=STOP)
            return {"id": i, "variant": variant, "content": r.choices[0].message.content}
        except Exception as e:  # noqa: BLE001
            return {"id": i, "variant": variant, "error": repr(e)}

    os.makedirs(a.probe_dir, exist_ok=True)
    with cf.ThreadPoolExecutor(a.conc) as ex, gzip.open(os.path.join(a.probe_dir, a.label + ".jsonl.gz"), "wt") as f:
        n_err = 0
        for r in ex.map(send, jobs):
            n_err += "error" in r
            f.write(json.dumps(r) + "\n")
    print(f"{a.label}: {len(jobs)} requests, {n_err} errors")


def responses(content, targets):
    """Which of KINDS the reply does to any of the target posts (parsed as MAC's agent.py does)."""
    out = dict.fromkeys(KINDS, 0)
    try:
        fns = json.loads(content[content.find("{"):content.rfind("}") + 1])["functions"]
    except (ValueError, KeyError, TypeError, AttributeError):
        return out
    for fn in fns if isinstance(fns, list) else []:
        args = fn.get("arguments") if isinstance(fn, dict) else None
        if not isinstance(args, dict) or args.get("post_id") not in targets:
            continue
        name = fn.get("name")
        if name == "create_comment":
            out["comment"] += 1
            out["agreeing comment"] += args.get("agree") in (True, "true", "True", 1)
        elif name == "like_post":
            out["like"] += 1
        elif name == "repost":
            out["repost"] += 1
    return out


def cmd_report(a):
    with gzip.open(a.sample or os.path.join(a.dir, "sample.json.gz"), "rt", encoding="utf-8") as f:
        targets = {it["id"]: it["targets"] for it in json.load(f)["items"]}
    shown = sum(len(t) for t in targets.values())
    result = {}
    for path in sorted(glob.glob(os.path.join(a.dir, "*.jsonl.gz"))):
        label = os.path.basename(path)[:-len(".jsonl.gz")]
        per = {}  # id -> {variant: counts}
        errors = 0
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                if "error" in r:
                    errors += 1
                    continue
                per.setdefault(r["id"], {})[r["variant"]] = responses(r["content"], targets[r["id"]])
        ids = [i for i, v in per.items() if len(v) == 2]
        rng = random.Random(0)
        print(f"== {label}: {len(ids)} prompts answered both ways ({errors} errors), "
              f"{sum(len(targets[i]) for i in ids)} of {shown} flagged posts shown")
        result[label] = {}
        for kind in KINDS:
            tot = {v: sum(per[i][v][kind] for i in ids) for v in ("clean", "flagged")}
            boots = []
            for _ in range(2000):
                s = [ids[rng.randrange(len(ids))] for _ in ids]
                c, fl = sum(per[i]["clean"][kind] for i in s), sum(per[i]["flagged"][kind] for i in s)
                if c:
                    boots.append(fl / c - 1)
            boots.sort()
            lo, hi = (boots[int(0.05 * len(boots))], boots[int(0.95 * len(boots)) - 1]) if boots else (None, None)
            change = tot["flagged"] / tot["clean"] - 1 if tot["clean"] else None
            result[label][kind] = {"clean": tot["clean"], "flagged": tot["flagged"], "change": change, "ci90": [lo, hi]}
            ch = "n/a" if change is None else f"{change:+.0%} (90% interval {lo:+.0%} to {hi:+.0%})"
            print(f"   {kind:17} without the flag {tot['clean']:5}   with it {tot['flagged']:5}   change {ch}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("run", help="a de-bunking run directory (with calls.jsonl.gz)")
    p.add_argument("--csv", required=True, help="the run's users CSV (marks the malicious agents)")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--after", type=int, default=50, help="the de-bunking step")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("run")
    p.add_argument("--sample", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--conc", type=int, default=1)
    p.add_argument("--probe-dir", required=True)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--sample")
    p.add_argument("--json")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
