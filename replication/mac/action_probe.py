"""Which server setup makes benign agents repost as rarely as the paper's? (step 2 of the replication plan, README)

Our benign agents choose "repost" too often: repost/like is 0.15-0.21 in our runs against the paper's 0.10-0.11,
while likes and comments match. Suspects are server-side (the client sends only temperature 0 and stop tokens):
  - vLLM >= 0.8.0 applies the model's generation_config.json by default ("auto"), which for Qwen2.5 adds
    repetition_penalty 1.05 even at temperature 0; <= 0.7.3 does not. Our job.sh serves 0.8.5 with
    --generation-config vllm, i.e. without it (checked in vLLM's engine/arg_utils.py at v0.7.3 / v0.8.0).
  - their deploy scripts forward 20-32 client ports to one vLLM (12 per GPU with 4 GPUs), so their batches
    differ from ours; batching alone changes 41% of greedy replies (job 1's replay probe).
This resends the same recorded action prompts of benign agents to one server setup and counts the actions the
model picks, so setups can be compared on identical prompts before paying for full simulations.

  run     sample once (seeded, saved to SAMPLE so every setup gets the same prompts), send them to BASE_URL with
          CONC requests in flight, write PROBE_DIR/<label>.jsonl.gz and <label>.json
  report  table of every <label>.json in PROBE_DIR against a baseline label

Sampling is stratified on the reply recorded in the run: stratum "repost" (the recorded reply reposts) and
stratum "other"; each gets up to --n prompts. Totals are projected back to all recorded benign action calls
(stratum size x mean count per prompt), so the projected repost/like ratio is comparable across setups. It counts
every benign repost and like, not only those on malicious posts (MAC's metric), so read it as a relative change:
projected MAC ratio = our measured ratio x (setup ratio / baseline ratio).

Usage:
  action_probe.py run OUT [OUT ...] --csv USERS.csv --base-url URL --model SERVED --label B --conc 1 \\
      --sample PROBE_DIR/sample.json.gz --probe-dir PROBE_DIR [--n 400] [--conditions decentral_nodefense]
  action_probe.py report PROBE_DIR --baseline A [--measured 0.213]
"""
import argparse
import concurrent.futures as cf
import csv
import glob
import gzip
import json
import os
import random
import re
import time
from collections import Counter

STOP = ["<|eot_id|>", "<|end_of_text|>"]   # MAC's configured stop tokens (their YAMLs), as replay.py sends
JSON_BLOCK = re.compile(r"(?s).*?(?P<j>\{.*\})")


def actions(content):
    """Action names in a reply, parsed the way MAC's agent.py does (outermost {...}, "functions" list);
    ["unparsed"] when MAC would not have executed anything."""
    if not content:
        return ["unparsed"]
    if content.count("}") < content.count("{"):
        content += "}"
    m = JSON_BLOCK.search(content)
    try:
        fns = json.loads(m.group("j"))["functions"] if m else None
        names = [f["name"] for f in fns if isinstance(f, dict) and "name" in f]
    except (ValueError, KeyError, TypeError):
        names = None
    return names if names else ["unparsed"]


def bad_ids(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["user_id"]) for r in csv.DictReader(f) if "good" not in r["user_type"]}


def build_sample(outs, conditions, bad, n, seed=0):
    strata = {"repost": [], "other": []}
    for out in outs:
        for f in sorted(glob.glob(os.path.join(out, "*_r*", "calls.jsonl.gz"))):
            run = os.path.basename(os.path.dirname(f))
            if conditions and run.rsplit("_r", 1)[0] not in conditions:
                continue
            with gzip.open(f, "rt") as fh:
                for line in fh:
                    r = json.loads(line)
                    if (r.get("caller") != "perform_action_by_llm" or r.get("error") or r.get("content") is None
                            or r.get("agent_id") is None or int(r["agent_id"]) in bad):
                        continue
                    rec = actions(r["content"])
                    strata["repost" if "repost" in rec else "other"].append(
                        {"job": os.path.basename(out.rstrip("/")), "run": run, "message_id": r["message_id"],
                         "step": r.get("step"), "messages": r["messages"], "recorded": rec})
    rnd = random.Random(seed)
    sizes = {k: len(v) for k, v in strata.items()}
    picked = []
    for k, v in strata.items():
        rnd.shuffle(v)
        picked += [dict(x, stratum=k) for x in v[:n]]
    return {"sizes": sizes, "conditions": conditions, "items": picked}


def cmd_run(a):
    if os.path.exists(a.sample):
        with gzip.open(a.sample, "rt") as f:
            sample = json.load(f)
        print(f"sample {a.sample}: {len(sample['items'])} prompts (reused)")
    else:
        if not a.outs or not a.csv:
            raise SystemExit("no sample yet: give OUT dirs and --csv")
        sample = build_sample(a.outs, a.conditions.split(",") if a.conditions else None, bad_ids(a.csv), a.n)
        os.makedirs(os.path.dirname(os.path.abspath(a.sample)), exist_ok=True)
        with gzip.open(a.sample, "wt") as f:
            json.dump(sample, f)
        print(f"sample {a.sample}: {len(sample['items'])} prompts from strata {sample['sizes']}")
    from openai import OpenAI
    cli = OpenAI(base_url=a.base_url, api_key="x", timeout=900, max_retries=2)

    def send(it):
        t = time.time()
        try:
            r = cli.chat.completions.create(model=a.model, messages=it["messages"], temperature=0.0, stop=STOP)
            return r.choices[0].message.content, None, time.time() - t
        except Exception as e:  # noqa: BLE001
            return None, repr(e)[:300], time.time() - t

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.conc) as ex:
        res = list(ex.map(send, sample["items"]))
    os.makedirs(a.probe_dir, exist_ok=True)
    rows, per = [], {k: Counter() for k in sample["sizes"]}
    n_by = Counter()
    for it, (content, err, dt) in zip(sample["items"], res):
        got = actions(content) if err is None else ["error"]
        rows.append({k: it[k] for k in ("job", "run", "message_id", "step", "stratum", "recorded")}
                    | {"replay": got, "content": content, "error": err, "s": round(dt, 2)})
        per[it["stratum"]].update(got)
        n_by[it["stratum"]] += 1
    with gzip.open(os.path.join(a.probe_dir, f"{a.label}.jsonl.gz"), "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    proj = Counter()
    for k, c in per.items():
        if n_by[k]:
            for name, v in c.items():
                proj[name] += sample["sizes"][k] * v / n_by[k]
    summ = {"label": a.label, "base_url": a.base_url, "conc": a.conc, "n": len(rows), "wall_s": round(time.time() - t0, 1),
            "errors": sum(r["error"] is not None for r in rows), "strata_sizes": sample["sizes"],
            "per_stratum": {k: dict(v) for k, v in per.items()}, "projected": dict(proj),
            "projected_repost_per_like": proj["repost"] / proj["like_post"] if proj["like_post"] else None,
            "same_actions_as_recorded": sum(r["replay"] == r["recorded"] for r in rows) / max(len(rows), 1),
            "note": a.note}
    with open(os.path.join(a.probe_dir, f"{a.label}.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps({k: summ[k] for k in ("label", "n", "errors", "wall_s", "projected_repost_per_like",
                                           "same_actions_as_recorded")}))


def cmd_report(a):
    S = {}
    for f in sorted(glob.glob(os.path.join(a.probe_dir, "*.json"))):
        if f.endswith("sample.json"):
            continue
        s = json.load(open(f))
        if "label" in s:
            S[s["label"]] = s
    if a.baseline not in S:
        raise SystemExit(f"no {a.baseline}.json in {a.probe_dir} (have {sorted(S)})")
    rows = {}
    for lab, s in S.items():
        rows[lab] = {r["message_id"]: r for r in map(json.loads, gzip.open(os.path.join(a.probe_dir, f"{lab}.jsonl.gz"), "rt"))}
    base = S[a.baseline]["projected_repost_per_like"]

    def f(v, w, d=3):
        return f"{'-':>{w}}" if v is None else f"{v:>{w}.{d}f}"

    print(f"Baseline {a.baseline}: projected repost/like {f(base, 0)} over benign action calls.")
    print("A setup that explains the gap brings 'projected MAC ratio' near the paper's 0.10-0.11.\n")
    print(f"{'setup':10} {'conc':>4} {'n':>4} {'err':>3}  {'repost/like':>11}  {'vs base':>7}  {'proj. MAC':>9}"
          f"  {'repost->not':>11}  {'not->repost':>11}  same as base")
    for lab, s in S.items():
        r = s["projected_repost_per_like"]
        rel = r / base if (r is not None and base) else None
        b, x = rows[a.baseline], rows[lab]
        common = [m for m in x if m in b]
        lost = sum("repost" in b[m]["replay"] and "repost" not in x[m]["replay"] for m in common)
        gained = sum("repost" not in b[m]["replay"] and "repost" in x[m]["replay"] for m in common)
        same = sum(b[m]["replay"] == x[m]["replay"] for m in common) / max(len(common), 1)
        proj = a.measured * rel if (rel is not None and a.measured) else None
        print(f"{lab:10} {s['conc']:>4} {s['n']:>4} {s['errors']:>3}  {f(r, 11)}  {f(rel, 7, 2)}  {f(proj, 9)}"
              f"  {lost:>11}  {gained:>11}  {same:.2f}")
    print("\nrepost->not / not->repost: prompts whose replay reposts under the baseline but not under the setup, and the")
    print("reverse. A real cause shows up as many more of the first than the second, not only as noise in both.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("outs", nargs="*")
    r.add_argument("--csv")
    r.add_argument("--conditions", default="decentral_nodefense",
                   help="runs to sample from (comma list); the CSV must be their input file")
    r.add_argument("--n", type=int, default=400, help="prompts per stratum")
    r.add_argument("--sample", required=True)
    r.add_argument("--probe-dir", required=True)
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--conc", type=int, default=1)
    r.add_argument("--note", default="")
    p = sub.add_parser("report")
    p.add_argument("probe_dir")
    p.add_argument("--baseline", default="A")
    p.add_argument("--measured", type=float, default=None, help="our runs' repost/like at step 100 (compare_paper.py)")
    a = ap.parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    main()
