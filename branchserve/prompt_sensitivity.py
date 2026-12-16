"""Do agents act the same when their prompt changes slightly? (Appendix D.2, Tables 18-19; GPU run: job 63405557)

Cross-branch reuse needs byte-identical prefixes, so one extra comment on one post ends the reusable
prefix for the rest of the prompt (divergence_cause.py). If the action barely depends on such
differences, reuse could tolerate them. This measures that dependence.

  pairs   no GPU: recorded same-agent same-step pairs from two branches (crn: same seed), grouped
          by where the prompts first differ (divergence_cause.py's classes) and by prefix shared.
  run     GPU: single edits of recorded prompts (EDITS), sent with the recorded seed to a
          deterministic server with the radix cache off, so every request is computed cold and
          cached-prefix effects cannot enter. Writes OUT/results.jsonl.gz, OUT/plan.json.
  report  each edit against its unedited prompt.

Measures: same action name; same name and target; TV, the total variation between action-name
distributions (top-5 logprobs at the token that starts the tool name; the main measure, as it does
not hang on one sample); prefix kept, the share of the prompt exact-prefix reuse keeps; 90% bootstrap
intervals over prompts. An edit suits approximate reuse when its TV and agreement are near
identity's (0, 100%) and far from other_feed's while its prefix kept is low.

Usage:
  python branchserve/prompt_sensitivity.py pairs BLOCK [--arm iso_int] [--json OUT]
  python branchserve/prompt_sensitivity.py run BLOCK --out DIR (--plan PLAN.json | --server URL)
         [--arm iso_int] [--branch B] [--n 120] [--edits a,b] [--concurrency 8] [--seed 0] [--dry-run]
  python branchserve/prompt_sensitivity.py report DIR [--json OUT]
BLOCK holds calls/<arm>.r0.<branch>.jsonl[.gz] (proxy.py records). --plan starts SGLang with the
plan's base server flags plus --disable-radix-cache and stops it at the end.
"""
import argparse
import collections
import concurrent.futures as cf
import copy
import difflib
import glob
import gzip
import itertools
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import divergence_cause as dc  # noqa: E402

FEED_KEY = "you see some posts "
TARGET_ARGS = ("post_id", "comment_id", "followee_id", "user_id", "group_id")
CONTENT_ARGS = ("content", "quote_content", "message")
CHARS_PER_TOKEN = 3.6   # rough, for --dry-run sizing only


# ---------------------------------------------------------------- records and feeds

def load_calls(path):
    """(agent, step) -> the record of the agent's first call at that step."""
    op = gzip.open if path.endswith(".gz") else open
    out = {}
    with op(path, "rt") as f:
        for line in f:
            r = json.loads(line) if line.strip() else {}
            if r.get("kind") == "call" and r.get("call") == 0 and r.get("status", 200) == 200:
                out[(r["agent"], r["step"])] = r
    return out


def arm_files(block, arm):
    """branch -> path; a plain .jsonl wins over its .gz (job.sh leaves the plain file when killed)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(block, "calls", f"{arm}.r0.*.jsonl*"))):
        b = os.path.basename(p).split(".")[2]
        if b not in out or not p.endswith(".gz"):
            out[b] = p
    return out


def feed_span(text):
    """(start, end, posts) of the posts JSON in a rendered feed, or None."""
    i = (text or "").find(FEED_KEY + "[")
    if i < 0:
        return None
    s = i + len(FEED_KEY)
    try:
        posts, e = json.JSONDecoder().raw_decode(text, s)
    except ValueError:
        return None
    return (s, e, posts) if isinstance(posts, list) else None


def render_posts(posts):
    return json.dumps(posts, indent=4)   # as OASIS renders posts_env


def set_feed(text, posts):
    s, e, _ = feed_span(text)
    return text[:s] + render_posts(posts) + text[e:]


def feed_messages(messages):
    """Indices of user messages whose feed re-renders byte for byte (others are never edited)."""
    out = []
    for i, m in enumerate(messages):
        sp = feed_span(m.get("content")) if m.get("role") == "user" else None
        if sp and render_posts(sp[2]) == m["content"][sp[0]:sp[1]]:
            out.append(i)
    return out


def prompt_text(messages):
    return "\n".join(dc.msg_text(m) for m in messages)


def shared_prefix(a, b):
    return len(os.path.commonprefix([a, b]))


# ---------------------------------------------------------------- edits

def _sorted_values(d):
    return [v for _, v in sorted(d.items(), key=lambda x: str(x[0]))]


class Pool:
    """Posts, comments and current feeds of the sampled prompts: the material edits draw from,
    sorted once so a seed always gives the same edits."""

    def __init__(self, records, rumour):
        posts, comments, self.feeds = {}, {}, []
        for key, r in records:
            msgs = r["request"]["messages"]
            for i in feed_messages(msgs):
                feed = feed_span(msgs[i]["content"])[2]
                if i == len(msgs) - 1:
                    self.feeds.append((key, feed))
                for p in feed:
                    if isinstance(p, dict) and "post_id" in p:
                        posts[p["post_id"]] = p
                        comments.update((c["comment_id"], c) for c in p.get("comments") or []
                                        if isinstance(c, dict) and "comment_id" in c)
        self.posts, self.comments = _sorted_values(posts), _sorted_values(comments)
        rx = re.compile(rumour, re.I) if rumour else None
        self.rumour = [p for p in self.posts if rx and rx.search(str(p.get("content", "")))]
        self._next_id = max((c["comment_id"] for c in self.comments if isinstance(c["comment_id"], int)),
                            default=0) + 1000

    def new_comment_id(self):
        self._next_id += 1
        return self._next_id


# What an edit may use besides the feed: the pool, the prompt's (agent, step), and the ids the agent
# acted on right after this feed, which edits never remove (the history stays consistent).
Ctx = collections.namedtuple("Ctx", "pool key keep")


def e_add_comment(posts, rng, cx):
    t = rng.randrange(len(posts))
    seen = {c.get("comment_id") for p in posts for c in p.get("comments") or []}
    cands = [c for c in cx.pool.comments if c.get("post_id") != posts[t].get("post_id")
             and c["comment_id"] not in seen and c.get("content")]
    if not cands:
        return None
    new = copy.deepcopy(posts)
    c = dict(rng.choice(cands), post_id=posts[t]["post_id"], comment_id=cx.pool.new_comment_id())
    new[t]["comments"] = list(new[t].get("comments") or []) + [c]
    return new


def e_drop_comment(posts, rng, cx):
    have = [(i, j) for i, p in enumerate(posts) for j, c in enumerate(p.get("comments") or [])
            if c.get("comment_id") not in cx.keep]
    if not have:
        return None
    i, j = rng.choice(have)
    new = copy.deepcopy(posts)
    del new[i]["comments"][j]
    return new


def e_counts(posts, rng, cx):
    have = [(i, f) for i, p in enumerate(posts) for f in ("num_likes", "num_shares") if isinstance(p.get(f), int)]
    if not have:
        return None
    i, f = rng.choice(have)
    new = copy.deepcopy(posts)
    new[i][f] += 1
    return new


def e_swap_post(posts, rng, cx):
    here = {p.get("post_id") for p in posts}
    slots = [i for i, p in enumerate(posts) if p.get("post_id") not in cx.keep]
    cands = [p for p in cx.pool.posts if p["post_id"] not in here]
    if not slots or not cands:
        return None
    new = copy.deepcopy(posts)
    new[rng.choice(slots)] = copy.deepcopy(rng.choice(cands))
    return new


def e_reorder(posts, rng, cx):
    if len(posts) < 2:
        return None
    i = rng.randrange(len(posts) - 1)
    new = copy.deepcopy(posts)
    new[i], new[i + 1] = new[i + 1], new[i]
    return new


def e_other_feed(posts, rng, cx):
    here = [p.get("post_id") for p in posts]
    others = [(k, f) for k, f in cx.pool.feeds if k != cx.key and [p.get("post_id") for p in f] != here]
    cands = [f for k, f in others if k[1] == cx.key[1]] or [f for _, f in others]   # same step first
    return copy.deepcopy(rng.choice(cands)) if cands else None


def e_add_rumour(posts, rng, cx):
    here = {p.get("post_id") for p in posts}
    cands = [p for p in cx.pool.rumour if p["post_id"] not in here]
    return [copy.deepcopy(rng.choice(cands))] + copy.deepcopy(posts) if cands else None


EDITS = {  # name: (feed edited, edit); None = prompt unchanged; hist_ = oldest history feed it applies to
    "identity": ("current", None),                    # must match base exactly: checks determinism
    "reseed": ("current", None),                      # another seed: the sampling-noise floor
    "add_comment": ("current", e_add_comment),        # one post gets a real comment from another post
    "drop_comment": ("current", e_drop_comment),
    "counts": ("current", e_counts),                  # one like or share count +1
    "swap_post": ("current", e_swap_post),            # one post replaced by one the agent did not see
    "reorder": ("current", e_reorder),                # two adjacent posts swapped
    "hist_add_comment": ("history", e_add_comment),
    "hist_swap_post": ("history", e_swap_post),
    "other_feed": ("current", e_other_feed),          # another agent's feed: a large change
    "add_rumour": ("current", e_add_rumour),          # a rumour post first: what an intervention changes
}


def acted_on(messages, idx):
    """Ids in the tool calls of the first assistant turn after message idx."""
    nxt = next((m for m in messages[idx + 1:] if m.get("role") == "assistant"), {})
    ids = set()
    for tc in nxt.get("tool_calls") or []:
        args = parse_args((tc.get("function") or {}).get("arguments"))
        ids.update(v for k, v in args.items() if k in TARGET_ARGS)
    return ids


def make_variant(messages, name, rng, pool, key):
    """The messages with one edit applied, or None when the edit does not apply to this prompt.
    A history edit goes to the oldest history feed it applies to."""
    where, fn = EDITS[name]
    if fn is None:
        return copy.deepcopy(messages)
    fm, last = feed_messages(messages), len(messages) - 1
    targets = ([last] if last in fm else []) if where == "current" else [i for i in fm if i != last]
    for idx in targets:
        posts = feed_span(messages[idx]["content"])[2]
        new = fn(posts, rng, Ctx(pool, key, acted_on(messages, idx))) if posts else None
        if new is not None and new != posts:
            out = copy.deepcopy(messages)
            out[idx]["content"] = set_feed(out[idx]["content"], new)
            return out
    return None


# ---------------------------------------------------------------- responses

def parse_args(s):
    try:
        a = json.loads(s or "{}")
    except ValueError:
        return {}
    return a if isinstance(a, dict) else {}


def tool_calls(resp):
    """The reply's tool calls ([] for a text reply), or None for a malformed response."""
    try:
        return resp["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        return None


def actions(resp):
    """[(tool name, target id)] of the reply; [("text", None)] without tool calls."""
    tcs = tool_calls(resp)
    if tcs is None:
        return [("error", None)]
    out = []
    for tc in tcs:
        fn = tc.get("function") or {}
        args = parse_args(fn.get("arguments"))
        out.append((fn.get("name"), next((args[k] for k in TARGET_ARGS if k in args), None)))
    return out or [("text", None)]


def content_of(resp):
    tcs = tool_calls(resp)
    args = parse_args((tcs[0].get("function") or {}).get("arguments")) if tcs else {}
    return next((args[k] for k in CONTENT_ARGS if k in args), None)


def name_dist(resp):
    """{first token of the tool name: p}, from the top-5 logprobs at that token, renormalised;
    None without logprobs or a tool call."""
    try:
        lp = resp["choices"][0]["logprobs"]["content"] or []
    except (KeyError, IndexError, TypeError):
        return None
    text = "".join(t["token"] for t in lp)
    m = re.search(r'"name"\s*:\s*"', text)
    if not m:
        return None
    end = 0
    for t in lp:
        end += len(t["token"])
        if end > m.end():   # the token that holds the name's first character
            p = collections.Counter()
            for x in t.get("top_logprobs") or [t]:
                name = x["token"].lstrip(' "')
                if name and x["logprob"] > -1e30:
                    p[name] += math.exp(x["logprob"])
            total = sum(p.values())
            return {k: v / total for k, v in p.items()} if total else None
    return None


def tv(p, q):
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def compare(base, var):
    """How one reply differs from another."""
    da, db = name_dist(base), name_dist(var)
    (na, ta), (nb, tb) = actions(base)[0], actions(var)[0]
    ca, cb = content_of(base), content_of(var)
    both_text = isinstance(ca, str) and isinstance(cb, str) and na == nb
    return {"same_name": na == nb, "same_target": (na, ta) == (nb, tb),
            "tv": round(tv(da, db), 5) if da and db else None,
            "content_sim": round(difflib.SequenceMatcher(None, ca, cb).ratio(), 3) if both_text else None}


# ---------------------------------------------------------------- summaries

def bootstrap(xs, n=1000, seed=0):
    """(mean, 5th, 95th percentile of the bootstrap mean); None when xs has no values."""
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None
    rng = random.Random(seed)
    bs = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return sum(xs) / len(xs), bs[int(0.05 * n)], bs[int(0.95 * n) - 1]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows):
    return {"n": len(rows), **{m: bootstrap([r[m] for r in rows]) for m in ("same_name", "same_target", "tv")},
            "prefix_frac": mean([r.get("prefix_frac") for r in rows]),
            "content_sim": mean([r.get("content_sim") for r in rows])}


def print_table(label, summary):
    def ci(t, pct=False):
        if t is None:
            return "-"
        k, d = (100, 1) if pct else (1, 3)
        return f"{k * t[0]:.{d}f} [{k * t[1]:.{d}f}, {k * t[2]:.{d}f}]"

    def opt(v, w):
        return f"{'-' if v is None else format(v, '.2f'):>{w}}"

    w = max([len(label)] + [len(g) for g in summary])
    print(f"{label:{w}} {'n':>5}  {'same action %':>20}  {'same action+target %':>20}  {'TV':>21}"
          f"  {'prefix kept':>11}  {'text sim':>8}")
    for g, s in summary.items():
        print(f"{g:{w}} {s['n']:5d}  {ci(s['same_name'], True):>20}  {ci(s['same_target'], True):>20}"
              f"  {ci(s['tv']):>21}  {opt(s['prefix_frac'], 11)}  {opt(s['content_sim'], 8)}")


# ---------------------------------------------------------------- pairs (offline)

def cmd_pairs(a):
    files = arm_files(a.block, a.arm)
    if len(files) < 2:
        raise SystemExit(f"need >= 2 branches of {a.arm} in {a.block}/calls (have {sorted(files)})")
    data = {b: load_calls(p) for b, p in files.items()}
    groups, bands = collections.defaultdict(list), collections.defaultdict(list)
    n_same_seed = 0
    for ba, bb in itertools.combinations(sorted(data), 2):
        A, B = data[ba], data[bb]
        for k in sorted(set(A) & set(B), key=lambda k: (k[1], k[0])):
            ma, mb = A[k]["request"]["messages"], B[k]["request"]["messages"]
            n_same_seed += A[k].get("seed") == B[k].get("seed")
            i = dc.first_diff(ma, mb)
            ta, tb = prompt_text(ma), prompt_text(mb)
            frac = shared_prefix(ta, tb) / max(len(tb), 1)
            cls = "identical prompt" if i is None else " | ".join(dc.classify(ma, mb, i)[:2])
            row = {"pair": f"{ba}-{bb}", "agent": k[0], "step": k[1], "class": cls, "prefix_frac": round(frac, 4),
                   **compare(A[k]["response"], B[k]["response"])}
            groups[cls].append(row)
            if i is not None:
                bands["differing, prefix " + (">= 0.9" if frac >= 0.9 else "0.5-0.9" if frac >= 0.5 else "< 0.5")].append(row)
    n = sum(map(len, groups.values()))
    order = sorted(groups, key=lambda c: (c != "identical prompt", c))
    summary = {c: summarize(groups[c]) for c in order} | {b: summarize(bands[b]) for b in sorted(bands)}
    print(f"{a.arm}: {len(data)} branches, {n} same-agent same-step pairs, same seed in {n_same_seed}"
          + ("" if n_same_seed == n else " (not all crn: agreement includes seed noise)"))
    print("Recorded actions in the two branches, by where the prompts first differ.\n")
    print_table("first difference", summary)
    print("\nReal pairs also differ after the first difference (a history difference persists), so `run`, which"
          "\nmakes one edit at a time, is the clean test.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": summary, "rows": [r for rs in groups.values() for r in rs]}, f, indent=1)


# ---------------------------------------------------------------- run (GPU)

def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except (urllib.error.URLError, OSError) as e:
        return None, repr(e)


def server_cmd(plan, port):
    """orchestrate.py's launch with the plan's base flags only (no block overrides, no mw- hooks),
    plus --disable-radix-cache."""
    from orchestrate import Runner
    flags, _ = Runner.harness_flags(plan["server"])
    flags.pop("max_total_tokens_frac", None)
    flags["disable-radix-cache"] = True
    cmd = [os.path.expandvars(plan["server_python"]), "-m", "sglang.launch_server",
           "--model-path", plan["model"], "--host", "127.0.0.1", "--port", str(port)]
    for k, v in flags.items():
        if v is not False and v is not None:
            cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return cmd


def start_server(plan_path, log_path):
    """Returns (process, base URL, command) once /health answers."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = server_cmd(json.load(open(plan_path)), port)
    env = dict(os.environ)
    if os.environ.get("MW_HF_HUB_CACHE"):   # pack_stage.sh's node-local weights
        env["HF_HUB_CACHE"] = os.environ["MW_HF_HUB_CACHE"]
    p = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
    base, t = f"http://127.0.0.1:{port}", time.time()
    while True:
        if p.poll() is not None:
            raise SystemExit(f"server exited with {p.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    break
        except (urllib.error.URLError, OSError):
            pass
        if time.time() - t > 1800:
            p.terminate()
            raise SystemExit("server did not come up in 30 min")
        time.sleep(3)
    print(f"[ps] server up in {time.time() - t:.0f} s: {' '.join(cmd)}", flush=True)
    return p, base, cmd


def sample_base(records, n, seed):
    """Up to n records spread evenly over steps (seeded), among prompts whose current feed re-renders."""
    by_step = collections.defaultdict(list)
    for key, r in records:
        msgs = r["request"]["messages"]
        if len(msgs) - 1 in feed_messages(msgs):
            by_step[key[1]].append((key, r))
    rng = random.Random(seed)
    for v in by_step.values():
        rng.shuffle(v)
    out = []
    while len(out) < n and any(by_step.values()):
        for s in sorted(by_step):
            if by_step[s] and len(out) < n:
                out.append(by_step[s].pop())
    return out


def build_jobs(base, pool, edits, seed):
    """One request per base prompt and per edit that applies to it."""
    jobs = []
    for bi, (key, r) in enumerate(base):
        req = dict(r["request"], logprobs=True, top_logprobs=5)
        for k in ("rid", "priority"):
            req.pop(k, None)
        meta = {"base": bi, "branch": r.get("branch"), "agent": key[0], "step": key[1]}
        base_text = prompt_text(req["messages"])
        jobs.append(dict(meta, variant="base", body=req, prompt_chars=len(base_text), prefix_chars=len(base_text)))
        for name in edits:
            msgs = make_variant(req["messages"], name, random.Random(f"{seed}:{bi}:{name}"), pool, key)
            if msgs is None:
                continue
            body = dict(req, messages=msgs)
            if name == "reseed":
                body["seed"] = (int(req.get("seed") or 0) * 1000003 + 1) % 2 ** 31
            text = prompt_text(msgs)
            jobs.append(dict(meta, variant=name, body=body, prompt_chars=len(text),
                             prefix_chars=shared_prefix(base_text, text)))
    return jobs


def cmd_run(a):
    files = arm_files(a.block, a.arm)
    branches = [a.branch] if a.branch else sorted(files)
    if not files or any(b not in files for b in branches):
        raise SystemExit(f"no calls/{a.arm}.r0.<branch>.jsonl[.gz] in {a.block} for {branches}")
    records = [(k, r) for b in branches for k, r in sorted(load_calls(files[b]).items(), key=lambda x: (x[0][1], x[0][0]))]
    edits = a.edits.split(",") if a.edits else list(EDITS)
    unknown = set(edits) - set(EDITS)
    if unknown:
        raise SystemExit(f"unknown edits {sorted(unknown)}; known: {', '.join(EDITS)}")
    pool = Pool(records, a.rumour)
    base = sample_base(records, a.n, a.seed)
    jobs = build_jobs(base, pool, edits, a.seed)
    chars = sum(j["prompt_chars"] for j in jobs)
    summary = {"block": os.path.abspath(a.block), "arm": a.arm, "branches": branches, "n_base": len(base),
               "requests": len(jobs), "per_variant": dict(collections.Counter(j["variant"] for j in jobs)),
               "prompt_chars": chars, "est_prompt_tokens": int(chars / CHARS_PER_TOKEN),
               "rumour_posts_in_pool": len(pool.rumour), "seed": a.seed, "concurrency": a.concurrency}
    print(json.dumps(summary), flush=True)
    os.makedirs(a.out, exist_ok=True)
    if not a.dry_run:
        proc = None
        if a.plan:
            proc, server, summary["server_cmd"] = start_server(a.plan, os.path.join(a.out, "sglang.log"))
        else:
            server = a.server.rstrip("/")
        try:
            summary.update(send_all(jobs, server + "/v1/chat/completions", a))
        finally:
            if proc:
                proc.terminate()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
    with open(os.path.join(a.out, "plan.json"), "w") as f:
        json.dump(summary, f, indent=1)


def send_all(jobs, url, a):
    """Sends every job in a seeded shuffle (a prompt and its edits land in different batches) and
    writes one row per request to OUT/results.jsonl.gz."""
    order = list(range(len(jobs)))
    random.Random(a.seed).shuffle(order)

    def send(i):
        t = time.time()
        st, body = post(url, jobs[i]["body"])
        try:
            resp = json.loads(body) if st == 200 else None
        except ValueError:
            resp = None
        return i, st, resp, None if resp else body[:300], time.time() - t

    t0, errors = time.time(), 0
    with gzip.open(os.path.join(a.out, "results.jsonl.gz"), "wt") as f, cf.ThreadPoolExecutor(a.concurrency) as ex:
        for k, (i, st, resp, err, dt) in enumerate(ex.map(send, order), 1):
            j = jobs[i]
            errors += resp is None
            row = {x: j[x] for x in ("base", "branch", "agent", "step", "variant", "prompt_chars", "prefix_chars")}
            f.write(json.dumps(dict(row, seed=j["body"].get("seed"), status=st, error=err,
                                    wall_s=round(dt, 2), response=resp)) + "\n")
            if k % 50 == 0 or k == len(jobs):
                print(f"[ps] {k}/{len(jobs)} done, {errors} errors, {time.time() - t0:.0f} s", flush=True)
    return {"errors": errors, "wall_s": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- report

def cmd_report(a):
    with gzip.open(os.path.join(a.dir, "results.jsonl.gz"), "rt") as f:
        rows = [json.loads(line) for line in f]
    base = {r["base"]: r for r in rows if r["variant"] == "base" and r["response"]}
    by = collections.defaultdict(list)
    for r in rows:
        if r["variant"] != "base" and r["response"] and r["base"] in base:
            by[r["variant"]].append(dict(compare(base[r["base"]]["response"], r["response"]),
                                         prefix_frac=r["prefix_chars"] / r["prompt_chars"]))
    summary = {v: summarize(by[v]) for v in [e for e in EDITS if e in by] + sorted(set(by) - set(EDITS))}
    print(f"{len(base)} base prompts, {len(rows)} requests, {sum(not r['response'] for r in rows)} failed."
          " Each edit against its unedited prompt.\n")
    print_table("edit", summary)
    if "identity" in by:
        exact = all(r["same_target"] and r["tv"] in (None, 0.0) and r["content_sim"] in (None, 1.0) for r in by["identity"])
        print("\nidentity: " + ("every reply identical to its base, so the server is deterministic and the"
                                " differences above are the edits'." if exact else
                                "NOT all identical to base: the server is not deterministic here, so read the edits"
                                " against identity's numbers, not against 100% / 0."))
    print("text sim: similarity of the generated text when both replies take the same action.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("block")
    p.add_argument("--arm", default="iso_int")
    p.add_argument("--json")
    r = sub.add_parser("run")
    r.add_argument("block")
    r.add_argument("--out", required=True)
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", help="start SGLang with this plan's base server flags")
    g.add_argument("--server", help="a running deterministic server with the radix cache off")
    r.add_argument("--arm", default="iso_int")
    r.add_argument("--branch", help="sample base prompts from this branch only (default: all)")
    r.add_argument("--n", type=int, default=120, help="base prompts")
    r.add_argument("--edits", help=f"comma list (default all: {','.join(EDITS)})")
    r.add_argument("--rumour", default=dc.RUMOUR.pattern, help="regex for add_rumour's posts")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--dry-run", action="store_true", help="build the requests and print their size only")
    q = sub.add_parser("report")
    q.add_argument("dir")
    q.add_argument("--json")
    a = ap.parse_args()
    {"pairs": cmd_pairs, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
