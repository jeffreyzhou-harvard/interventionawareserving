"""Do agents act the same when their prompt changes slightly? (Michelle, 2026-11-24.)

Cross-branch reuse now needs byte-identical prompt prefixes, so one extra comment on one post
ends the reusable prefix for the rest of the prompt (divergence_cause.py: by step 10 nearly every
active agent's prompt differs in every pair). If the agent's action barely depends on such a
difference, reuse could tolerate it. This measures how much the action depends on it.

  pairs   no GPU. Real cross-branch pairs from a block's recorded calls: the same agent at the same
          step in two branches (crn: same sampling seed), grouped by where the prompts first differ
          (divergence_cause.py's classes) and by how much prefix they share. Compares the recorded
          actions and the recorded action-name distributions.
  run     GPU. Controlled single edits of recorded prompts, each sent with the recorded seed to a
          deterministic server with the radix cache off (every request computed cold, so the
          cached-prefix-length defect in README X1.3 cannot enter). Edits, on the current feed
          (last user message) unless marked hist_ (the oldest feed in the agent's history):
            identity          unchanged; must match base exactly (checks determinism)
            reseed            unchanged prompt, another seed: the sampling-noise floor
            add_comment       one more comment on one post (a real comment from another post)
            drop_comment      one comment removed
            counts            one post's like/share count +1
            swap_post         one post replaced by a post this agent did not see
            reorder           two adjacent posts swapped
            hist_add_comment  add_comment in the oldest feed of the history
            hist_swap_post    swap_post in the oldest feed of the history
            other_feed        the current feed replaced by another agent's (large change)
            add_rumour        a rumour post (--rumour regex) put first in the feed (the kind of
                              difference an intervention makes; approximate reuse must not erase it)
          Writes OUT/results.jsonl.gz, one row per request.
  report  Per edit, against the unedited prompt: same action name, same name+target, total
          variation distance between the action-name distributions (top-5 logprobs at the token
          that starts the tool name; the main measure, since it does not depend on one sample),
          and the share of the prompt exact-prefix reuse keeps (shared prefix / prompt chars).
          90% bootstrap intervals over base prompts.

Reading it: an edit is a candidate for approximate reuse when its TV and action agreement are
close to identity's (0 and 100%) and far from other_feed's, while exact reuse keeps little of
the prompt (low prefix share), i.e. hist_ edits matter most for reuse share.

Usage:
  python prompt_sensitivity.py pairs BLOCK [--arm iso_int] [--json OUT]
  python prompt_sensitivity.py run BLOCK --out DIR (--plan PLAN.json | --server URL)
         [--arm iso_int] [--branch B] [--n 120] [--concurrency 8] [--seed 0] [--dry-run]
  python prompt_sensitivity.py report DIR [--json OUT]
BLOCK holds calls/<arm>.r0.<branch>.jsonl[.gz] (proxy records). --plan starts SGLang with the
plan's base server flags plus --disable-radix-cache and stops it at the end.
"""
import argparse
import collections
import concurrent.futures as cf
import copy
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
DROP = ("rid", "priority")
TARGET_ARGS = ("post_id", "comment_id", "followee_id", "user_id", "group_id")
CONTENT_ARGS = ("content", "quote_content", "message")


# ---------------------------------------------------------------- records

def load_calls(path):
    """(agent, step) -> the record of the agent's first call at that step."""
    op = gzip.open if path.endswith(".gz") else open
    out = {}
    with op(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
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


# ---------------------------------------------------------------- feeds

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
    return json.dumps(posts, indent=4)   # OASIS: posts_env_template with json.dumps(posts, indent=4)


def set_feed(text, posts):
    s, e, _ = feed_span(text)
    return text[:s] + render_posts(posts) + text[e:]


def feed_messages(messages):
    """Indices of user messages whose feed re-renders byte for byte (others are never edited)."""
    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            continue
        sp = feed_span(m.get("content"))
        if sp and render_posts(sp[2]) == m["content"][sp[0]:sp[1]]:
            out.append(i)
    return out


class Pool:
    """Posts, comments and feeds seen in the sampled prompts, to draw realistic edits from."""

    def __init__(self, records, rumour):
        self.posts, self.comments, self.feeds, self.rumour = {}, {}, [], []
        rx = re.compile(rumour, re.I) if rumour else None
        for key, r in records:
            msgs = r["request"]["messages"]
            for i in feed_messages(msgs):
                posts = feed_span(msgs[i]["content"])[2]
                if i == len(msgs) - 1:
                    self.feeds.append((key, posts))
                for p in posts:
                    if not isinstance(p, dict) or "post_id" not in p:
                        continue
                    self.posts[p["post_id"]] = p
                    for c in p.get("comments") or []:
                        if isinstance(c, dict) and "comment_id" in c:
                            self.comments[c["comment_id"]] = c
        if rx:
            self.rumour = [p for pid, p in sorted(self.posts.items(), key=lambda x: str(x[0]))
                           if rx.search(str(p.get("content", "")))]
        ids = [c for c in self.comments if isinstance(c, int)]
        self._next_id = (max(ids) if ids else 0) + 1000

    def new_comment_id(self):
        self._next_id += 1
        return self._next_id


def _ids(posts):
    return {p.get("post_id") for p in posts if isinstance(p, dict)}


def e_add_comment(posts, rng, pool, key):
    if not posts:
        return None
    t = rng.randrange(len(posts))
    seen = {c.get("comment_id") for p in posts for c in p.get("comments") or []}
    cands = [c for cid, c in sorted(pool.comments.items(), key=lambda x: str(x[0]))
             if c.get("post_id") != posts[t].get("post_id") and cid not in seen and c.get("content")]
    if not cands:
        return None
    c = dict(rng.choice(cands))
    c["post_id"], c["comment_id"] = posts[t]["post_id"], pool.new_comment_id()
    new = copy.deepcopy(posts)
    new[t]["comments"] = list(new[t].get("comments") or []) + [c]
    return new


def e_drop_comment(posts, rng, pool, key):
    have = [i for i, p in enumerate(posts) if p.get("comments")]
    if not have:
        return None
    t = rng.choice(have)
    new = copy.deepcopy(posts)
    del new[t]["comments"][rng.randrange(len(new[t]["comments"]))]
    return new


def e_counts(posts, rng, pool, key):
    have = [(i, f) for i, p in enumerate(posts) for f in ("num_likes", "num_shares")
            if isinstance(p.get(f), int)]
    if not have:
        return None
    i, f = rng.choice(have)
    new = copy.deepcopy(posts)
    new[i][f] += 1
    return new


def e_swap_post(posts, rng, pool, key):
    if not posts:
        return None
    here = _ids(posts)
    cands = [p for pid, p in sorted(pool.posts.items(), key=lambda x: str(x[0])) if pid not in here]
    if not cands:
        return None
    new = copy.deepcopy(posts)
    new[rng.randrange(len(posts))] = copy.deepcopy(rng.choice(cands))
    return new


def e_reorder(posts, rng, pool, key):
    if len(posts) < 2:
        return None
    i = rng.randrange(len(posts) - 1)
    new = copy.deepcopy(posts)
    new[i], new[i + 1] = new[i + 1], new[i]
    return new


def e_other_feed(posts, rng, pool, key):
    here = [p.get("post_id") for p in posts]
    same_step = [f for k, f in pool.feeds if k != key and k[1] == key[1] and [p.get("post_id") for p in f] != here]
    cands = same_step or [f for k, f in pool.feeds if k != key and [p.get("post_id") for p in f] != here]
    return copy.deepcopy(rng.choice(cands)) if cands else None


def e_add_rumour(posts, rng, pool, key):
    here = _ids(posts)
    cands = [p for p in pool.rumour if p.get("post_id") not in here]
    return [copy.deepcopy(rng.choice(cands))] + copy.deepcopy(posts) if cands else None


EDITS = {  # name -> (which feed, edit); None = prompt unchanged
    "identity": ("current", None), "reseed": ("current", None),
    "add_comment": ("current", e_add_comment), "drop_comment": ("current", e_drop_comment),
    "counts": ("current", e_counts), "swap_post": ("current", e_swap_post),
    "reorder": ("current", e_reorder),
    "hist_add_comment": ("history", e_add_comment), "hist_swap_post": ("history", e_swap_post),
    "other_feed": ("current", e_other_feed), "add_rumour": ("current", e_add_rumour),
}


def make_variant(messages, name, rng, pool, key):
    """Edited messages, or None when the edit does not apply to this prompt."""
    where, fn = EDITS[name]
    if fn is None:
        return copy.deepcopy(messages)
    fm = feed_messages(messages)
    last = len(messages) - 1
    if where == "current":
        idx = last if last in fm else None
    else:
        hist = [i for i in fm if i != last]
        idx = hist[0] if hist else None
    if idx is None:
        return None
    posts = feed_span(messages[idx]["content"])[2]
    new_posts = fn(posts, rng, pool, key)
    if new_posts is None or new_posts == posts:
        return None
    out = copy.deepcopy(messages)
    out[idx]["content"] = set_feed(out[idx]["content"], new_posts)
    return out


# ---------------------------------------------------------------- responses

def actions(resp):
    """[(tool name, target id)] of the reply's tool calls; [("text", None)] when it has none."""
    try:
        msg = resp["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return [("error", None)]
    out = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        tgt = next((args[k] for k in TARGET_ARGS if isinstance(args, dict) and k in args), None)
        out.append((fn.get("name"), tgt))
    return out or [("text", None)]


def content_of(resp):
    try:
        tc = resp["choices"][0]["message"]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"] or "{}")
        return next((args[k] for k in CONTENT_ARGS if k in args), None)
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def name_dist(resp):
    """Distribution over the first token of the tool name, from the top-5 logprobs at that token:
    ({token: p} renormalised over the listed tokens, listed mass, sampled token), or None."""
    try:
        lp = resp["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError):
        return None
    if not lp:
        return None
    text, starts = "", []
    for t in lp:
        starts.append(len(text))
        text += t["token"]
    m = re.search(r'"name"\s*:\s*"', text)
    if not m:
        return None
    for k, t in enumerate(lp):
        if starts[k] + len(t["token"]) > m.end():
            tops = t.get("top_logprobs") or [{"token": t["token"], "logprob": t["logprob"]}]
            p = collections.Counter()
            for x in tops:
                name = x["token"].lstrip(' "')
                if name and x["logprob"] > -1e30:
                    p[name] += math.exp(x["logprob"])
            mass = sum(p.values())
            if not mass:
                return None
            return {n: v / mass for n, v in p.items()}, mass, t["token"].lstrip(' "')
    return None


def tv(p, q):
    if p is None or q is None:
        return None
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def prompt_text(messages):
    return "\n".join(dc.msg_text(m) for m in messages)


def shared_prefix(a, b):
    return len(os.path.commonprefix([a, b]))


def compare(base, var):
    """Measures of one response against another (both as returned by the server)."""
    da, db = name_dist(base), name_dist(var)
    aa, ab = actions(base), actions(var)
    ca, cb = content_of(base), content_of(var)
    sim = None
    if isinstance(ca, str) and isinstance(cb, str) and aa[0][0] == ab[0][0]:
        import difflib
        sim = round(difflib.SequenceMatcher(None, ca, cb).ratio(), 3)
    return {"same_name": aa[0][0] == ab[0][0],
            "same_target": aa[0] == ab[0],
            "same_all": aa == ab,
            "tv": None if da is None or db is None else round(tv(da[0], db[0]), 5),
            "content_sim": sim}


# ---------------------------------------------------------------- stats

def bootstrap(xs, f=lambda v: sum(v) / len(v), n=1000, seed=0):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    rng = random.Random(seed)
    est = f(xs)
    if len(xs) < 2:
        return est, est, est
    bs = sorted(f([rng.choice(xs) for _ in xs]) for _ in range(n))
    return est, bs[int(0.05 * n)], bs[int(0.95 * n) - 1]


def fmt_ci(t, pct=False, d=3):
    est, lo, hi = t
    if est is None:
        return "-"
    if pct:
        return f"{100 * est:5.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]"
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ---------------------------------------------------------------- pairs (offline)

def cmd_pairs(a):
    files = arm_files(a.block, a.arm)
    if len(files) < 2:
        raise SystemExit(f"need >= 2 branches of {a.arm} in {a.block}/calls (have {sorted(files)})")
    data = {b: load_calls(p) for b, p in files.items()}
    groups = collections.defaultdict(list)
    seeds_equal = collections.Counter()
    for ba, bb in itertools.combinations(sorted(data), 2):
        A, B = data[ba], data[bb]
        for k in sorted(set(A) & set(B), key=lambda k: (k[1], k[0])):
            ra, rb = A[k], B[k]
            ma, mb = ra["request"]["messages"], rb["request"]["messages"]
            seeds_equal[ra.get("seed") == rb.get("seed")] += 1
            i = dc.first_diff(ma, mb)
            ta, tb = prompt_text(ma), prompt_text(mb)
            frac = shared_prefix(ta, tb) / max(len(tb), 1)
            if i is None:
                cls = "identical prompt"
            else:
                where, kind, _ = dc.classify(ma, mb, i)
                cls = f"{where} | {kind}"
            row = {"pair": f"{ba}-{bb}", "agent": k[0], "step": k[1], "class": cls,
                   "prefix_frac": round(frac, 4), **compare(ra["response"], rb["response"])}
            groups[cls].append(row)
            if i is not None:
                band = ("prefix >= 0.9" if frac >= 0.9 else "prefix 0.5-0.9" if frac >= 0.5
                        else "prefix < 0.5")
                groups["by prefix: " + band].append(row)
    n_all = sum(seeds_equal.values())
    print(f"{a.arm}: {len(data)} branches, {n_all} same-agent same-step pairs; "
          f"same seed in {seeds_equal[True]} ({'crn' if seeds_equal[True] == n_all else 'NOT all crn: agreement mixes in seed noise'})")
    print("Recorded actions of the same agent at the same step in two branches, by where the prompts first differ.")
    print("TV = total variation between the action-name distributions (0 = same, 1 = disjoint).\n")
    hdr = f"{'class':58} {'n':>5}  {'same action':>23}  {'same action+target':>23}  {'TV':>21}  {'prefix kept':>11}"
    print(hdr)
    out = {}
    order = ["identical prompt"] + sorted(c for c in groups if c != "identical prompt" and not c.startswith("by "))
    order += sorted(c for c in groups if c.startswith("by "))
    for c in order:
        rows = groups.get(c)
        if not rows:
            continue
        s = {"n": len(rows),
             "same_name": bootstrap([float(r["same_name"]) for r in rows]),
             "same_target": bootstrap([float(r["same_target"]) for r in rows]),
             "tv": bootstrap([r["tv"] for r in rows]),
             "prefix_frac": sum(r["prefix_frac"] for r in rows) / len(rows)}
        out[c] = s
        print(f"{c[:58]:58} {s['n']:5d}  {fmt_ci(s['same_name'], True):>23}  {fmt_ci(s['same_target'], True):>23}"
              f"  {fmt_ci(s['tv']):>21}  {s['prefix_frac']:11.2f}")
    print("\nCaveat: real pairs differ in more than the first difference (an agent's history differs at every later step),"
          "\nso this bounds what approximate reuse would change; `run` isolates single edits.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": out, "rows": [r for c in groups if not c.startswith("by ") for r in groups[c]]},
                      f, indent=1, default=str)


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


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def server_cmd(plan, port):
    """The plan's base server flags (orchestrate.py's launch without block overrides or mw- hooks),
    with the radix cache off."""
    flags = {k: v for k, v in plan["server"].items() if not k.startswith("mw-") and k != "max_total_tokens_frac"}
    flags["disable-radix-cache"] = True
    cmd = [os.path.expandvars(plan["server_python"]), "-m", "sglang.launch_server",
           "--model-path", plan["model"], "--host", "127.0.0.1", "--port", str(port)]
    for k, v in flags.items():
        if v is False or v is None:
            continue
        cmd += [f"--{k}"] if v is True else [f"--{k}", str(v)]
    return cmd


def start_server(plan_path, log_path):
    """SGLang with the plan's base server flags (no hierarchical cache, no harness hooks) and the
    radix cache off. Returns (process, base URL)."""
    port = free_port()
    cmd = server_cmd(json.load(open(plan_path)), port)
    env = dict(os.environ)
    if os.environ.get("MW_HF_HUB_CACHE"):
        env["HF_HUB_CACHE"] = os.environ["MW_HF_HUB_CACHE"]
    log = open(log_path, "w")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    t = time.time()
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
    """Up to n records spread evenly over steps (seeded); only prompts whose current feed re-renders."""
    by_step = collections.defaultdict(list)
    for key, r in records:
        msgs = r["request"]["messages"]
        if len(msgs) - 1 in feed_messages(msgs):
            by_step[key[1]].append((key, r))
    rng = random.Random(seed)
    for v in by_step.values():
        rng.shuffle(v)
    out, steps = [], sorted(by_step)
    while len(out) < n and any(by_step[s] for s in steps):
        for s in steps:
            if by_step[s] and len(out) < n:
                out.append(by_step[s].pop())
    return out


def build_jobs(base, pool, edits, seed):
    jobs = []
    for bi, (key, r) in enumerate(base):
        req = {k: v for k, v in r["request"].items() if k not in DROP}
        req["logprobs"], req["top_logprobs"] = True, 5
        meta = {"base": bi, "branch": r.get("branch"), "agent": key[0], "step": key[1]}
        base_text = prompt_text(req["messages"])
        jobs.append(dict(meta, variant="base", body=req, prompt_chars=len(base_text), prefix_chars=len(base_text)))
        for name in edits:
            rng = random.Random(f"{seed}:{bi}:{name}")
            msgs = make_variant(req["messages"], name, rng, pool, key)
            if msgs is None:
                continue
            body = dict(req, messages=msgs)
            if name == "reseed":
                body["seed"] = (int(req.get("seed") or 0) * 1000003 + 1) % (2 ** 31)
            text = prompt_text(msgs)
            jobs.append(dict(meta, variant=name, body=body, prompt_chars=len(text),
                             prefix_chars=shared_prefix(base_text, text)))
    return jobs


def cmd_run(a):
    files = arm_files(a.block, a.arm)
    if not files:
        raise SystemExit(f"no calls/{a.arm}.r0.*.jsonl[.gz] in {a.block}")
    branches = [a.branch] if a.branch else sorted(files)
    records = []
    for b in branches:
        records += [(k, r) for k, r in sorted(load_calls(files[b]).items(), key=lambda x: (x[0][1], x[0][0]))]
    pool = Pool(records, a.rumour)
    base = sample_base(records, a.n, a.seed)
    edits = a.edits.split(",") if a.edits else list(EDITS)
    jobs = build_jobs(base, pool, edits, a.seed)
    os.makedirs(a.out, exist_ok=True)
    per = collections.Counter(j["variant"] for j in jobs)
    chars = sum(len(json.dumps(j["body"]["messages"])) for j in jobs)
    summary = {"block": os.path.abspath(a.block), "arm": a.arm, "branches": branches, "n_base": len(base),
               "requests": len(jobs), "per_variant": dict(per), "prompt_chars": chars,
               "est_prompt_tokens": int(chars / 3.6), "rumour_posts_in_pool": len(pool.rumour),
               "seed": a.seed, "concurrency": a.concurrency}
    print(json.dumps(summary), flush=True)
    if a.dry_run:
        with open(os.path.join(a.out, "plan.json"), "w") as f:
            json.dump(summary, f, indent=1)
        return
    proc = None
    if a.plan:
        proc, server, cmd = start_server(a.plan, os.path.join(a.out, "sglang.log"))
        summary["server_cmd"] = cmd
    else:
        server = a.server.rstrip("/")
    url = server + "/v1/chat/completions"
    order = list(range(len(jobs)))
    random.Random(a.seed).shuffle(order)   # base and its variants land in different batches

    def send(i):
        j = jobs[i]
        t = time.time()
        st, body = post(url, j["body"])
        try:
            resp = json.loads(body) if st == 200 else None
        except ValueError:
            resp = None
        return i, st, resp, None if resp else body[:300], time.time() - t

    t0 = time.time()
    n_err = 0
    try:
        with gzip.open(os.path.join(a.out, "results.jsonl.gz"), "wt") as f, \
                cf.ThreadPoolExecutor(a.concurrency) as ex:
            for k, (i, st, resp, err, dt) in enumerate(ex.map(send, order)):
                j = jobs[i]
                n_err += resp is None
                f.write(json.dumps({**{x: j[x] for x in ("base", "branch", "agent", "step", "variant")},
                                    "seed": j["body"].get("seed"), "status": st, "error": err,
                                    "wall_s": round(dt, 2), "prompt_chars": j.get("prompt_chars"),
                                    "prefix_chars": j.get("prefix_chars"), "response": resp}) + "\n")
                if (k + 1) % 50 == 0:
                    print(f"[ps] {k + 1}/{len(jobs)} done, {n_err} errors, {time.time() - t0:.0f} s", flush=True)
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                proc.kill()
    summary.update(errors=n_err, wall_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "plan.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"[ps] {len(jobs)} requests, {n_err} errors, {time.time() - t0:.0f} s -> {a.out}/results.jsonl.gz")


# ---------------------------------------------------------------- report

def cmd_report(a):
    rows = [json.loads(line) for line in gzip.open(os.path.join(a.dir, "results.jsonl.gz"), "rt")]
    base = {r["base"]: r for r in rows if r["variant"] == "base" and r["response"]}
    by = collections.defaultdict(list)
    for r in rows:
        if r["variant"] == "base" or not r["response"] or r["base"] not in base:
            continue
        b = base[r["base"]]
        by[r["variant"]].append({**compare(b["response"], r["response"]),
                                 "prefix_frac": (r["prefix_chars"] / r["prompt_chars"]) if r.get("prompt_chars") else None})
    errors = sum(1 for r in rows if not r["response"])
    print(f"{len(base)} base prompts, {len(rows)} requests, {errors} failed. Each edit against its unedited prompt;")
    print("90% bootstrap intervals over base prompts. TV = total variation between action-name distributions.\n")
    print(f"{'edit':17} {'n':>4}  {'same action':>23}  {'same action+target':>23}  {'TV':>21}  {'prefix kept':>11}  {'text sim':>8}")
    out = {}
    for v in [e for e in EDITS if e in by] + sorted(set(by) - set(EDITS)):
        rs = by[v]
        sims = [r["content_sim"] for r in rs if r["content_sim"] is not None]
        pf = [r["prefix_frac"] for r in rs if r["prefix_frac"] is not None]
        s = {"n": len(rs), "same_name": bootstrap([float(r["same_name"]) for r in rs]),
             "same_target": bootstrap([float(r["same_target"]) for r in rs]),
             "tv": bootstrap([r["tv"] for r in rs]),
             "prefix_frac": sum(pf) / len(pf) if pf else None,
             "content_sim": sum(sims) / len(sims) if sims else None}
        out[v] = s
        print(f"{v:17} {s['n']:4d}  {fmt_ci(s['same_name'], True):>23}  {fmt_ci(s['same_target'], True):>23}"
              f"  {fmt_ci(s['tv']):>21}  {'-' if s['prefix_frac'] is None else format(s['prefix_frac'], '11.2f'):>11}"
              f"  {'-' if s['content_sim'] is None else format(s['content_sim'], '8.2f'):>8}")
    if "identity" in by:
        exact = all(r["same_all"] and (r["tv"] in (None, 0.0)) for r in by["identity"])
        print("\nidentity: " + ("every reply identical to its base: the server is deterministic, differences above are the edits'."
                                if exact else "NOT all identical to base: the server is not deterministic here; read the "
                                "edits against identity's numbers, not against 100% / 0."))
    print("text sim: similarity of the generated comment/post text when both replies use the same action.")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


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
    g.add_argument("--server", help="use a running deterministic server (radix cache off)")
    r.add_argument("--arm", default="iso_int")
    r.add_argument("--branch", help="sample base prompts from this branch only (default: all)")
    r.add_argument("--n", type=int, default=120, help="base prompts")
    r.add_argument("--edits", help=f"comma list (default all: {','.join(EDITS)})")
    r.add_argument("--rumour", default=dc.RUMOUR.pattern, help="regex for add_rumour's post")
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--dry-run", action="store_true", help="build the requests, print their size, send nothing")
    q = sub.add_parser("report")
    q.add_argument("dir")
    q.add_argument("--json")
    a = ap.parse_args()
    {"pairs": cmd_pairs, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
