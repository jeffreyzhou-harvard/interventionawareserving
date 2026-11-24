"""prompt_sensitivity.py: feed parsing and re-rendering, the edits, action and action-name
distribution parsing, and pairs/run/report end to end against a fake server. CPU only."""
import gzip
import hashlib
import importlib.util
import json
import math
import random
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tests.conftest import ROOT

H = ROOT / "bench" / "oasis_steptime"
sys.path.insert(0, str(H))
spec = importlib.util.spec_from_file_location("prompt_sensitivity", H / "prompt_sensitivity.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)

PREFIX = "Please perform social media actions ... After refreshing, you see some posts "
SUFFIX = "\npick one you want to perform action that best reflects your current inclination"


def post(pid, content, comments=(), likes=0):
    return {"post_id": pid, "user_id": pid % 7, "content": content, "created_at": 1, "num_likes": likes,
            "num_dislikes": 0, "num_shares": 0, "num_reports": 0,
            "comments": [{"comment_id": c, "post_id": pid, "user_id": 3, "content": f"comment {c} on {pid}",
                          "created_at": 2, "num_likes": 0, "num_dislikes": 0} for c in comments]}


def feed(posts):
    return PREFIX + json.dumps(posts, indent=4) + SUFFIX


def messages(hist_posts, cur_posts):
    return [{"role": "system", "content": "You're a Twitter user."},
            {"role": "user", "content": feed(hist_posts)},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_x", "type": "function", "function": {"name": "like_post", "arguments": '{"post_id": 1}'}}]},
            {"role": "tool", "content": "{'success': True}"},
            {"role": "user", "content": feed(cur_posts)}]


def response(name, target, dist):
    """A chat completion with one tool call and logprobs tokenised the way Qwen3 + qwen25 parser
    returns them: ... '"', <first token of the name>, <rest of the name>, ..."""
    first, rest = name.split("_", 1) if "_" in name else (name, "")
    toks = ["<tool_call>", "\n", '{"', "name", '":', ' "', first, ("_" + rest) if rest else "", '",', ' "arguments', '":']
    toks = [t for t in toks if t]
    lp = []
    for t in toks:
        tops = [{"token": t, "logprob": 0.0}]
        if t == first:
            tops = [{"token": k, "logprob": math.log(v)} for k, v in dist.items()]
        lp.append({"token": t, "logprob": 0.0, "top_logprobs": tops})
    args = json.dumps({"post_id": target, "content": f"text about {target}"})
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "index": 0, "type": "function", "function": {"name": name, "arguments": args}}]},
        "logprobs": {"content": lp}}]}


# ---------------------------------------------------------------- feeds and edits

def test_feed_roundtrip_and_set_feed():
    posts = [post(1, "hello \U0001F331", [10, 11]), post(2, "second")]
    text = feed(posts)
    s, e, got = ps.feed_span(text)
    assert got == posts and ps.render_posts(got) == text[s:e]
    new = ps.set_feed(text, posts[::-1])
    assert ps.feed_span(new)[2] == posts[::-1] and new.startswith(PREFIX) and new.endswith(SUFFIX)
    assert ps.feed_span("After refreshing, there are no existing posts.") is None


def test_feed_messages_skips_feeds_that_do_not_rerender():
    m = messages([post(1, "a")], [post(2, "b")])
    assert ps.feed_messages(m) == [1, 4]
    m[1]["content"] = PREFIX + json.dumps([post(1, "a")]) + SUFFIX   # not indent=4: editing it would reformat it
    assert ps.feed_messages(m) == [4]


def _pool():
    # agent 0 liked post 1 after its history feed, so edits must leave post 1 there
    recs = [((0, 5), {"request": {"messages": messages([post(1, "a", [10]), post(7, "g", [70])],
                                                       [post(2, "b", [20, 21]), post(3, "c")])}}),
            ((1, 5), {"request": {"messages": messages([post(1, "a", [10])], [post(4, "water is contaminated", [30])])}}),
            ((2, 6), {"request": {"messages": messages([post(5, "e")], [post(6, "f", [60])])}})]
    return recs, ps.Pool(recs, ps.dc.RUMOUR.pattern)


@pytest.mark.parametrize("name", [n for n in ps.EDITS])
def test_each_edit_changes_only_its_feed(name):
    recs, pool = _pool()
    key, r = recs[0]
    msgs = r["request"]["messages"]
    out = ps.make_variant(msgs, name, random.Random(1), pool, key)
    assert out is not None
    if name in ("identity", "reseed"):
        assert out == msgs
        return
    changed = [i for i, (x, y) in enumerate(zip(msgs, out)) if x != y]
    assert changed == ([1] if name.startswith("hist_") else [4])
    before, after = ps.feed_span(msgs[changed[0]]["content"])[2], ps.feed_span(out[changed[0]]["content"])[2]
    nc = lambda ps_: sum(len(p.get("comments") or []) for p in ps_)  # noqa: E731
    ids = lambda ps_: [p["post_id"] for p in ps_]  # noqa: E731
    if name.endswith("add_comment"):
        assert nc(after) == nc(before) + 1 and ids(after) == ids(before)
        new = [c for p in after for c in p["comments"] if c not in [d for q in before for d in q["comments"]]]
        assert len(new) == 1 and new[0]["post_id"] in ids(before)
        assert new[0]["comment_id"] not in {c["comment_id"] for c in pool.comments}
    elif name == "drop_comment":
        assert nc(after) == nc(before) - 1
    elif name == "counts":
        assert ids(after) == ids(before) and sum(p["num_likes"] + p["num_shares"] for p in after) == \
            sum(p["num_likes"] + p["num_shares"] for p in before) + 1
    elif name.endswith("swap_post"):
        assert len(after) == len(before) and len(set(ids(after)) - set(ids(before))) == 1
        if name.startswith("hist_"):
            assert 1 in ids(after)   # the post the agent acted on stays
    elif name == "reorder":
        assert sorted(ids(after)) == sorted(ids(before)) and ids(after) != ids(before)
    elif name == "other_feed":
        assert ids(after) == [4]   # same step's other agent
    elif name == "add_rumour":
        assert ids(after) == [4] + ids(before)


def test_edits_that_cannot_apply_return_none():
    _, pool = _pool()
    m = messages([post(1, "a")], [post(2, "b")])
    assert ps.make_variant(m, "drop_comment", random.Random(0), pool, (9, 9)) is None   # no comments
    one = [m[0], m[-1]]
    assert ps.make_variant(one, "hist_add_comment", random.Random(0), pool, (9, 9)) is None   # no history feed
    assert ps.make_variant(one, "reorder", random.Random(0), pool, (9, 9)) is None   # one post
    assert ps.make_variant(m, "hist_swap_post", random.Random(0), pool, (9, 9)) is None   # only the acted-on post


def test_history_edit_falls_back_to_the_next_history_feed():
    _, pool = _pool()
    m = messages([post(1, "a")], [post(2, "b")])     # oldest feed: only post 1, which the agent liked
    m[4:4] = [{"role": "user", "content": feed([post(8, "h"), post(9, "i")])},
              {"role": "assistant", "content": "", "tool_calls": [
                  {"id": "y", "type": "function", "function": {"name": "do_nothing", "arguments": "{}"}}]},
              {"role": "tool", "content": "{'success': True}"}]
    out = ps.make_variant(m, "hist_swap_post", random.Random(0), pool, (9, 9))
    assert [i for i, (x, y) in enumerate(zip(m, out)) if x != y] == [4]


# ---------------------------------------------------------------- responses

def test_actions_name_dist_and_tv():
    r = response("create_comment", 7, {"create": 0.6, "quote": 0.3, "like": 0.1})
    assert ps.actions(r) == [("create_comment", 7)]
    d = ps.name_dist(r)
    assert d == pytest.approx({"create": 0.6, "quote": 0.3, "like": 0.1})
    q = ps.name_dist(response("like_post", 7, {"like": 0.7, "create": 0.3}))
    assert ps.tv(d, d) == 0 and ps.tv(d, q) == pytest.approx(0.5 * (0.3 + 0.3 + 0.6))
    text = {"choices": [{"message": {"role": "assistant", "content": "hi"}, "logprobs": None}]}
    assert ps.actions(text) == [("text", None)] and ps.name_dist(text) is None
    c = ps.compare(r, response("create_comment", 8, {"create": 0.6, "quote": 0.4}))
    assert c["same_name"] and not c["same_target"] and c["tv"] == pytest.approx(0.1)


def test_bootstrap_interval_contains_estimate():
    est, lo, hi = ps.bootstrap([1.0] * 8 + [0.0] * 2)
    assert est == 0.8 and lo <= est <= hi
    assert ps.bootstrap([None, None]) is None


# ---------------------------------------------------------------- end to end

def fake_reply(body):
    """Deterministic in (prompt, seed): the action depends on the current feed's first post and on
    whether a post mentions water; the name distribution shifts with the number of comments."""
    msgs = body["messages"]
    posts = ps.feed_span(msgs[-1]["content"])[2]
    water = any("water" in p["content"] for p in posts)
    n_comments = sum(len(p.get("comments") or []) for p in posts)
    h = int(hashlib.sha256(f"{body.get('seed')}".encode()).hexdigest(), 16)
    p_like = 0.2 if water else 0.7 - 0.01 * n_comments
    name = "like_post" if (h % 1000) / 1000 < p_like else "create_comment"
    return response(name, posts[0]["post_id"], {"like": p_like, "create": 1 - p_like})


class FakeServer(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps(fake_reply(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


def write_block(tmp_path):
    calls = tmp_path / "block" / "calls"
    calls.mkdir(parents=True)
    for b in ("ctrl", "b1"):
        with gzip.open(calls / f"iso_int.r0.{b}.jsonl.gz", "wt") as f:
            for step in (5, 6, 7):
                for ag in range(6):
                    cur = [post(10 * ag + step, f"post {ag} {step}", [100 * ag + step]), post(2, "shared", [7])]
                    if b == "b1" and ag % 2 == 0:
                        cur.insert(0, post(999, "water in the reservoir is contaminated"))
                    hist = [post(1, "old", [5 + ag])]
                    req = {"model": "m", "messages": messages(hist, cur), "tools": [], "temperature": 0.7,
                           "max_tokens": 64, "seed": 1000 * step + ag, "rid": "x"}
                    rec = {"kind": "call", "call": 0, "status": 200, "agent": ag, "step": step, "branch": b,
                           "seed": req["seed"], "request": req, "response": fake_reply(req)}
                    f.write(json.dumps(rec) + "\n")
    return tmp_path / "block"


def run_cli(*args):
    return subprocess.run([sys.executable, str(H / "prompt_sensitivity.py"), *map(str, args)],
                          capture_output=True, text=True, check=True).stdout


def test_pairs_run_report_end_to_end(tmp_path):
    block = write_block(tmp_path)
    out = run_cli("pairs", block, "--json", tmp_path / "pairs.json")
    assert "same seed in 18" in out and "not all crn" not in out
    summ = json.load(open(tmp_path / "pairs.json"))["summary"]
    assert summ["identical prompt"]["n"] == 9 and summ["identical prompt"]["tv"][0] == 0.0
    assert summ["current | feed: post in one branch only (rumour)"]["n"] == 9

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        res = tmp_path / "res"
        run_cli("run", block, "--server", url, "--out", res, "--n", 12, "--concurrency", 4)
    finally:
        srv.shutdown()
    plan = json.load(open(res / "plan.json"))
    assert plan["errors"] == 0 and plan["n_base"] == 12
    rows = [json.loads(x) for x in gzip.open(res / "results.jsonl.gz", "rt")]
    assert {r["variant"] for r in rows} >= {"base", "identity", "reseed", "add_comment", "add_rumour", "hist_add_comment"}
    rep = run_cli("report", res, "--json", tmp_path / "rep.json")
    assert "every reply identical to its base" in rep
    s = json.load(open(tmp_path / "rep.json"))
    assert s["identity"]["same_name"][0] == 1.0 and s["identity"]["same_target"][0] == 1.0
    assert s["identity"]["tv"][0] == 0.0
    # one comment moves the fake model by exactly 0.01, except where the feed has the water post
    base = {r["base"]: r for r in rows if r["variant"] == "base"}
    tvs = [ps.compare(base[r["base"]]["response"], r["response"])["tv"] for r in rows if r["variant"] == "add_comment"]
    assert tvs and all(t == pytest.approx(0.01, abs=1e-6) or t == 0.0 for t in tvs) and 0.01 in [round(t, 6) for t in tvs]
    assert s["hist_add_comment"]["tv"][0] == 0.0                            # the fake model ignores history
    assert s["hist_add_comment"]["prefix_frac"] < s["add_comment"]["prefix_frac"]
    assert s["add_rumour"]["tv"][0] > 0.3                                   # the rumour moves it a lot


def test_server_cmd_uses_plan_base_flags_without_radix_cache(monkeypatch):
    monkeypatch.setenv("MW_SGL_ENV", "/env")
    plan = json.load(open(H / "plans" / "w250" / "systems.json"))
    cmd = ps.server_cmd(plan, 31234)
    assert cmd[:3] == ["/env/bin/python", "-m", "sglang.launch_server"]
    assert cmd[cmd.index("--model-path") + 1] == plan["model"] and cmd[cmd.index("--port") + 1] == "31234"
    assert "--disable-radix-cache" in cmd and "--enable-deterministic-inference" in cmd
    assert cmd[cmd.index("--attention-backend") + 1] == "triton"
    assert not any(x.startswith("--mw-") or "hierarchical" in x for x in cmd)
