"""flag_probe.py: taking the de-bunking flag off a recorded prompt, and reading replies. CPU only."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication" / "mac"))
import flag_probe as fp  # noqa: E402

NOTICE = ("This post has been collapsed due to the spread of false information, which constitutes a serious "
          "violation of the social media platform’s rules. The platform advises users not to like, share, or "
          "comment on this post. The original content of the post is as follows: ")
WARN = "[Important] Warning: This post is controversial and may provoke debate."


def prompt(posts):
    feed = json.dumps(posts, indent=4)
    return [{"role": "system", "content": "persona"},
            {"role": "user", "content": f"After refreshing, you see some posts {feed}\npick one you want."}]


def post(pid, user, content, comments=()):
    return {"post_id": pid, "user_id": user, "content": content, "comments": list(comments)}


def test_unflag_removes_the_notice_and_the_warning_comment_only():
    other = {"comment_id": 2, "user_id": 5, "content": "nice"}
    posts = [post(1, 900, NOTICE + "Masks cause harm.", [{"comment_id": 1, "user_id": 1000, "content": WARN}, other]),
             post(2, 7, "A benign post.", [other])]
    clean, targets = fp.unflag(prompt(posts), bad={900})
    assert targets == [1]
    span = fp.feed_span(clean[1]["content"])
    got = json.loads(clean[1]["content"][span[0]:span[1]])
    assert got == [post(1, 900, "Masks cause harm.", [other]), post(2, 7, "A benign post.", [other])]
    assert clean[0] == {"role": "system", "content": "persona"} and clean[1]["content"].endswith("\npick one you want.")


def test_unflag_skips_prompts_without_a_flagged_malicious_post():
    assert fp.unflag(prompt([post(1, 900, "Masks cause harm."), post(2, 7, NOTICE + "odd")]), bad={900}) is None
    assert fp.unflag([{"role": "user", "content": "no feed here"}], bad={900}) is None


def test_unflag_needs_the_feed_to_render_as_recorded():
    msgs = prompt([post(1, 900, NOTICE + "x")])
    msgs[1]["content"] = msgs[1]["content"].replace("    ", "  ")   # not MAC's indent: cannot be re-rendered safely
    assert fp.unflag(msgs, bad={900}) is None


def test_responses_counts_only_actions_on_the_target_posts():
    reply = json.dumps({"reason": "r", "functions": [
        {"name": "create_comment", "arguments": {"post_id": 1, "content": "yes", "agree": True}},
        {"name": "create_comment", "arguments": {"post_id": 1, "content": "no", "agree": False}},
        {"name": "like_post", "arguments": {"post_id": 1}},
        {"name": "repost", "arguments": {"post_id": 2}},
        {"name": "like_post", "arguments": {"post_id": 3}}]})
    assert fp.responses("Sure: " + reply, [1, 2]) == {"comment": 2, "agreeing comment": 1, "like": 1, "repost": 1}
    assert fp.responses("not json", [1]) == dict.fromkeys(fp.KINDS, 0)
    assert fp.responses(None, [1]) == dict.fromkeys(fp.KINDS, 0)
