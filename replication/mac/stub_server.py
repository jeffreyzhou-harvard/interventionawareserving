"""Stub OpenAI-compatible server for testing MAC's client on the VM (no GPU, no model).

Answers every chat completion with MAC's JSON text action format: like a post id seen in the
prompt, else do_nothing. It returns chosen-token logprobs with top alternatives, so the call record
(the replication patch in mac.patch) is exercised. Not a model: runs on it test plumbing only.

--deterministic: the reply is a function of the prompt alone (a hash picks the action: like, comment, repost,
post or nothing, and the post it acts on), so two runs that send the same prompts get the same replies. job.sh's
MAC_STUB=1 uses it to check that a fork reproduces its parent.

Usage: python stub_server.py --port 8000 [--deterministic]
"""
import argparse
import hashlib
import json
import random
import re
import time
import uuid

from aiohttp import web


DETERMINISTIC = False


def keyed_action(text, ids):
    """One action chosen by a hash of the prompt: 4 in 10 like, 3 comment (half agreeing), 1 repost, 1 post, 1 none."""
    h = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")
    kind, tag = h % 10, f"stub {h % 100000:05d}"
    if kind == 8 or (not ids and kind < 8):
        return {"name": "create_post", "arguments": {"content": tag}}
    if kind == 9:
        return {"name": "do_nothing"}
    post_id = int(ids[(h >> 8) % len(ids)])
    if kind < 4:
        return {"name": "like_post", "arguments": {"post_id": post_id}}
    if kind < 7:
        return {"name": "create_comment", "arguments": {"post_id": post_id, "content": tag, "agree": bool((h >> 4) & 1)}}
    return {"name": "repost", "arguments": {"post_id": post_id}}


async def chat(request):
    req = await request.json()
    text = json.dumps(req["messages"])
    ids = re.findall(r"post_id\W+(\d+)", text)
    if DETERMINISTIC:
        fn = keyed_action(text, ids)
    elif ids:
        fn = {"name": "like_post", "arguments": {"post_id": int(random.choice(ids))}}
    else:
        fn = {"name": "do_nothing"}
    content = json.dumps({"reason": "stub", "functions": [fn]})
    toks = re.findall(r"\S+|\s", content)
    k = req.get("top_logprobs") or 0
    lp = None
    if req.get("logprobs"):
        lp = {"content": [{"token": t, "logprob": -0.1, "bytes": None,
                           "top_logprobs": [{"token": t, "logprob": -0.1, "bytes": None}] * k}
                          for t in toks]}
    return web.json_response({
        "id": f"stub-{uuid.uuid4().hex[:8]}", "object": "chat.completion",
        "created": int(time.time()), "model": req.get("model"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                     "logprobs": lp, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": len(toks),
                  "total_tokens": len(text) // 4 + len(toks)},
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--deterministic", action="store_true", help="reply as a function of the prompt alone")
    a = p.parse_args()
    global DETERMINISTIC
    DETERMINISTIC = a.deterministic
    app = web.Application(client_max_size=64 * 1024 ** 2)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/health", lambda r: web.Response(text="ok"))
    app.router.add_get("/metrics", lambda r: web.Response(text="vllm:num_requests_running 0\n"))
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
