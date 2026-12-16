"""Stub OpenAI-compatible server for testing the harness without a GPU (orchestrate.py --stub).

Answers every chat completion with one OASIS tool call (like a post in the feed, or create
a post) after a delay that grows with prompt length and has a heavy tail (stragglers). It
mimics the SGLang outputs the analysis parses: /metrics, /health, /flush_cache, a per-request
metrics export (--export-dir, the shape of SGLang's --export-metrics-to-file records) and
"Prefill batch" / "Decode batch" lines with millisecond timestamps on stdout.

Usage: python branchserve/stub_server.py --port 30000 [--export-dir DIR]
"""
import argparse
import asyncio
import json
import os
import random
import re
import time
import uuid
from datetime import datetime

from aiohttp import web

STATE = {"running": 0, "export": None}


def log(msg):
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] {msg}", flush=True)


async def chat(request):
    req = await request.json()
    t_recv = time.time()
    STATE["running"] += 1
    prompt_toks = len(json.dumps(req["messages"])) // 4
    log(f"Prefill batch, #new-seq: 1, #new-token: {prompt_toks}, #cached-token: 0, "
        f"token usage: 0.10, #running-req: {STATE['running']}, #queue-req: 0, ")
    delay = 0.02 + prompt_toks / 40000 + (random.expovariate(4) if random.random() < 0.1 else 0)
    await asyncio.sleep(delay)
    STATE["running"] -= 1
    log(f"Decode batch, #running-req: {STATE['running']}, #token: 100, token usage: 0.10, "
        f"gen throughput (token/s): 500.00, #queue-req: 0, ")
    # the answer depends only on the request (seed and prompt), like seeded sampling; the
    # delay stays random so completion order varies between runs
    pick = random.Random(json.dumps([req.get("seed"), req["messages"]], sort_keys=True))
    if req.get("max_tokens") == 1:
        name, args = "do_nothing", {}
    else:
        ids = re.findall(r'post_id\\?"?: ?(\d+)', json.dumps(req["messages"][-1]["content"]))
        if ids and pick.random() < 0.7:
            name, args = "like_post", {"post_id": int(pick.choice(ids))}
        else:
            name, args = "create_post", {"content": f"stub thought {pick.randint(0, 999)}"}
    content = None
    if not req.get("tools"):  # gen_profiles.py: a JSON persona, sometimes unparseable
        k = pick.randint(0, 10**6)
        given = re.search(r"realname: (.+)", req["messages"][-1]["content"])
        name = given.group(1).strip() if given and pick.random() < 0.95 else f"Stub Person {k}"
        content = "not json" if pick.random() < 0.05 else json.dumps({
            "realname": name, "username": "user123" if pick.random() < 0.05 else f"stub_{k}",
            "bio": f"bio {k}", "persona": f"persona {k} from seed {req.get('seed')}"})
    t_done = time.time()
    if STATE["export"]:
        STATE["export"].write(json.dumps({
            "request_parameters": json.dumps({"rid": req.get("rid")}), "id": req.get("rid"),
            "prompt_tokens": prompt_toks, "completion_tokens": 20, "cached_tokens": 0,
            "total_retractions": 0, "request_received_ts": t_recv,
            "forward_entry_time": t_recv + 0.001, "prefill_finished_time": t_recv + delay / 2,
            "request_finished_ts": t_done, "response_sent_to_client_ts": t_done,
            "queue_time": 0.001, "inference_time": delay}) + "\n")
        STATE["export"].flush()
    if content is not None:
        return web.json_response({
            "id": "stub", "object": "chat.completion", "created": 0, "model": req["model"],
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": {"content": []},
                         "message": {"role": "assistant", "content": content,
                                     "reasoning_content": None}}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 40,
                      "total_tokens": prompt_toks + 40,
                      "prompt_tokens_details": {"cached_tokens": 0}}})
    return web.json_response({
        "id": req.get("rid") or "stub", "object": "chat.completion", "created": 0,
        "model": req["model"],
        "choices": [{"index": 0, "finish_reason": "tool_calls", "logprobs": None,
                     "message": {"role": "assistant", "content": None,
                                 "reasoning_content": None,
                                 # random like SGLang's (call_<uuid>), not from the seed
                                 "tool_calls": [{"id": f"call_{uuid.uuid4().hex[:24]}",
                                                 "type": "function",
                                                 "function": {"name": name,
                                                              "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 20,
                  "total_tokens": prompt_toks + 20,
                  "prompt_tokens_details": {"cached_tokens": 0}}})


async def metrics(request):
    return web.Response(text=f"# HELP x\nsglang:num_running_reqs{{a=\"b\"}} {STATE['running']}\n"
                             f"sglang:num_queue_reqs{{a=\"b\"}} 0\n")


async def ok(request):
    return web.Response(text="ok")


async def server_info(request):
    return web.json_response({"stub": True, "max_total_num_tokens": 60000,
                              "max_running_requests": 64})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--export-dir")
    args = p.parse_args()
    if args.export_dir:
        os.makedirs(args.export_dir, exist_ok=True)
        STATE["export"] = open(os.path.join(args.export_dir, "sglang-request-metrics-stub.log"), "a")
    app = web.Application(client_max_size=256 * 2**20)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/health", ok)
    app.router.add_get("/server_info", server_info)
    app.router.add_get("/get_server_info", server_info)
    app.router.add_post("/flush_cache", ok)
    web.run_app(app, host="127.0.0.1", port=args.port, print=None)


if __name__ == "__main__":
    main()
