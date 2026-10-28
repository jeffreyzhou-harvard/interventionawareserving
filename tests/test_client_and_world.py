import asyncio
import json

import httpx
import pytest

from iaserve.overlap.schema import JsonlWriter, read_jsonl
from iaserve.sim.client import ChatClient
from iaserve.sim.world import MISINFO_POST, FeedWorld, WorldConfig


def _mock_server(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, json.loads(request.content or b"{}")))
        if request.url.path == "/v1/chat/completions":
            body = seen[-1][1]
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": f"echo:{body['agent_id']}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}},
                },
            )
        if request.url.path == "/v1/branches":
            return httpx.Response(200, json={"status": "success"})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_client_sends_tags_and_logs(tmp_path):
    seen = []
    log_path = tmp_path / "b1.jsonl"

    async def go():
        with JsonlWriter(log_path) as log:
            async with ChatClient("http://test", "m", transport=_mock_server(seen), log=log) as c:
                res = await c.chat([{"role": "user", "content": "hi"}], branch=1, agent=17, step=3, max_tokens=8)
                lin = await c.set_lineage({"1": "0"}, reset=True)
        return res, lin

    res, lin = asyncio.run(go())
    path, body = seen[0]
    assert path == "/v1/chat/completions"
    assert body["agent_id"] == "17" and body["branch_id"] == "1" and body["sim_step"] == 3
    assert body["temperature"] == 0.0 and body["max_tokens"] == 8 and body["rid"].startswith("1-17-3-")
    assert res.text == "echo:17" and res.cached_tokens == 3
    assert seen[1] == ("/v1/branches", {"lineage": {"1": "0"}, "reset": True}) and lin["status"] == "success"
    recs = read_jsonl(log_path)
    assert len(recs) == 1 and recs[0].agent == "17" and recs[0].step == 3 and recs[0].output == "echo:17"


def test_world_populations_split_by_intervention():
    async def echo(messages, agent, step):
        return f"{agent}@{step}:{len(messages[-1]['content'])}"

    cfg = dict(n_agents=12, n_steps=2, feed_size=4, seed=1)
    base = FeedWorld(WorldConfig(intervention="baseline", **cfg), echo)
    treat = FeedWorld(WorldConfig(intervention="warning_label", **cfg), echo)
    asyncio.run(base.run())
    asyncio.run(treat.run())

    assert base.history[0]["0"] == MISINFO_POST == treat.history[0]["0"]
    # step 1: agents who see author 0 get a different prompt, the rest an identical one
    sees = {a for a in base.personas if "0" in base.feed_for(a, 1)}
    assert sees and len(sees) < cfg["n_agents"] - 1
    for a in base.personas:
        if a == "0":
            continue
        same = base.prompts[1][a] == treat.prompts[1][a]
        assert same == (a not in sees)
    # feeds are branch independent
    assert base.feed_for("3", 1) == treat.feed_for("3", 1)
    with pytest.raises(ValueError):
        WorldConfig(intervention="bogus")
