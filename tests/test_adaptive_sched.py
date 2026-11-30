"""CPU tests for the branch scheduler (bench/oasis_steptime): the split-tree planner (adaptive_sched.py), the
trace-driven prefix-cache simulator (kv_sim.py) and the proxy's agent-major dispatch window (proxy.py)."""
import asyncio
import json
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "oasis_steptime"))
import adaptive_sched as AS  # noqa: E402
import kv_sim as KV  # noqa: E402

STEPS = list(range(7, 17))  # the w250 profile's absolute steps


def toy_profile(D_growth=20_000, T=150_000):
    """Private part grows every step, trunk stays flat: K* falls step by step, like the measured w250 profile."""
    return [AS.StepProfile(s, T + D_growth * (i + 1), T, 30) for i, s in enumerate(STEPS)]


# ----------------------------------------------------------------------------- planner

@pytest.mark.parametrize("B", [1, 2, 5, 63])
@pytest.mark.parametrize("how", ["dfs", "bfs"])
@pytest.mark.parametrize("cap", [50_000, 400_000, 682_242, 5_000_000])
def test_plan_runs_every_branch_every_step_once(B, how, cap):
    br = [f"b{i}" for i in range(B)]
    sch = AS.plan(toy_profile(), br, 431_283, how=how, capacity_tokens=cap)
    assert AS.check(sch, br, STEPS)
    assert all(s["n"] > 0 for s in sch["segments"])  # order() drops zero-step segments


@pytest.mark.parametrize("B", [2, 5, 63])
def test_fixed_k_and_sequential_plans_pass_check(B):
    br = [f"b{i}" for i in range(B)]
    for k in (1, 2, 4, B):
        sch = AS.fixed_k_plan(br, STEPS, k)
        assert AS.check(sch, br, STEPS)
        assert max(len(s["branches"]) for s in sch["segments"]) <= k


def test_check_rejects_a_bad_schedule():
    br = ["b0", "b1"]
    gap = {"segments": [{"branches": ["b0", "b1"], "start": 7, "n": 3},
                        {"branches": ["b0"], "start": 11, "n": 6}]}  # b0 skips step 10, b1 never finishes
    with pytest.raises(AssertionError):
        AS.check(gap, br, STEPS)


@pytest.mark.parametrize("cap", [50_000, 400_000, 682_242])
def test_group_sizes_never_grow(cap):
    sizes = AS.group_sizes(toy_profile(), cap, 63)
    seq = [sizes[s] for s in STEPS]
    assert all(a >= b for a, b in zip(seq, seq[1:]))
    assert all(1 <= k <= 63 for k in seq)


@pytest.mark.parametrize("how", ["dfs", "bfs"])
def test_segments_only_split(how):
    """A segment's branches are always a subset of the segment that ran them at the previous step."""
    br = [f"b{i}" for i in range(63)]
    sch = AS.plan(toy_profile(), br, 431_283, how=how, capacity_tokens=682_242)
    prev = {}  # branch -> branches of its last segment
    for s in sch["segments"]:
        g = set(s["branches"])
        for b in g:
            if b in prev:
                assert g <= prev[b]
            prev[b] = g


def test_dfs_runs_a_subtree_before_its_sibling_and_bfs_goes_level_by_level():
    br = [f"b{i}" for i in range(8)]
    sizes = {s: (8 if s < 9 else 4 if s < 12 else 2) for s in STEPS}
    root = AS.build_tree(br, STEPS, sizes)
    dfs, bfs = AS.order(root, "dfs"), AS.order(root, "bfs")
    assert [len(s.branches) for s in dfs] == [8, 4, 2, 2, 4, 2, 2]
    assert [len(s.branches) for s in bfs] == [8, 4, 4, 2, 2, 2, 2]
    for o in (dfs, bfs):  # dependency: a branch's segments are in step order and contiguous
        sch = {"segments": [{"branches": s.branches, "start": s.start, "n": s.n} for s in o]}
        assert AS.check(sch, br, STEPS)


def test_split_at_first_step_gives_zero_step_root():
    """Fixed K below B: the root must split before running anything (orchestrate does not log it as a segment)."""
    br = [f"b{i}" for i in range(8)]
    n, children, rest = AS.split(br, STEPS, {s: 4 for s in STEPS})
    assert n == 0 and rest == STEPS and [len(c) for c in children] == [4, 4]


def test_k_star_formula():
    p = AS.StepProfile(16, W=421_390, T=158_930)
    assert AS.k_star(p, 682_242, 63) == int((682_242 - 158_930) // (421_390 - 158_930)) == 1
    assert AS.k_star(AS.StepProfile(7, W=100, T=100), 1, 63) == 63  # nothing private: no limit
    assert AS.k_star(p, 1_000, 63) == 1  # trunk alone does not fit: floor of one


# ----------------------------------------------------------------------------- kv_sim on a toy trace

BLOCK = 4
TRUNK = list(range(1, 9))  # 2 blocks shared by every branch


def toy_calls(branches=("b0", "b1"), step=7, agents=(0,)):
    calls = {}
    for bi, b in enumerate(branches):
        for a in agents:
            ids = [t + 1000 * a for t in TRUNK] + [100 + bi] * BLOCK  # + 1 private block
            calls[(b, step, a, 0)] = {"shard": "s0", "n": len(ids), "chain": KV.chain(ids, BLOCK).tobytes(),
                                      "cached": 0, "cached_host": 0, "completion": 10}
    return calls


def seq_schedule(branches, step=7):
    return {"segments": [{"branches": [b], "start": step, "n": 1} for b in branches]}


def test_chain_matches_only_under_the_same_prefix():
    a = KV.chain(TRUNK + [9, 9, 9, 9], BLOCK)
    b = KV.chain(TRUNK + [7, 7, 7, 7], BLOCK)
    c = KV.chain([0] + TRUNK[1:] + [9, 9, 9, 9], BLOCK)
    assert list(a[:2]) == list(b[:2]) and a[2] != b[2]
    assert a[1] != c[1]  # same block tokens, different prefix: different key
    assert len(KV.chain(list(range(10)), BLOCK)) == 2  # partial tail block is not hashed


def test_sim_big_cache_shares_the_trunk():
    calls = toy_calls()
    r = KV.simulate(calls, BLOCK, seq_schedule(["b0", "b1"]), gpu_tokens=1000, host_tokens=0)
    t = r["total"]
    assert (t["prompt"], t["gpu_hit"], t["host_hit"], t["computed"]) == (24, 8, 0, 16)


def test_sim_flush_each_loses_cross_branch_reuse():
    r = KV.simulate(toy_calls(), BLOCK, seq_schedule(["b0", "b1"]), 1000, 0, flush="each")
    assert r["total"]["gpu_hit"] == 0 and r["total"]["computed"] == 24


def test_sim_lru_eviction_and_host_tier():
    # GPU holds 2 blocks: b0's 3 blocks evict its first trunk block, so b1 matches nothing on GPU ...
    r = KV.simulate(toy_calls(), BLOCK, seq_schedule(["b0", "b1"]), gpu_tokens=2 * BLOCK, host_tokens=0)
    assert r["total"]["gpu_hit"] == 0
    # ... but a write-through host tier of 3 blocks still serves the trunk as host hits
    r = KV.simulate(toy_calls(), BLOCK, seq_schedule(["b0", "b1"]), gpu_tokens=2 * BLOCK, host_tokens=3 * BLOCK)
    assert (r["total"]["gpu_hit"], r["total"]["host_hit"]) == (0, 8)


def test_sim_agent_major_arrival_beats_branch_major_in_a_small_cache():
    """Two agents x two branches, GPU fits one agent's trunk + one private block. Branch-major FCFS alternates
    agents and evicts each trunk before its reuse; agent-major serves the same agent back to back."""
    calls = toy_calls(agents=(0, 1))
    together = {"segments": [{"branches": ["b0", "b1"], "start": 7, "n": 1}]}
    hit = {}
    for arr in ("branch", "agent"):
        r = KV.simulate(calls, BLOCK, together, gpu_tokens=3 * BLOCK, host_tokens=0, policy="fcfs", arrival=arr)
        hit[arr] = r["total"]["gpu_hit"]
    assert hit == {"branch": 0, "agent": 16}


def test_requests_for_orders():
    by = {("b0", 7): [("b0", 7, 1, 0), ("b0", 7, 0, 0)], ("b1", 7): [("b1", 7, 0, 0), ("b1", 7, 1, 0)]}
    assert KV.requests_for(by, ["b0", "b1"], 7, "branch") == [("b0", 7, 0, 0), ("b0", 7, 1, 0),
                                                             ("b1", 7, 0, 0), ("b1", 7, 1, 0)]
    assert KV.requests_for(by, ["b0", "b1"], 7, "agent") == [("b0", 7, 0, 0), ("b1", 7, 0, 0),
                                                            ("b0", 7, 1, 0), ("b1", 7, 1, 0)]


def test_lpm_ranks_by_resident_prefix_and_falls_back_to_fcfs():
    cache = KV.TwoTier(100, 0)
    hot = KV.chain(TRUNK + [5] * BLOCK, BLOCK)
    cold = KV.chain([50 + t for t in TRUNK] + [5] * BLOCK, BLOCK)
    cache.serve(KV.chain(TRUNK, BLOCK))
    chains, sizes = {"cold": cold, "hot": hot}, {"cold": 12, "hot": 12}
    assert list(KV.schedule_step(cache, ["cold", "hot"], chains, sizes, "lpm", chunk=1, block=BLOCK)) == ["hot", "cold"]
    assert list(KV.schedule_step(cache, ["cold", "hot"], chains, sizes, "lpm", chunk=1, lpm_max=1,
                                 block=BLOCK)) == ["cold", "hot"]


def test_makespan_sums_group_steps():
    r = KV.simulate(toy_calls(), BLOCK, seq_schedule(["b0", "b1"]), 1000, 0)
    tm = {"a": 1.0, "b_computed": 0.5, "c_cached": 0.25, "d_maxcomp": 0.1}
    # segment b0: 12 computed, 0 cached; b1: 4 computed, 8 cached; max completion 10 each
    assert KV.makespan(r, tm) == pytest.approx((1 + 6 + 0 + 1) + (1 + 2 + 2 + 1))


# ----------------------------------------------------------------------------- proxy agent dispatch

aiohttp = pytest.importorskip("aiohttp")
from yarl import URL  # noqa: E402  (an aiohttp dependency)


def test_proxy_agent_dispatch_releases_in_step_agent_call_order(tmp_path):
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    import proxy as P

    async def run(dispatch):
        seen = []

        async def upstream_chat(request):
            body = await request.json()
            seen.append(body["rid"])
            return web.json_response({"choices": [{"message": {"content": "ok"}}]})

        async def metrics(request):
            return web.Response(text="")

        up = web.Application()
        up.router.add_post("/v1/chat/completions", upstream_chat)
        up.router.add_get("/metrics", metrics)
        up_srv = TestServer(up)
        await up_srv.start_server()
        args = SimpleNamespace(upstream=str(up_srv.make_url("")).rstrip("/"), out=str(tmp_path / dispatch),
                               top_logprobs=5, max_tokens=16, priority="none", poll=60.0, dispatch=dispatch,
                               window=0.2, window_max=2.0, spacing=0.002)
        px = P.Proxy(args)
        app = web.Application()
        app.on_startup.append(px.start)
        app.on_cleanup.append(px.stop)
        app.router.add_post("/v1/chat/completions", px.chat)
        app.router.add_post("/mw/config", px.config)
        srv = TestServer(app)
        await srv.start_server()
        url = srv.make_url("/v1/chat/completions")
        async with aiohttp.ClientSession() as cs:
            async def call(branch, agent):
                h = {"X-MW-Sim": f"x.{branch}", "X-MW-Branch": branch, "X-MW-Agent": str(agent), "X-MW-Step": "7",
                     "X-MW-Call": "0", "X-MW-RNG-Key": json.dumps([branch])}
                async with cs.post(url, json={"messages": []}, headers=h) as r:
                    assert r.status == 200
            tasks = []
            for b in ("b0", "b1", "b2"):  # branch-major arrival, as concurrent clients send
                for a in (3, 1, 2):
                    tasks.append(asyncio.create_task(call(b, a)))
                    await asyncio.sleep(0.005)
            await asyncio.gather(*tasks)
        await srv.close()
        await up_srv.close()
        recs = [json.loads(line) for f in sorted((tmp_path / dispatch / "calls").glob("*.jsonl"))
                for line in open(f)]
        return seen, recs

    seen, recs = asyncio.run(run("agent"))
    agents = [int(r.split(".a")[1].split(".")[0]) for r in seen]
    assert agents == sorted(agents) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert {r["dispatch"] for r in recs} == {"agent"} and len({r["dispatch_batch"] for r in recs}) == 1
    assert sorted(r["dispatch_rank"] for r in recs) == list(range(9))
    assert max(r["hold_s"] for r in recs) < 2.0 + 0.5

    seen, recs = asyncio.run(run("fcfs"))
    assert [int(r.split(".a")[1].split(".")[0]) for r in seen] == [3, 1, 2] * 3
    assert {r["dispatch"] for r in recs} == {"fcfs"}


# ----------------------------------------------------------------------------- proxy step-complete release
async def _proxy_pair(tmp_path, tag, **over):
    """Start a fake upstream and a proxy in agent dispatch; returns (proxy url, seen rids, closer, out dir)."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    import proxy as P
    seen = []

    async def upstream_chat(request):
        body = await request.json()
        seen.append(body["rid"])
        await asyncio.sleep(over.get("upstream_delay", 0.0))
        if over.get("fail_first") and len(seen) == 1:
            return web.json_response({"error": "boom"}, status=500)
        if len(seen) <= over.get("drop_first", 0):  # the server drops the connection mid-request
            request.transport.abort()
            await asyncio.sleep(0.05)
            return web.Response()
        msg = {"content": json.dumps(body["messages"])}
        if body["messages"] and body["messages"][-1].get("tool"):
            msg["tool_calls"] = [{"id": "call_random", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
        return web.json_response({"choices": [{"message": msg}]})

    async def metrics(request):
        return web.Response(text="")

    up = web.Application()
    up.router.add_post("/v1/chat/completions", upstream_chat)
    up.router.add_get("/metrics", metrics)
    up_srv = TestServer(up)
    await up_srv.start_server()
    out = tmp_path / tag
    args = SimpleNamespace(upstream=str(up_srv.make_url("")).rstrip("/"), out=str(out), top_logprobs=5,
                           max_tokens=16, priority="none", poll=60.0, dispatch="agent", window=0.2, window_max=2.0,
                           spacing=0.002, barrier_timeout=over.get("barrier_timeout", 30.0),
                           memo=over.get("memo", "off"), memo_max=over.get("memo_max", 100))
    px = P.Proxy(args)
    app = web.Application()
    app.on_startup.append(px.start)
    app.on_cleanup.append(px.stop)
    app.router.add_post("/v1/chat/completions", px.chat)
    app.router.add_post("/mw/config", px.config)
    app.router.add_post("/mw/expect", px.expect_step)
    srv = TestServer(app)
    await srv.start_server()

    async def close():
        await srv.close()
        await up_srv.close()
    return srv.make_url(""), seen, close, out


async def _call(cs, base, branch, agent, step=7, messages=None, rng=None, status=200):
    h = {"X-MW-Sim": f"x.{branch}", "X-MW-Branch": branch, "X-MW-Agent": str(agent), "X-MW-Step": str(step),
         "X-MW-Call": "0", "X-MW-RNG-Key": json.dumps(rng if rng is not None else [branch])}
    async with cs.post(base.join(URL("/v1/chat/completions")), json={"messages": messages or []}, headers=h) as r:
        assert r.status == status
        return await r.json()


def _recs(out):
    return [json.loads(line) for f in sorted((out / "calls").glob("*.jsonl")) for line in open(f)]


def _agents(seen):
    return [int(r.split(".a")[1].split(".")[0]) for r in seen]


def test_proxy_expect_waits_for_straggler_branch(tmp_path):
    """A branch whose calls arrive long after the quiet window (step 8 of pilot 63714890) still joins the batch."""
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "straggler")
        async with aiohttp.ClientSession() as cs:
            async with cs.post(base.join(URL("/mw/expect")),
                               json={"step": 7, "sims": {"x.b0": 3, "x.b1": 3, "x.b2": 3}}) as r:
                assert r.status == 200 and (await r.json())["calls"] == 9
            tasks = [asyncio.create_task(_call(cs, base, b, a)) for b in ("b0", "b1") for a in (3, 1, 2)]
            await asyncio.sleep(1.0)  # 5x the 0.2 s window: the old rule would have flushed b0, b1 alone
            assert seen == []
            tasks += [asyncio.create_task(_call(cs, base, "b2", a)) for a in (3, 1, 2)]
            await asyncio.gather(*tasks)
            await _call(cs, base, "b1", 2)  # a retry after the release goes straight through
        await close()
        return seen, _recs(out), [json.loads(x) for x in open(out / "dispatch_log.jsonl")]

    seen, recs, log = asyncio.run(run())
    assert _agents(seen[:9]) == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    held = [r for r in recs if r["dispatch_mode"] == "complete"]
    assert len(held) == 9 and len({r["dispatch_batch"] for r in held}) == 1
    assert [r["dispatch_mode"] for r in recs].count("late") == 1
    assert len(log) == 1 and log[0]["mode"] == "complete" and log[0]["calls"] == 9 and log[0]["short"] == {}
    assert log[0]["wait_s"] >= 1.0


def test_proxy_expect_timeout_releases_what_is_in(tmp_path):
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "timeout", barrier_timeout=0.5)
        async with aiohttp.ClientSession() as cs:
            async with cs.post(base.join(URL("/mw/expect")), json={"step": 7, "sims": {"x.b0": 2, "x.b1": 2}}):
                pass
            await asyncio.gather(_call(cs, base, "b0", 5), _call(cs, base, "b0", 4), _call(cs, base, "b1", 4))
        await close()
        return seen, [json.loads(x) for x in open(out / "dispatch_log.jsonl")]

    seen, log = asyncio.run(run())
    assert _agents(seen) == [4, 4, 5]
    assert log[0]["mode"] == "timeout" and log[0]["short"] == {"x.b1": 1}


def test_proxy_new_item_resets_released_steps(tmp_path):
    """Items reuse step numbers: after /mw/config, step 7 is held again rather than passed through as late."""
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "reset")
        async with aiohttp.ClientSession() as cs:
            for _ in range(2):
                async with cs.post(base.join(URL("/mw/config")), json={"dispatch": "agent"}):
                    pass
                async with cs.post(base.join(URL("/mw/expect")), json={"step": 7, "sims": {"x.b0": 2, "x.b1": 1}}):
                    pass
                await asyncio.gather(_call(cs, base, "b0", 9), _call(cs, base, "b1", 2), _call(cs, base, "b0", 1))
        await close()
        return _recs(out)

    recs = asyncio.run(run())
    assert [r["dispatch_mode"] for r in recs] == ["complete"] * 6


# ----------------------------------------------------------------------------- proxy: groups, memo (review 2026-11-27)
def test_proxy_two_groups_at_the_same_step_do_not_supersede_each_other(tmp_path):
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "groups")
        async with aiohttp.ClientSession() as cs:
            for sims in ({"x.b0": 2}, {"x.b1": 2}):
                async with cs.post(base.join(URL("/mw/expect")), json={"step": 7, "sims": sims}) as r:
                    assert r.status == 200
            await asyncio.gather(*[_call(cs, base, b, a) for b in ("b0", "b1") for a in (2, 1)])
        await close()
        return [json.loads(x) for x in open(out / "dispatch_log.jsonl")]

    log = asyncio.run(run())
    assert sorted((x["mode"], x["calls"]) for x in log) == [("complete", 2), ("complete", 2)]


def test_proxy_memo_serves_identical_calls_once(tmp_path):
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "memo", memo="on", upstream_delay=0.2)
        async with aiohttp.ClientSession() as cs:
            async with cs.post(base.join(URL("/mw/config")), json={"dispatch": "fcfs"}):
                pass
            same = [{"role": "user", "content": "hi"}]
            r = await asyncio.gather(*[_call(cs, base, b, 4, messages=same, rng=["crn"]) for b in ("b0", "b1", "b2")])
            r.append(await _call(cs, base, "b3", 4, messages=same, rng=["crn"]))  # after: a completed hit
            r.append(await _call(cs, base, "b4", 4, messages=[{"role": "user", "content": "other"}], rng=["crn"]))
            r.append(await _call(cs, base, "b5", 4, messages=same, rng=["b5"]))  # own RNG key: different seed
        await close()
        return seen, r, _recs(out)

    seen, r, recs = asyncio.run(run())
    assert len(seen) == 3  # one shared request, "other", and b5's own seed
    assert r[0] == r[1] == r[2] == r[3]
    kinds = sorted(x["memo"] for x in recs)
    assert kinds == ["hit", "leader", "leader", "leader", "wait", "wait"]
    lead = next(x["rid"] for x in recs if x["memo"] == "leader" and x["branch"] in ("b0", "b1", "b2"))
    assert {x["memo_of"] for x in recs if x["memo"] in ("hit", "wait")} == {lead}


def test_proxy_memo_rekeys_tool_call_ids_per_caller_and_off_switch(tmp_path):
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "memo_tools", memo="on")
        async with aiohttp.ClientSession() as cs:
            async with cs.post(base.join(URL("/mw/config")), json={"dispatch": "fcfs"}):
                pass
            m = [{"role": "user", "content": "x", "tool": True}]
            a = await _call(cs, base, "b0", 4, messages=m, rng=["crn"])
            b = await _call(cs, base, "b1", 4, messages=m, rng=["crn"])
            async with cs.post(base.join(URL("/mw/config")), json={"memo": "off"}):
                pass
            await _call(cs, base, "b2", 4, messages=m, rng=["crn"])
        await close()
        return seen, a, b

    seen, a, b = asyncio.run(run())
    assert len(seen) == 2  # b1 reused b0's answer; with memo off b2 asks again
    ida = a["choices"][0]["message"]["tool_calls"][0]["id"]
    assert ida != "call_random" and ida == b["choices"][0]["message"]["tool_calls"][0]["id"]


def test_proxy_memo_failed_leader_makes_waiters_ask_themselves(tmp_path):
    async def run():
        base, seen, close, out = await _proxy_pair(tmp_path, "memo_fail", memo="on", upstream_delay=0.2,
                                                   fail_first=True)
        async with aiohttp.ClientSession() as cs:
            async with cs.post(base.join(URL("/mw/config")), json={"dispatch": "fcfs"}):
                pass
            same = [{"role": "user", "content": "hi"}]
            t0 = asyncio.create_task(_call(cs, base, "b0", 4, messages=same, rng=["crn"], status=500))
            await asyncio.sleep(0.05)
            t1 = asyncio.create_task(_call(cs, base, "b1", 4, messages=same, rng=["crn"]))
            await asyncio.gather(t0, t1)
        await close()
        return seen, _recs(out)

    seen, recs = asyncio.run(run())
    assert len(seen) == 2
    assert sorted(x["memo"] for x in recs) == ["fallback", "leader"]


def test_proxy_retries_dropped_upstream_connection(tmp_path):
    """A dropped upstream connection (job 64557587: ServerDisconnectedError -> 500 -> OASIS skipped the action)
    is retried with a suffixed rid; the caller gets the answer and the retry is logged. Memo off and on."""
    for memo in ("off", "on"):
        async def run():
            base, seen, close, out = await _proxy_pair(tmp_path, f"drop_{memo}", memo=memo, drop_first=2)
            async with aiohttp.ClientSession() as cs:
                async with cs.post(base.join(URL("/mw/config")), json={"dispatch": "fcfs"}):
                    pass
                r = await _call(cs, base, "b0", 3, messages=[{"role": "user", "content": "hi"}], rng=["crn"])
            await close()
            return seen, r, _recs(out), out
        seen, r, recs, out = asyncio.run(run())
        assert len(seen) == 3 and seen[1] == seen[0] + ".retry1" and seen[2] == seen[0] + ".retry2"
        assert json.loads(r["choices"][0]["message"]["content"]) == [{"role": "user", "content": "hi"}]
        assert [x["status"] for x in recs] == [200]
        log = [json.loads(line) for line in open(out / "upstream_retries.jsonl")]
        assert [x["attempt"] for x in log] == [1, 2] and all(x["will_retry"] for x in log)
