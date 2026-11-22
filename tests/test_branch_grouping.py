"""Branch grouping by seed distance: follow_graph.py, group_reuse.py, world.seed_follows, the
per-arm branches option of modal_oasis._parse_arms and crossover's subset reference
(docs/branch_grouping.md). CPU only, no OASIS or modal needed."""
import ast
import importlib.util
import json
import sqlite3
import textwrap

import pytest

from tests.conftest import ROOT

H = ROOT / "bench" / "oasis_steptime"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fg = _load("follow_graph", H / "follow_graph.py")
gr = _load("group_reuse", H / "group_reuse.py")
crossover = _load("crossover", H / "crossover.py")


# ----------------------------------------------------------------------------- follow_graph

def test_parse_spec():
    assert fg.parse_spec("none") == ("none", {})
    assert fg.parse_spec("ring:k=4,p=0.1,seed=7") == ("ring", {"k": 4, "p": 0.1, "seed": 7})
    for bad in ("star", "ring:k", "ring:q=1", "profile:k=2"):
        with pytest.raises(ValueError):
            fg.parse_spec(bad)


def test_ring_graph_shape_and_determinism():
    e0 = fg.build("ring:k=4,p=0,seed=1", 10)
    assert len(e0) == 40 and all(f != e for f, e in e0)
    assert {e for f, e in e0 if f == 3} == {1, 2, 4, 5}
    e1, e2 = fg.build("ring:k=4,p=0.2,seed=3", 30), fg.build("ring:k=4,p=0.2,seed=3", 30)
    assert e1 == e2 and fg.sha(e1) == fg.sha(e2)
    assert e1 != fg.build("ring:k=4,p=0.2,seed=4", 30)
    assert all(f != e for f, e in e1) and len(set(e1)) == len(e1)
    with pytest.raises(ValueError):
        fg.build("ring:k=3", 10)


def test_profile_graph_restricted_to_world(tmp_path):
    p = tmp_path / "profiles.csv"
    p.write_text('"",user_id,name,username,following_agentid_list,previous_tweets,user_char,description\n'
                 '0,0,A,a,"[1, 2, 7]",[],x,y\n1,1,B,b,[0],[],x,y\n2,2,C,c,[],[],x,y\n')
    assert fg.build("profile", 3, str(p)) == [(0, 1), (0, 2), (1, 0)]


def test_distances_follow_exposure_direction():
    # 1 follows 0, 2 follows 1: a post by 0 reaches 1 then 2; a post by 2 reaches nobody
    edges = [(1, 0), (2, 1)]
    expo = fg.exposure_dist(edges, 3)
    assert expo[0] == [0, 1, 2] and expo[2][0] == fg.INF
    und = fg.undirected_dist(edges, 3)
    assert und[2][0] == 2 and und[0][2] == 2
    assert fg.audience_overlap(expo, 0, 1, 1) == pytest.approx(1 / 3)


def test_groupings_near_far_on_a_ring():
    edges = fg.build("ring:k=2,p=0,seed=0", 12)  # pure cycle: distance = ring distance
    und = fg.undirected_dist(edges, 12)
    seeds = [1, 2, 7, 8]
    near = fg.grouping(seeds, und, 2, "near")
    far = fg.grouping(seeds, und, 2, "far")
    assert near == [[1, 2], [7, 8]]
    assert fg.cost(far, und) > fg.cost(near, und) and sorted(x for g in far for x in g) == seeds
    with pytest.raises(ValueError):
        fg.grouping([1, 2, 3], und, 2, "near")


def test_pick_seeds_and_plan_strings():
    out = fg.plan(30, "ring:k=4,p=0.1,seed=7", n_groups=4, size=2)
    assert len(out["seeds"]) == 8 and 0 not in out["seeds"]
    assert out["near_cost"] < out["far_cost"]
    assert out["branches"].split(",")[0] == "ctrl"
    arms = out["arms"].split("|")
    assert arms[0] == "iso_int=sequential;flush=each" and len(arms) == 1 + 4 + 4
    assert all("branches=" in a for a in arms[1:])
    # the default plan: near pairs adjacent, far pairs at least 3 hops apart
    und = fg.undirected_dist(fg.build("ring:k=4,p=0.1,seed=7", 30), 30)
    assert all(und[a][b] == 1 for a, b in out["near"])
    assert all(und[a][b] >= 3 for a, b in out["far"])


def test_greedy_fallback(monkeypatch):
    monkeypatch.setattr(fg, "MAX_PARTITIONS", 1)
    und = fg.undirected_dist(fg.build("ring:k=2,p=0,seed=0", 12), 12)
    assert fg.grouping([1, 2, 7, 8], und, 2, "near") == [[1, 2], [7, 8]]


# ----------------------------------------------------------------------------- world.seed_follows

def _world_funcs():
    """seed_follows and set_follow_feed's source, without importing OASIS (world.py does)."""
    src = (H / "world.py").read_text()
    tree = ast.parse(src)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "seed_follows":
            exec(compile(ast.Module([node], []), "world.py", "exec"), ns)
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "").startswith("FOLLOW_ORDER"):
            exec(compile(ast.Module([node], []), "world.py", "exec"), ns)
    return ns


class _PU:
    def __init__(self, db):
        self.db = db

    def _execute_many_db_command(self, command, args_list, commit=False):
        self.db.executemany(command, args_list)


class _Clock:
    def get_time_step(self):
        return "0"


class _Platform:
    def __init__(self, db):
        self.pl_utils, self.sandbox_clock = _PU(db), _Clock()


def test_seed_follows_rows_and_counts():
    ns = _world_funcs()
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE user (user_id INTEGER PRIMARY KEY, num_followings INTEGER, num_followers INTEGER)")
    db.execute("CREATE TABLE follow (follow_id INTEGER PRIMARY KEY AUTOINCREMENT, follower_id INTEGER, "
               "followee_id INTEGER, created_at DATETIME)")
    db.executemany("INSERT INTO user VALUES (?, 0, 0)", [(i,) for i in range(3)])
    assert ns["seed_follows"](_Platform(db), [(1, 0), (2, 0), (2, 1)]) == 3
    assert db.execute("SELECT follower_id, followee_id FROM follow ORDER BY follow_id").fetchall() == [(1, 0), (2, 0), (2, 1)]
    assert db.execute("SELECT user_id, num_followings, num_followers FROM user").fetchall() == [(0, 0, 2), (1, 1, 1), (2, 2, 0)]
    assert ns["seed_follows"](_Platform(db), []) == 0


def test_follow_feed_order_is_newest_first():
    """The replacement ORDER BY, run on the in-network query: the newest followee post first
    (step 10 after step 9: created_at is a string), ties by likes then id."""
    ns = _world_funcs()
    order = ast.literal_eval(ns["FOLLOW_ORDER_RECENT"])
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE post (post_id INTEGER PRIMARY KEY, user_id INTEGER, created_at DATETIME, num_likes INTEGER)")
    db.execute("CREATE TABLE follow (follower_id INTEGER, followee_id INTEGER)")
    db.executemany("INSERT INTO post VALUES (?, ?, ?, ?)",
                   [(1, 5, "1", 3), (2, 5, "9", 0), (3, 6, "10", 0), (4, 6, "10", 1), (5, 7, "11", 0)])
    db.executemany("INSERT INTO follow VALUES (0, ?)", [(5,), (6,)])
    q = ("SELECT post.post_id FROM post JOIN follow ON post.user_id = follow.followee_id "
         "WHERE follow.follower_id = ? " + order + "LIMIT ?")
    assert [r[0] for r in db.execute(q, (0, 3))] == [4, 3, 2]
    likes = ast.literal_eval(ns["FOLLOW_ORDER_LIKES"])
    assert [r[0] for r in db.execute(q.replace(order, likes), (0, 1))] == [1]  # stock: the liked old post


# ----------------------------------------------------------------------------- modal --arms branches=

def _parse_arms():
    src = (ROOT / "scripts" / "modal_oasis.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_parse_arms")
    ns = {"List": list, "Dict": dict, "Any": object}
    exec(compile(ast.Module([node], []), "modal_oasis.py", "exec"), ns)
    return ns["_parse_arms"]


def test_parse_arms_branch_subsets():
    parse = _parse_arms()
    items = parse("iso_int=sequential;flush=each|near0_int=concurrent;branches=b1+b2|far0_int=concurrent;branches=b1+b9",
                  ["ctrl", "b1", "b2", "b9"], "w30")
    assert items[0]["branches"] == ["ctrl", "b1", "b2", "b9"]
    assert items[1]["branches"] == ["b1", "b2"] and items[2]["branches"] == ["b1", "b9"]
    for bad in ("iso_int|g_int=concurrent;branches=b1+b7", "iso_int|g_int=concurrent;branches=b1+b1"):
        with pytest.raises(SystemExit):
            parse(bad, ["ctrl", "b1", "b2"], "w")


def test_plan_arms_string_parses():
    out = fg.plan(30, "ring:k=4,p=0.1,seed=7")
    items = _parse_arms()(out["arms"], out["branches"].split(","), "w30")
    assert [i["name"] for i in items][:2] == ["iso_int", "near0_int"]
    assert all(len(i["branches"]) == 2 for i in items[1:])


# ----------------------------------------------------------------------------- synthetic pilot

def _jl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _msgs(agent, step, seen):
    """A prompt that grows each step and carries what the agent saw (None = nothing new)."""
    hist = [{"role": "user", "content": f"agent {agent} step {s} feed {seen.get(s, 'quiet')}"}
            for s in range(3, step + 1)]
    return [{"role": "system", "content": f"persona {agent}"}] + hist


def _pilot(tmp_path, cached):
    """Path world 0-1-2-3-4-5 (i+1 follows i). Fork step 4, LLM steps 5-6. Branch b<k>: agent a
    sees the rumour at step 5 + exposure distance(k, a), if that is <= 6."""
    edges = [(i + 1, i) for i in range(5)]
    expo = fg.exposure_dist(edges, 6)
    b = tmp_path / "pilot" / "blk"
    _jl(b / "calls" / "warmup.w6.jsonl", [
        {"kind": "call", "status": 200, "agent": a, "step": 3, "call": 0,
         "request": {"messages": _msgs(a, 3, {})}, "usage": {"prompt_tokens": 10}} for a in range(6)])
    (b / "sim_meta").mkdir(parents=True)
    (b / "sim_meta" / "warmup.w6.json").write_text(json.dumps(
        {"n_agents": 6, "seed_agent": 0, "first_step": 0,
         "follows": {"spec": "path", "list": [list(e) for e in edges]}}))
    branches = {"ctrl": -1, "b1": 1, "b2": 2, "b4": 4}
    arms = {"iso_int": list(branches), "near0_int": ["b1", "b2"], "far0_int": ["b1", "b4"]}
    t = 0.0
    for arm, brs in arms.items():
        for br in brs:
            k, sim = branches[br], f"{arm}.r0.{br}"
            (b / "sim_meta" / f"{sim}.json").write_text(json.dumps({"n_agents": 6, "seed_agent": k, "first_step": 4}))
            rows = []
            for st in (5, 6):
                for a in range(6):
                    seen = {s: f"rumour from {k}" for s in (5, 6) if k >= 0 and expo[k][a] != fg.INF
                            and 5 + expo[k][a] <= s}
                    ct = cached(arm, br, st)
                    rows.append({"kind": "call", "status": 200, "agent": a, "step": st, "call": 0,
                                 "request": {"messages": _msgs(a, st, seen)},
                                 "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": ct}}})
            _jl(b / "calls" / f"{sim}.jsonl", rows)
            _jl(b / "steps" / f"{sim}.jsonl", [{"sim": sim, "step": st, "n_llm": 6, "m_start": t + i * 10,
                                                "m_end": t + i * 10 + 10} for i, st in enumerate((5, 6))])
            if arm == "iso_int":
                t += 20
        if arm != "iso_int":
            t += 20
    return tmp_path / "pilot"


def test_group_reuse_end_to_end(tmp_path):
    def cached(arm, br, st):
        if arm == "iso_int":
            return 50
        return 80 if arm.startswith("near") else 55

    pilot = _pilot(tmp_path, cached)
    assert gr.main([str(pilot)]) == 0
    r = json.loads((pilot / "group_reuse.json").read_text())["blk"]
    assert r["graph"]["edges"] == 5
    # spread: distance d diverges at fork + d; with two LLM steps, distance 2+ never does
    sp = r["spread"]
    assert sp["0"]["diverged_by_+0"] == 1.0 and sp["0"]["mean_first_divergence"] == 0
    assert sp["1"]["diverged_by_+0"] == 0.0 and sp["1"]["diverged_by_+1"] == 1.0
    assert sp["2"]["never_diverged"] == sp["2"]["agent_branches"]
    assert sp["unreachable"]["never_diverged"] == sp["unreachable"]["agent_branches"]
    # offline: at the first step each branch has changed only its seed (4 of 6 agents identical
    # in both pairs); one step later the adjacent pair's audiences overlap and the far pair's do not
    off = r["offline"]
    assert off["pairs"]["b1-b2"]["seed_dist"] == 1 and off["pairs"]["b1-b4"]["seed_dist"] == 3
    st = {p: off["pairs"][p]["steps"] for p in ("b1-b2", "b1-b4")}
    assert st["b1-b2"]["5"]["identical"] == st["b1-b4"]["5"]["identical"] == 0.667
    assert st["b1-b2"]["6"]["identical"] == 0.5 > st["b1-b4"]["6"]["identical"] == 0.333
    assert off["per_grouping"]["near"]["gain"] > off["per_grouping"]["far"]["gain"]
    assert set(off["per_grouping"]) == {"near", "far"}
    # online: cross-branch tokens are the group arm's cached tokens over the isolated arm's
    on = r["online"]
    assert on["near"]["groups"] == [["b1", "b2"]] and on["far"]["groups"] == [["b1", "b4"]]
    assert on["near"]["cross_branch_tokens"] == 2 * 6 * 2 * 30
    assert on["far"]["cross_branch_tokens"] == 2 * 6 * 2 * 5
    assert on["near"]["same_work"] == 1.0 and on["far"]["same_work"] == 1.0
    assert on["near"]["seed_dist_sum"] == 1 and on["far"]["seed_dist_sum"] == 3
    assert on["near"]["iso_wall_s"] == 40.0 and on["near"]["wall_s"] == 20.0


def test_group_reuse_flags_changed_work(tmp_path):
    pilot = _pilot(tmp_path, lambda arm, br, st: 0)
    f = pilot / "blk" / "calls" / "near0_int.r0.b2.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[0]["request"]["messages"][0]["content"] = "something else"
    _jl(f, rows)
    gr.main([str(pilot)])
    r = json.loads((pilot / "group_reuse.json").read_text())["blk"]
    assert r["online"]["near"]["same_work"] < 1.0


def test_lcp():
    assert gr.lcp("abcdef", "abcxyz") == 3 and gr.lcp("", "a") == 0 and gr.lcp("same", "same") == 4


# ----------------------------------------------------------------------------- crossover subset reference

def _sim_steps(bdir, sim, spans):
    _jl(bdir / "steps" / f"{sim}.jsonl",
        [{"sim": sim, "step": st, "n_llm": 1, "m_start": s, "m_end": e} for st, (s, e) in spans.items()])
    _jl(bdir / "calls" / f"{sim}.jsonl",
        [{"kind": "call", "step": st, "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50}}}
         for st in spans])


def test_crossover_group_arm_against_its_own_branches(tmp_path):
    b = tmp_path / "blk"
    for i, br in enumerate(("ctrl", "b1", "b2", "b9")):
        _sim_steps(b, f"iso_int.r0.{br}", {5: (i * 20, i * 20 + 10), 6: (i * 20 + 10, i * 20 + 20)})
    _sim_steps(b, "near0_int.r0.b1", {5: (100, 112), 6: (112, 130)})
    _sim_steps(b, "near0_int.r0.b2", {5: (100, 111), 6: (111, 125)})
    t = crossover.block_table(str(b))
    row = t["arms"]["near0_int.r0"]["rows"][-1]
    assert row["seq_cum_s"] == 40.0  # b1 + b2 alone, not all four isolated branches
    assert row["con_cum_s"] == 30.0 and len(row["hit_seq"]) == 2
