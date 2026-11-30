"""CPU tests for schedule-aware eviction (MW_SGL_EVICT=schedule) in
bench/oasis_steptime/sglang_hooks/mw_prefetch.py: ScheduleModel's next-use distances,
ScheduleEvictionStrategy's ordering on a stand-in radix tree, node tagging and its wiring.
"""
import heapq
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if "mw_prefetch" in sys.modules:
    mw = sys.modules["mw_prefetch"]
else:
    _spec = importlib.util.spec_from_file_location(
        "mw_prefetch", ROOT / "bench" / "oasis_steptime" / "sglang_hooks" / "mw_prefetch.py")
    mw = importlib.util.module_from_spec(_spec)
    sys.modules["mw_prefetch"] = mw
    _spec.loader.exec_module(mw)


def rid(sim, step, agent, call=0, kind="call", seq=1):
    return f"{sim}.s{step}.a{agent}.c{call}.{kind}.{seq}"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def model(**env):
    clock = Clock()
    cfg = mw.Config({"MW_SGL_EVICT": "schedule", **env})
    return mw.ScheduleModel(cfg, clock), clock


def arrive(m, sim, step, agents, finish=True):
    """Calls of `agents` at `step`, in order; finished unless finish=False (still queued)."""
    for a in agents:
        m.on_enqueue(rid(sim, step, a))
        if finish:
            m.on_finish(rid(sim, step, a))


class Node:
    _n = 0

    def __init__(self, parent=None, t=0.0):
        Node._n += 1
        self.id, self.parent, self.last_access_time = Node._n, parent, t

    def __lt__(self, other):
        return self.last_access_time < other.last_access_time


def evict_order(strategy, leaves):
    heap = [(strategy.get_priority(n), n) for n in leaves]
    heapq.heapify(heap)
    return [heapq.heappop(heap)[1] for _ in range(len(heap))]


# ---------------- Config ----------------
def test_config_evict_values():
    assert mw.Config({}).evict == ""
    assert mw.Config({"MW_SGL_EVICT": "schedule"}).evict == "schedule"
    assert mw.Config({"MW_SGL_EVICT": "1"}).evict == "schedule"
    assert mw.Config({"MW_SGL_EVICT": "lru"}).evict == ""
    assert mw.Config({"MW_EV_STALE_S": "60"}).evict_stale_s == 60


# ---------------- ScheduleModel ----------------
def test_arrival_order_without_hints_is_cyclic_belady():
    m, _ = model()
    arrive(m, "s", 1, [0, 1, 2, 3])
    arrive(m, "s", 2, [0, 1])  # step 2 under way: 0 and 1 done, 2 and 3 still to call
    assert [m.distance("s", a) for a in range(4)] == [4, 5, 2, 3]


def test_later_calls_of_an_agent_in_the_same_step_keep_its_rank():
    m, _ = model()
    arrive(m, "s", 1, [2, 0, 1])
    m.on_enqueue(rid("s", 1, 2, call=1))  # agent 2's tool-call follow-up
    m.on_finish(rid("s", 1, 2, call=1))
    assert m.seen[("s", 2)] == (1, 0) and m.n["s"] == 3
    # next step assumed to repeat the arrival order 2, 0, 1
    assert [m.distance("s", a) for a in (2, 0, 1)] == [3, 4, 5]


def test_preprefill_and_unparsable_rids_are_ignored():
    m, _ = model()
    m.on_enqueue(rid("s", 1, 0, kind="preprefill"))
    m.on_enqueue("not-a-harness-rid")
    m.on_enqueue(None)
    assert m.seen == {} and m.distance("s", 0) is None


def test_hints_set_the_next_step_order():
    m, _ = model()
    m.on_hint({"sim": "s", "step": 2, "agents": [0, 1, 2, 3]})
    arrive(m, "s", 1, [0, 1, 2, 3])
    m.on_hint({"sim": "s", "step": 3, "agents": [3, 2, 1, 0]})
    arrive(m, "s", 2, [0, 1])
    # 2 and 3 still call in step 2 (positions 2, 3); 0 and 1 next call in step 3 at 3 and 2
    assert [m.distance("s", a) for a in range(4)] == [4 + 3, 4 + 2, 2, 3]


def test_hinted_sim_without_a_next_plan_has_no_next_use():
    m, _ = model()
    m.on_hint({"sim": "s", "step": 5, "agents": [0, 1]})
    arrive(m, "s", 5, [0, 1])  # the last step: no hint for step 6 was sent
    assert m.distance("s", 0) is None and m.distance("s", 1) is None


def test_agent_left_out_of_the_plan_has_no_next_use():
    m, _ = model()
    m.on_hint({"sim": "s", "step": 2, "agents": [1]})
    arrive(m, "s", 1, [0, 1])
    assert m.distance("s", 0) is None and m.distance("s", 1) == 1  # plan of one agent: N = 1


def test_stale_sims_have_no_next_use():
    m, clock = model(MW_EV_STALE_S="60")
    arrive(m, "s", 1, [0, 1])
    assert m.distance("s", 0) == 2
    clock.t += 61
    assert m.distance("s", 0) is None
    assert m.node_distance({("s", 0)}) is None  # the memo expires with time too


def test_branch_first_step_counts_for_the_warmup_prompts():
    m, _ = model()
    arrive(m, "w", 4, [0, 1, 2])  # the warm-up's last step
    m.on_hint({"sim": "b1", "step": 5, "agents": [0, 1, 2], "key_sim": "w"})
    # w was not hinted (arrival order says step 5 again: 3 + pos); b1's plan says position now
    assert [m.distance("w", a) for a in range(3)] == [0, 1, 2]
    arrive(m, "b1", 5, [0])
    # b1's agent 0 has its own prompt now: w's agent 0 falls back to w's own (arrival) estimate
    assert m.distance("w", 0) == 3 + 0 and m.distance("w", 1) == 1


def test_node_distance_takes_the_soonest_owner():
    m, _ = model()
    arrive(m, "s", 1, [0, 1, 2])
    assert m.node_distance({("s", 0), ("s", 2)}) == 3
    assert m.node_distance({("gone", 0)}) is None
    assert m.node_distance(None) is None


# ---------------- tagging and the strategy ----------------
def test_tag_path_stops_at_an_owner_already_present():
    root = Node()
    a = Node(root)
    b = Node(a)
    c = Node(a)
    assert mw.tag_path(b, ("s", 0), root) == 2
    assert mw.tag_path(c, ("s", 0), root) == 1  # a already has it
    assert mw.tag_path(c, ("s", 1), root) == 2
    assert a.mw_owners == {("s", 0), ("s", 1)} and not hasattr(root, "mw_owners")


def test_untagged_nodes_inherit_the_nearest_tagged_ancestor():
    root = Node()
    prompt = Node(root)
    tail = Node(prompt)  # outputs inserted below the prompt
    mw.tag_path(prompt, ("s", 3), root)
    assert mw.node_owners(tail, root) == {("s", 3)}
    assert mw.node_owners(Node(root), root) is None


def test_strategy_evicts_furthest_next_use_first_and_unknown_before_known():
    m, _ = model()
    arrive(m, "s", 1, [0, 1, 2, 3])
    arrive(m, "s", 2, [0, 1])  # distances 0:4 1:5 2:2 3:3
    root = Node()
    shared = Node(root)
    mw.tag_path(shared, ("s", 0), root)
    leaves = {}
    for a in range(4):  # LRU would evict agent 0 first (oldest access), the worst choice here
        leaves[a] = Node(shared, t=float(a))
        mw.tag_path(leaves[a], ("s", a), root)
    orphan = Node(root, t=99.0)  # an untagged request (no harness rid)
    st = mw.ScheduleEvictionStrategy(m, types.SimpleNamespace(root_node=root))
    order = evict_order(st, [leaves[a] for a in range(4)] + [orphan])
    assert order[0] is orphan
    assert [next(a for a, n in leaves.items() if n is x) for x in order[1:]] == [1, 0, 3, 2]
    assert st.get_priority(root) == (2,)
    assert st.get_priority(shared) > st.get_priority(leaves[1])  # shared prefix outlives every tail


def test_strategy_breaks_ties_with_the_fallback():
    m, _ = model()
    calls = []

    class FB:
        def get_priority(self, node):
            calls.append(node.id)
            return node.last_access_time

    root = Node()
    old, new = Node(root, t=1.0), Node(root, t=2.0)
    st = mw.ScheduleEvictionStrategy(m, types.SimpleNamespace(root_node=root), FB())
    assert evict_order(st, [new, old]) == [old, new] and calls


# ---------------- wiring ----------------
def _fresh_state(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("MW_SGL_HOOK_DIR", str(tmp_path))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(mw, "_state", {"pf": None, "f": None, "disabled": None, "model": None,
                                       "inited": False, "t_ev_state": 0.0})


def test_init_swaps_the_strategy_without_a_prefetcher(monkeypatch, tmp_path):
    _fresh_state(monkeypatch, tmp_path, MW_SGL_EVICT="schedule")
    monkeypatch.delenv("MW_SGL_PREFETCH", raising=False)
    lru = object()
    tree = types.SimpleNamespace(eviction_strategy=lru, root_node=Node())
    sched = types.SimpleNamespace(tree_cache=tree, tp_size=1, pp_size=1)
    assert mw._get(sched) is None
    assert isinstance(tree.eviction_strategy, mw.ScheduleEvictionStrategy)
    assert tree.eviction_strategy.fallback is lru and mw._model(sched) is not None
    log = next(tmp_path.iterdir()).read_text()
    assert '"kind": "evict_config"' in log and '"enabled": true' in log


def test_init_refuses_tensor_parallel(monkeypatch, tmp_path):
    _fresh_state(monkeypatch, tmp_path, MW_SGL_EVICT="schedule")
    lru = object()
    tree = types.SimpleNamespace(eviction_strategy=lru)
    mw._init(types.SimpleNamespace(tree_cache=tree, tp_size=2, pp_size=1))
    assert tree.eviction_strategy is lru and mw._state["model"] is None


def test_patch_radix_tags_prompts_and_splits_carry_owners(monkeypatch, tmp_path):
    _fresh_state(monkeypatch, tmp_path, MW_SGL_EVICT="schedule")
    root = Node()

    class RadixCache:
        def __init__(self):
            self.root_node = root

        def cache_unfinished_req(self, req, chunked=False):
            req.last_node = req.next_node  # the prompt's deepest node after insertion

        def cache_finished_req(self, req, is_insert=True):
            self.seen_last = req.last_node

        def _split_node(self, key, child, split_len):
            new = Node(child.parent)
            child.parent = new
            return new

    mod = types.SimpleNamespace(RadixCache=RadixCache)
    loaded = []
    mw.patch_radix(mod, loaded.append)
    assert any("cache_(un)finished_req" in x for x in loaded) and any("_split_node" in x for x in loaded)
    tree = RadixCache()
    tree.eviction_strategy = None
    mw._init(types.SimpleNamespace(tree_cache=tree, tp_size=1, pp_size=1))
    m = mw._state["model"]

    a = Node(root)
    leaf = Node(a)
    req = types.SimpleNamespace(rid=rid("s", 1, 4), next_node=leaf, last_node=None)
    tree.cache_unfinished_req(req)
    assert leaf.mw_owners == {("s", 4)} and a.mw_owners == {("s", 4)} and m.stats["tagged"] == 2
    tree.cache_finished_req(req)
    assert tree.seen_last is leaf
    mid = tree._split_node(None, leaf, 3)
    assert mid.mw_owners == {("s", 4)} and mid.mw_owners is not leaf.mw_owners
    assert m.stats["splits"] == 1
    # a request without a harness rid is left untagged
    other = Node(root)
    tree.cache_unfinished_req(types.SimpleNamespace(rid="x", next_node=other, last_node=None))
    assert not hasattr(other, "mw_owners")


def test_scheduler_patch_feeds_the_model(monkeypatch, tmp_path):
    _fresh_state(monkeypatch, tmp_path, MW_SGL_EVICT="schedule")
    monkeypatch.delenv("MW_SGL_PREFETCH", raising=False)
    calls = []

    class Scheduler:
        def process_input_requests(self, recv_reqs):
            calls.append(list(recv_reqs))

        def _add_request_to_queue(self, req, is_retracted=False):
            self.waiting_queue.append(req)

        def get_new_batch_prefill(self):
            return None

        def run_batch(self, batch):
            return "ok"

    mw.patch_scheduler(types.SimpleNamespace(Scheduler=Scheduler), lambda x: None)
    s = Scheduler()
    s.waiting_queue, s.tp_size, s.pp_size = [], 1, 1
    s.tree_cache = types.SimpleNamespace(eviction_strategy=None, root_node=Node())
    s.process_input_requests(["work", {"__mw__": "prefetch", "sim": "s", "step": 2, "agents": [1, 0]}])
    assert calls[-1] == ["work"]
    s._add_request_to_queue(types.SimpleNamespace(rid=rid("s", 1, 0)))
    s._add_request_to_queue(types.SimpleNamespace(rid=rid("s", 1, 1)))
    m = mw._state["model"]
    assert m.distance("s", 0) == 0 and m.distance("s", 1) == 0  # queued: needed now
    m.on_finish(rid("s", 1, 0))
    m.on_finish(rid("s", 1, 1))
    assert m.distance("s", 1) == 2 + 0 and m.distance("s", 0) == 2 + 1
    assert s.run_batch(types.SimpleNamespace(forward_mode=None)) == "ok"
    log = next(tmp_path.iterdir()).read_text()
    assert '"kind": "evict_state"' in log and '"kind": "hint"' in log


def test_harness_flags_map_evict():
    import ast
    src = ROOT / "bench" / "oasis_steptime" / "orchestrate.py"
    text = src.read_text()
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(f, ast.FunctionDef) and f.name == "harness_flags" for f in n.body))
    fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "harness_flags")
    fn.decorator_list = []
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(src), "exec"), ns)
    flags, env = ns["harness_flags"]({"schedule-policy": "lpm", "mw-evict": True, "mw-ev-stale-s": "120",
                                      "mw-prefetch": "observe"})
    assert flags == {"schedule-policy": "lpm"}
    assert env == {"MW_SGL_EVICT": "schedule", "MW_EV_STALE_S": "120", "MW_SGL_PREFETCH": "observe"}


# ---------------- queued calls (the job 62774205 failure) ----------------
def test_queued_and_running_calls_are_needed_now():
    """All agents of an OASIS step call at once. Arrival is not completion: until a call finishes,
    its prefix is needed now and must outlive every finished agent's prefix."""
    m, _ = model()
    m.on_hint({"sim": "s", "step": 6, "agents": list(range(4))})
    arrive(m, "s", 5, range(4))
    m.on_hint({"sim": "s", "step": 7, "agents": list(range(4))})
    arrive(m, "s", 6, range(4), finish=False)  # the whole step queued at once
    assert [m.distance("s", a) for a in range(4)] == [0, 0, 0, 0]
    m.on_finish(rid("s", 6, 1))
    m.on_finish(rid("s", 6, 3))
    assert [m.distance("s", a) for a in range(4)] == [0, 4 + 1, 0, 4 + 3]
    root = Node()
    leaves = {}
    for a in range(4):
        leaves[a] = Node(root, t=float(10 - a))  # LRU alone would evict agent 3, then 2
        mw.tag_path(leaves[a], ("s", a), root)
    st = mw.ScheduleEvictionStrategy(m, types.SimpleNamespace(root_node=root))
    order = [next(a for a, n in leaves.items() if n is x) for x in evict_order(st, list(leaves.values()))]
    assert order[:2] == [3, 1]  # finished ones first, furthest in the next step's order first


def test_retracted_request_requeued_counts_once_and_newer_steps_clear_old_calls():
    m, _ = model()
    m.on_enqueue(rid("s", 3, 0))
    m.on_enqueue(rid("s", 3, 0))  # retracted and re-queued under the same rid
    m.on_finish(rid("s", 3, 0))
    assert ("s", 0) not in m.waiting
    m.on_enqueue(rid("s", 3, 1))  # aborted: never finishes
    m.on_enqueue(rid("s", 4, 1))
    assert m.waiting[("s", 1)] == {(4, rid("s", 4, 1))}
    m.on_finish(rid("s", 4, 1))
    assert ("s", 1) not in m.waiting and m.stats["finished"] == 2


def test_cache_finished_req_marks_the_call_finished(monkeypatch, tmp_path):
    _fresh_state(monkeypatch, tmp_path, MW_SGL_EVICT="schedule")
    root = Node()

    class RadixCache:
        def __init__(self):
            self.root_node = root

        def cache_unfinished_req(self, req, chunked=False):
            pass

        def cache_finished_req(self, req, is_insert=True):
            pass

    mw.patch_radix(types.SimpleNamespace(RadixCache=RadixCache), lambda x: None)
    tree = RadixCache()
    tree.eviction_strategy = None
    mw._init(types.SimpleNamespace(tree_cache=tree, tp_size=1, pp_size=1))
    m = mw._state["model"]
    r = rid("s", 2, 7)
    m.on_enqueue(r)
    assert m.distance("s", 7) == 0
    tree.cache_finished_req(types.SimpleNamespace(rid=r, last_node=None))
    assert m.distance("s", 7) is not None and m.distance("s", 7) > 0


def test_horizon_gives_the_next_active_step():
    """Seeded activation: an agent skips steps; the horizon says when it acts next."""
    m, _ = model()
    m.on_hint({"sim": "s", "step": 1, "agents": [0, 1, 2, 3],
               "horizon": {"2": [0, 1], "3": [2], "4": [0, 2, 3], "5": [1]}})
    arrive(m, "s", 1, [0, 1, 2, 3])
    # distance = the calls of every step from the current one (step 1: 4) up to the agent's next,
    # plus its position there: 0, 1 at step 2; 2 at step 3 (after step 2's 2 calls); 3 at step 4
    assert [m.distance("s", a) for a in range(4)] == [4 + 0, 4 + 1, 4 + 2 + 0, 4 + 2 + 1 + 2]
    arrive(m, "s", 2, [0, 1])
    # 0 next at step 4 (after steps 2, 3: 2 + 1), 1 at step 5 (after steps 2-4: 2 + 1 + 3)
    assert m.distance("s", 0) == 3 + 0 and m.distance("s", 1) == 6 + 0
    assert m.distance("s", 2) == 2 + 0  # step 3 is next: after step 2's calls


def test_horizon_without_the_agent_means_no_next_use():
    m, _ = model()
    m.on_hint({"sim": "s", "step": 2, "agents": [0], "horizon": {"3": [0], "4": [0]}})
    arrive(m, "s", 1, [0, 1])
    assert m.distance("s", 1) is None and m.distance("s", 0) == 1  # step 1 (1 call seen), pos 0


def test_horizon_is_ignored_by_the_prefetcher_plan():
    m, _ = model()
    m.on_hint({"sim": "s", "step": 2, "agents": [0], "horizon": {"1": [5], "9": [1]}})
    assert sorted(m.plans["s"]) == [2, 9]  # a horizon step at or before `step` is dropped


def test_queued_calls_stay_needed_past_the_stale_timeout():
    """Review 2026-11-27: under lockstep a step's calls all arrive in the first seconds and can wait longer than
    MW_EV_STALE_S; their prefixes must keep priority 0."""
    m, clock = model(MW_EV_STALE_S="60")
    arrive(m, "s", 1, [0, 1], finish=False)
    clock.t += 61
    assert m.distance("s", 0) == 0 and m.distance("s", 1) == 0


def test_finishes_keep_a_sim_live():
    m, clock = model(MW_EV_STALE_S="60")
    arrive(m, "s", 1, [0, 1], finish=False)
    clock.t += 50
    m.on_finish(rid("s", 1, 0))
    clock.t += 50  # 100 s since its last arrival, 50 s since a finish
    assert m.distance("s", 0) == 2


def test_lockstep_peer_activity_at_the_same_step_keeps_an_idle_branch_live():
    m, clock = model(MW_EV_STALE_S="60")
    arrive(m, "a", 1, [0, 1])            # branch a is done with step 1 and waits at the barrier
    arrive(m, "b", 1, [0, 1], finish=False)
    clock.t += 55
    m.on_finish(rid("b", 1, 0))          # branch b still working on step 1
    clock.t += 30                        # a idle 85 s, b active 30 s ago at a's step
    assert m.distance("a", 0) == 2
    clock.t += 61                        # nobody at step 1 active for 91 s
    assert m.distance("a", 0) is None


def test_a_branch_left_behind_at_an_earlier_step_goes_stale():
    m, clock = model(MW_EV_STALE_S="60")
    arrive(m, "a", 1, [0, 1])
    clock.t += 61
    arrive(m, "b", 2, [0, 1])            # others moved on to step 2; a never came back
    assert m.distance("a", 0) is None
