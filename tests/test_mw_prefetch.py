"""CPU tests for the scheduling logic of bench/oasis_steptime/sglang_hooks/mw_prefetch.py.

FakeOps stands in for the HiRadixCache: every agent's prompt is one cached prefix that is either
on the device or only in host memory; a load moves it to the device, locks it and returns an op
that finishes when the test says so.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "mw_prefetch", ROOT / "bench" / "oasis_steptime" / "sglang_hooks" / "mw_prefetch.py")
mw = importlib.util.module_from_spec(_spec)
sys.modules["mw_prefetch"] = mw
_spec.loader.exec_module(mw)


class Node:
    def __init__(self, name, n, on_device):
        self.name, self.n, self.on_device, self.lock = name, n, on_device, 0


class FakeOps:
    def __init__(self, size=1000, free=1000):
        self.size, self.free = size, free
        self.nodes = {}       # first token id -> Node
        self.ops = []
        self.gpu_waits = []
        self.matches = 0

    def add(self, first_token, n, on_device):
        node = Node(first_token, n, on_device)
        self.nodes[first_token] = node
        if on_device:
            self.free -= n
        return node

    def pool_size(self):
        return self.size

    def free_tokens(self):
        return self.free

    def evictable_tokens(self):
        return sum(x.n for x in self.nodes.values() if x.on_device and x.lock == 0)

    def match(self, ids, extra_key):
        self.matches += 1
        node = self.nodes.get(ids[0])
        if node is None:
            return {"host_len": 0, "device_len": 0, "last_host_node": None, "last_device_node": None}
        return {"host_len": 0 if node.on_device else node.n, "device_len": node.n if node.on_device else 0,
                "last_host_node": node, "last_device_node": node}

    def load(self, node, n):
        if self.free < n:
            return None
        self.free -= n
        node.on_device = True
        node.lock += 1
        op = {"id": len(self.ops) + 1, "done": False, "node": node}
        self.ops.append(op)
        return op, n

    def pin(self, node):
        node.lock += 1
        return node.n if node.lock == 1 else 0

    def unpin(self, node):
        assert node.lock > 0
        node.lock -= 1

    def op_done(self, op):
        return op["done"]

    def op_wait_cpu(self, op):
        op["done"] = True

    def op_id(self, op):
        return op["id"]

    def op_ms(self, op):
        return 1.0

    def gpu_wait(self, ops):
        self.gpu_waits.append([o["id"] for o in ops])


class Req:
    def __init__(self, rid, ids):
        self.rid, self.origin_input_ids, self.output_ids, self.extra_key = rid, ids, [], None
        self.prefix_indices = []


class Batch:
    def __init__(self, reqs=()):
        self.reqs = list(reqs)


class Sched:
    def __init__(self):
        self.waiting_queue = []
        self.running_batch = Batch()


def cfg(**kw):
    env = {"MW_SGL_PREFETCH": "both", "MW_PF_MIN_TOKENS": "10", "MW_PF_RESERVE": "0.0",
           "MW_PF_MAX_PINNED": "1.0", "MW_PF_RECHECK_TICKS": "0", "MW_PF_WINDOW": "8",
           "MW_PF_LOOKAHEAD": "8"}
    env.update({k: str(v) for k, v in kw.items()})
    return mw.Config(env)


def rid(sim, step, agent, seq=1):
    return f"{sim}.s{step}.a{agent}.c0.call.{seq}"


def prompt(agent):
    return [1000 + agent] + [7] * 50


def make(**kw):
    sched, ops, log = Sched(), FakeOps(), []
    pf = mw.Prefetcher(sched, ops, cfg(**kw), log.append)
    return sched, ops, pf, log


def test_parse_rid_handles_dotted_sims_and_rejects_others():
    assert mw.parse_rid("k2_int.r0.b1.s12.a7.c0.call.345") == ("k2_int.r0.b1", 12, 7, "call")
    assert mw.parse_rid("warmup.w0.s3.a0.c2.preprefill.9") == ("warmup.w0", 3, 0, "preprefill")
    assert mw.parse_rid("calib.other.17") is None
    assert mw.parse_rid(None) is None


def test_config_modes():
    assert mw.Config({"MW_SGL_PREFETCH": "1"}).mode == "both"
    assert mw.Config({"MW_SGL_PREFETCH": "queue"}).queue and not mw.Config({"MW_SGL_PREFETCH": "queue"}).hints
    assert mw.Config({"MW_SGL_PREFETCH": "nope"}).mode == ""
    obs = mw.Config({"MW_SGL_PREFETCH": "observe"})
    assert obs.mode == "observe" and not obs.queue and not obs.hints


def test_observe_mode_logs_sync_loads_and_never_pins():
    sched, ops, pf, log = make(MW_SGL_PREFETCH="observe")
    ops.add(1000, 100, on_device=False)
    r = Req(rid("s", 4, 0), prompt(0))
    sched.waiting_queue = [r]
    pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 5, "agents": [0]})
    pf.tick()
    assert not pf.pins and not pf.plans and ops.matches == 0
    pf.on_sync_load(r.rid, 100)
    pf.on_admitted([r])
    assert [x["sync_load_tokens"] for x in log if x["kind"] == "admit"] == [100]


def test_hint_prefetches_host_prefixes_in_schedule_order_after_each_agent_is_done():
    sched, ops, pf, log = make(MW_PF_WINDOW=2)
    for a in range(4):  # step 3 prompts seen; agents 0, 1, 3 evicted to host, agent 2 on device
        pf.on_enqueue(Req(rid("s", 3, a), prompt(a)))
        ops.add(1000 + a, 100, on_device=(a == 2))
    sched.running_batch = Batch([Req(rid("s", 3, 0), prompt(0))])  # agent 0 still running
    assert pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 4, "agents": [0, 1, 2, 3]})
    pf.tick()
    # agent 0 skipped (running), then 1 loaded and 2 protected: window of 2 full
    assert [t for t in pf.pins] == [("agent", "s", 1), ("agent", "s", 2)]
    assert pf.pins[("agent", "s", 1)].op is not None and pf.pins[("agent", "s", 2)].op is None
    assert ops.nodes[1003].on_device is False
    # agent 1's step-4 request arrives and is admitted: its pin goes, the window moves to 3
    ops.ops[0]["done"] = True
    r1 = Req(rid("s", 4, 1), prompt(1))
    pf.on_enqueue(r1)
    pf.on_admitted([r1])
    assert ("agent", "s", 1) not in pf.pins and ops.nodes[1001].lock == 0
    adm = [x for x in log if x["kind"] == "admit"][-1]
    assert adm["pinned"] and adm["pin_done"]
    sched.running_batch = Batch()
    pf.tick()
    assert ("agent", "s", 0) in pf.pins and ("agent", "s", 3) not in pf.pins  # window 2: 0 and 2
    assert ops.nodes[1000].on_device


def test_hints_wait_while_requests_are_queued():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="hints")
    pf.on_enqueue(Req(rid("s", 3, 5), prompt(5)))
    ops.add(1005, 100, on_device=False)
    pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 4, "agents": [5]})
    sched.waiting_queue = [Req(rid("other", 9, 1), [1, 2, 3])]
    pf.tick()
    assert not pf.pins
    sched.waiting_queue = []
    pf.tick()
    assert ("agent", "s", 5) in pf.pins


def test_branch_first_step_uses_the_warmup_prompts():
    sched, ops, pf, _ = make()
    pf.on_enqueue(Req(rid("warmup.w0", 3, 2), prompt(2)))
    ops.add(1002, 100, on_device=False)
    pf.on_recv({"__mw__": "prefetch", "sim": "iso.r0.b1", "step": 5, "agents": [2], "key_sim": "warmup.w0"})
    pf.tick()
    assert ("agent", "iso.r0.b1", 2) in pf.pins and ops.nodes[1002].on_device


def test_queue_lookahead_loads_waiting_requests_in_admission_order_within_budget():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue", MW_PF_LOOKAHEAD=3)
    ops.free = 250
    reqs = [Req(rid("s", 4, a), prompt(a)) for a in range(4)]
    for a in range(4):
        ops.add(1000 + a, 100, on_device=False)
    sched.waiting_queue = list(reqs)
    pf.tick()
    # room for two 100-token loads (250 free, reserve 0); the third does not fit, the fourth is
    # past the lookahead
    assert [t[1] for t in pf.pins] == [reqs[0].rid, reqs[1].rid]


def test_reserve_and_pinned_cap_block_loads():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue", MW_PF_RESERVE=0.95)
    ops.add(1000, 100, on_device=False)
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    assert not pf.pins  # 1000 free - 100 < 950 reserve
    sched2, ops2, pf2, _ = make(MW_SGL_PREFETCH="queue", MW_PF_MAX_PINNED=0.05)
    ops2.add(1000, 100, on_device=False)
    sched2.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf2.tick()
    assert not pf2.pins  # 100 > 5% of 1000


def test_extend_batches_wait_for_copies_in_flight_and_decode_batches_do_not():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue")
    ops.add(1000, 100, on_device=False)
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    pf.before_run(is_extend=False)
    assert ops.gpu_waits == []
    pf.before_run(is_extend=True)
    assert ops.gpu_waits == [[1]]
    ops.ops[0]["done"] = True
    pf.before_run(is_extend=True)
    assert ops.gpu_waits == [[1]]


def test_release_of_an_unfinished_copy_is_deferred_until_it_completes():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue")
    node = ops.add(1000, 100, on_device=False)
    r = Req(rid("s", 4, 0), prompt(0))
    sched.waiting_queue = [r]
    pf.tick()
    sched.waiting_queue = []
    pf.on_admitted([r])
    assert not pf.pins and node.lock == 1 and len(pf.draining) == 1  # copy still running
    pf.before_run(is_extend=True)
    assert ops.gpu_waits == [[1]]  # the admitted request's prefill waits for it on the GPU
    ops.ops[0]["done"] = True
    pf.tick()
    assert node.lock == 0 and not pf.draining


def test_valve_releases_pins_not_for_the_queue_head():
    sched, ops, pf, log = make()
    for a in range(3):
        pf.on_enqueue(Req(rid("s", 3, a), prompt(a)))
        ops.add(1000 + a, 100, on_device=False)
    pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 4, "agents": [0, 1, 2]})
    pf.tick()
    assert len(pf.pins) == 3
    for op in ops.ops:
        op["done"] = True
    head = Req(rid("x", 1, 9), [5, 5, 5])
    sched.waiting_queue = [head]
    pf.on_prefill_none()
    assert not pf.pins and all(n.lock == 0 for n in ops.nodes.values())
    assert any(x["kind"] == "valve" for x in log)
    pf.tick()
    assert not pf.pins  # cooldown


def test_superseded_plan_releases_old_pins_and_stale_hints_skip_arrived_agents():
    sched, ops, pf, _ = make()
    pf.on_enqueue(Req(rid("s", 3, 0), prompt(0)))
    ops.add(1000, 100, on_device=False)
    pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 4, "agents": [0]})
    pf.tick()
    ops.ops[0]["done"] = True
    assert ("agent", "s", 0) in pf.pins
    pf.on_enqueue(Req(rid("s", 4, 0), prompt(0)))  # arrived but never admitted
    pf.on_recv({"__mw__": "prefetch", "sim": "s", "step": 5, "agents": [0]})
    assert ("agent", "s", 0) not in pf.pins
    pf.tick()
    assert ("agent", "s", 0) in pf.pins and pf.pins[("agent", "s", 0)].step == 5


def test_recheck_limits_repeated_matching():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue", MW_PF_RECHECK_TICKS=5)
    ops.add(1000, 100, on_device=True)  # nothing to load
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    for _ in range(5):
        pf.tick()
    assert ops.matches == 1
    pf.tick()
    assert ops.matches == 2


def test_sync_loads_are_attributed_to_the_admitted_request():
    sched, ops, pf, log = make()
    r = Req(rid("s", 4, 0), prompt(0))
    pf.on_sync_load(r.rid, 300)
    pf.on_admitted([r])
    pf.on_admitted([r])  # a chunked prefill comes back: logged once
    adm = [x for x in log if x["kind"] == "admit"]
    assert len(adm) == 1 and adm[0]["sync_load_tokens"] == 300 and adm[0]["pinned"] is False


def test_foreign_objects_pass_through():
    _, _, pf, _ = make()
    assert pf.on_recv({"other": 1}) is False
    assert pf.on_recv("x") is False


def test_harness_flags_split():
    spec = importlib.util.spec_from_file_location("orch_mod", ROOT / "bench" / "oasis_steptime" / "orchestrate.py")
    src = spec.origin
    text = open(src).read()
    assert "def harness_flags" in text
    ns = {}
    # exec only the static method body via a tiny shim (orchestrate imports nothing heavy at top,
    # but running its module would need the plan machinery)
    import ast
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and any(
        isinstance(f, ast.FunctionDef) and f.name == "harness_flags" for f in n.body))
    fn = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "harness_flags")
    fn.decorator_list = []
    exec(compile(ast.Module(body=[fn], type_ignores=[]), src, "exec"), ns)
    flags, env = ns["harness_flags"]({"schedule-policy": "lpm", "mw-prefetch": True, "mw-pf-lookahead": "16"})
    assert flags == {"schedule-policy": "lpm"}
    assert env == {"MW_SGL_PREFETCH": "both", "MW_PF_LOOKAHEAD": "16"}
    with pytest.raises(RuntimeError):
        ns["harness_flags"]({"mw-bogus": 1})


def test_scheduler_patch_wiring(monkeypatch, tmp_path):
    """patch_scheduler on a stand-in Scheduler: hints are filtered out of the request stream,
    enqueue / admission / run_batch / idle reach the Prefetcher, and the originals still run."""
    import types
    calls = []

    class FM:
        def __init__(self, ext):
            self.ext = ext

        def is_extend(self):
            return self.ext

        def is_mixed(self):
            return False

    class Scheduler:
        def process_input_requests(self, recv_reqs):
            calls.append(("process", list(recv_reqs)))

        def _add_request_to_queue(self, req, is_retracted=False):
            self.waiting_queue.append(req)

        def get_new_batch_prefill(self):
            if not self.waiting_queue:
                return None
            b = types.SimpleNamespace(reqs=self.waiting_queue[:1])
            self.waiting_queue = self.waiting_queue[1:]
            return b

        def run_batch(self, batch, pp_proxy_tensors=None):
            calls.append(("run", batch.forward_mode.ext))
            return "result"

        def self_check_during_idle(self):
            calls.append(("idle",))

    mod = types.SimpleNamespace(Scheduler=Scheduler)
    loaded = []
    monkeypatch.setenv("MW_SGL_PREFETCH", "both")
    monkeypatch.setenv("MW_SGL_HOOK_DIR", str(tmp_path))
    monkeypatch.setenv("MW_PF_MIN_TOKENS", "10")
    monkeypatch.setenv("MW_PF_RESERVE", "0")
    ops = FakeOps()
    monkeypatch.setattr(mw, "SGLangTreeOps", lambda sched: ops)
    monkeypatch.setattr(mw, "_state", {"pf": None, "f": None, "disabled": None})
    mw.patch_scheduler(mod, loaded.append)
    assert loaded

    s = Scheduler()
    s.waiting_queue, s.running_batch = [], Batch()
    s.enable_hierarchical_cache, s.tp_size, s.pp_size = True, 1, 1
    s.tree_cache = types.SimpleNamespace(cache_controller=types.SimpleNamespace(write_policy="write_through",
                                                                                 io_backend="kernel"))
    hint = {"__mw__": "prefetch", "sim": "s", "step": 4, "agents": [0]}
    s.process_input_requests(["work", hint])
    assert calls[-1] == ("process", ["work"])
    pf = mw._state["pf"]
    assert pf is not None and "s" in pf.plans

    ops.add(1000, 100, on_device=False)
    s._add_request_to_queue(Req(rid("s", 3, 0), prompt(0)))  # a late step-3 call: queue lookahead
    s.run_batch(types.SimpleNamespace(forward_mode=FM(False)))
    assert ("rid", rid("s", 3, 0)) in pf.pins and calls[-1] == ("run", False)
    b = s.get_new_batch_prefill()
    assert b is not None and not pf.pins and len(pf.draining) == 1  # admitted; copy still running
    ops.ops[0]["done"] = True
    s.self_check_during_idle()
    assert calls[-1] == ("idle",) and not pf.draining
    # the queue pin is gone; the idle tick then applied the step-4 hint: agent 0's prefix (now on
    # the device) is pinned for its next call
    assert list(pf.pins) == [("agent", "s", 0)] and ops.nodes[1000].lock == 1
    log = (tmp_path / next(p.name for p in tmp_path.iterdir() if p.name.startswith("prefetch_"))).read_text()
    assert '"kind": "config"' in log and '"kind": "admit"' in log


def test_queue_pin_of_an_aborted_request_is_released():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue")
    node = ops.add(1000, 100, on_device=False)
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    ops.ops[0]["done"] = True
    sched.waiting_queue = []  # aborted: left the queue without being admitted
    pf.tick()
    assert not pf.pins and node.lock == 0


class TensorLike(list):
    """SGLang's Req.prefix_indices is a torch tensor: it has len() but no truth value."""

    def __bool__(self):
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")


def test_admission_with_tensor_prefix_indices_releases_every_pin():
    """Regression (Cannon job 62766574): `prefix_indices or []` raised on a tensor, which aborted
    on_admitted after the first request of a batch and left the other requests' pins held."""
    sched, ops, pf, log = make(MW_SGL_PREFETCH="queue")
    reqs = []
    for a in range(3):
        ops.add(1000 + a, 100, on_device=False)
        r = Req(rid("s", 3, a), prompt(a))
        r.prefix_indices = TensorLike([0] * (5 + a))
        reqs.append(r)
        sched.waiting_queue.append(r)
    pf.tick()
    assert len(pf.pins) == 3
    for op in ops.ops:
        op["done"] = True
    sched.waiting_queue = []
    pf.on_admitted(reqs)
    assert not pf.pins
    admits = [r for r in log if r["kind"] == "admit"]
    assert [r["prefix_tokens"] for r in admits] == [5, 6, 7]


def test_chunked_prefill_keeps_its_room():
    """Job 63161490: a queue pin taken during a long chunked prefill left the next chunk no room."""
    sched, ops, pf, log = make(MW_SGL_PREFETCH="queue")
    ops.free = 300
    long = Req(rid("s", 4, 9), [9] * 1000)
    long.prefix_indices = [0] * 600  # 400 tokens still to prefill
    sched.chunked_req = long
    sched.chunked_prefill_size = 256
    ops.add(1000, 100, on_device=False)  # a queued agent's prefix, host only
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    assert not pf.pins  # 300 free - 100 - 400 still needed < 0: no pin
    sched.chunked_req = None
    pf.tick()
    assert len(pf.pins) == 1  # without the chunk the pin fits


def test_before_prefill_releases_pins_when_the_next_chunk_does_not_fit():
    sched, ops, pf, log = make(MW_SGL_PREFETCH="queue")
    ops.free = 150
    ops.add(1000, 100, on_device=False)
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    assert len(pf.pins) == 1 and ops.free == 50  # copy still in flight
    long = Req(rid("s", 4, 9), [9] * 1000)
    long.prefix_indices = [0] * 500
    sched.chunked_req, sched.chunked_prefill_size = long, 256
    pf.before_prefill()  # 50 free + 0 evictable < 256: release, waiting for the copy
    assert not pf.pins and not pf.draining
    assert all(n.lock == 0 for n in ops.nodes.values())
    assert ops.free + ops.evictable_tokens() >= 150
    assert any(x["kind"] == "valve" and x.get("why") == "chunk" for x in log)


def test_before_prefill_keeps_pins_when_the_chunk_fits():
    sched, ops, pf, _ = make(MW_SGL_PREFETCH="queue")
    ops.add(1000, 100, on_device=False)
    sched.waiting_queue = [Req(rid("s", 4, 0), prompt(0))]
    pf.tick()
    long = Req(rid("s", 4, 9), [9] * 1000)
    long.prefix_indices = [0] * 900
    sched.chunked_req, sched.chunked_prefill_size = long, 256
    pf.before_prefill()  # 100 still needed, 900 free
    assert len(pf.pins) == 1
