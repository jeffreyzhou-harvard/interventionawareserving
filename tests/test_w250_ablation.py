"""The w250 ablation plans (make_w250_ablation.py) and the rounds item's flush setting (orchestrate.py). CPU only."""
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "bench" / "oasis_steptime"
sys.path.insert(0, str(H))
import make_w250_ablation as MA  # noqa: E402
import orchestrate as O  # noqa: E402

LABELS = ("name", "_doc")


def load(name):
    return json.loads((H / "plans" / "w250" / f"{name}.json").read_text())


def strip(plan):
    return {k: v for k, v in plan.items() if k not in LABELS}


def run_item(plan):
    return plan["blocks"][0]["items"][-1]


@pytest.mark.parametrize("stub", ["", "_stub"])
def test_committed_plans_are_what_the_generator_writes(stub):
    seq, fullsys = load(f"full{stub}_s0"), load(f"fullsys{stub}_s0")
    for s, configs in MA.SETS.items():
        for i, (label, cfg) in enumerate(configs):
            got = load(f"abl_{s}{stub}_s{i}")
            assert strip(got) == strip(MA.plan(label, cfg, seq, fullsys)), (s, i)
            assert got["name"].endswith(label)


def test_seq_keep_is_the_baseline_plus_the_flush_setting():
    base, got = load("full_s0"), load("abl_a_s0")
    assert run_item(got).pop("flush") == "first"
    assert strip(got) == strip(base)


def test_all_sys_is_the_optimized_run():
    assert strip(load("abl_b_s2")) == strip(load("fullsys_s0")) == strip(load("abl_b_s3"))


def test_concurrent_plans_differ_from_the_optimized_run_only_in_the_three_mechanisms():
    ref = load("fullsys_s0")
    seen = set()
    for name in ("abl_a_s1", "abl_a_s2", "abl_a_s3", "abl_b_s0", "abl_b_s1", "abl_b_s2"):
        got = load(name)
        item, server = run_item(got), got["blocks"][0]["server"]
        evpf = server.get("mw-evict") == "schedule"
        assert server["mw-prefetch"] == ("both" if evpf else "observe")
        assert server["mw-load-wait-forward"] is True and got["server"]["cuda-graph-max-bs"] == 256
        seen.add((item["dispatch"], item["memo"], evpf))
        # with the three mechanisms put back, the plan is the optimized run's
        item.update(dispatch="agent", memo="on")
        server.update({"mw-prefetch": "both", "mw-evict": "schedule"})
        assert strip(got) == strip(ref), name
    assert seen == {("fcfs", "off", False), ("agent", "off", False), ("fcfs", "on", False), ("fcfs", "off", True),
                    ("agent", "on", False), ("agent", "on", True)}


def test_every_plan_runs_the_same_work():
    plans = [load(f"abl_{s}_s{i}") for s in "ab" for i in range(4)]
    for key in ("branches", "client", "steps", "warmup_steps", "worlds", "model", "profiles"):
        assert all(p[key] == plans[0][key] for p in plans), key
    assert all(run_item(p)["branches"] == list(plans[0]["branches"]) and len(p["branches"]) == 63 for p in plans)


class FakeRunner:
    """Enough of orchestrate.Runner for run_rounds: every client finishes its branch in one segment."""

    def __init__(self, out, steps=2, fork=6):
        self.out, self.plan, self.spbs, self.t0 = str(out), {"steps": steps}, None, 0.0
        self.a = SimpleNamespace(deadline_s=None)
        self.phases, self.flushed, self.last = io.StringIO(), 0, fork + steps
        os.makedirs(self.snap_dir("w"))
        with open(os.path.join(self.snap_dir("w"), "snapshot.json"), "w") as f:
            json.dump({"next_step": fork}, f)

    def snap_dir(self, world):
        return os.path.join(self.out, "worlds", world, "snap")

    def flush(self, server):
        self.flushed += 1
        return {"ok": True}

    def client_cmd(self, item, world, sim, branch, mode, bdir, proxy):
        return ["client", sim]

    def spawn(self, cmd, log, role, cpus, cwd=None):
        ck = cmd[cmd.index("--checkpoint-dir") + 1]
        os.makedirs(ck, exist_ok=True)
        with open(os.path.join(ck, "latest.json"), "w") as f:
            json.dump({"step": self.last}, f)
        return SimpleNamespace(wait=lambda: 0)


@pytest.mark.parametrize("flush,expected", [(None, 3), ("each", 3), ("first", 1)])
def test_rounds_flush_setting(tmp_path, flush, expected):
    r = FakeRunner(tmp_path)
    item = {"do": "rounds", "name": "iso_int", "world": "w", "branches": ["ctrl", "b3", "b7"], "round_steps": 2}
    if flush:
        item["flush"] = flush
    res = O.Runner.run_rounds(r, item, {"id": "lru"}, str(tmp_path / "lru"), "proxy", "server", {"clients": []})
    assert res["ok"] and res["segments"] == 3 and res["stopped"] == "done"
    assert r.flushed == expected
    recs = [json.loads(line) for line in r.phases.getvalue().splitlines()]
    assert [len(x["flushes"]) for x in recs] == ([1, 1, 1] if expected == 3 else [1, 0, 0])


def test_rounds_rejects_an_unknown_flush_setting(tmp_path):
    item = {"do": "rounds", "name": "iso_int", "world": "w", "branches": ["ctrl"], "flush": "none"}
    with pytest.raises(ValueError):
        O.Runner.run_rounds(FakeRunner(tmp_path), item, {"id": "lru"}, str(tmp_path / "lru"), "p", "s", {"clients": []})
