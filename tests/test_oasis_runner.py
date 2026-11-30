"""bench/oasis_steptime/crossover.py and the --arms/--blocks parsers of scripts/modal_oasis.py."""
import importlib.util
import json
import sys

import pytest

from tests.conftest import ROOT


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


crossover = _load("crossover", ROOT / "bench" / "oasis_steptime" / "crossover.py")


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _sim_steps(bdir, sim, spans):
    _write(bdir / "steps" / f"{sim}.jsonl",
           [{"sim": sim, "step": st, "n_llm": 1, "m_start": s, "m_end": e} for st, (s, e) in spans.items()])
    _write(bdir / "calls" / f"{sim}.jsonl",
           [{"kind": "call", "step": st, "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 50}}}
            for st in spans])


def test_crossover_separates_repeats_and_skips_warmup(tmp_path):
    b = tmp_path / "blk"
    _sim_steps(b, "warmup.w30", {1: (0, 1), 2: (1, 2)})
    _sim_steps(b, "iso_int.r0.ctrl", {5: (0, 10), 6: (10, 20)})
    _sim_steps(b, "iso_int.r0.b1", {5: (20, 30), 6: (30, 40)})
    for rep, t0 in (("r0", 100), ("r1", 200)):  # two repeats of a concurrent arm
        _sim_steps(b, f"k2_int.{rep}.ctrl", {5: (t0, t0 + 12), 6: (t0 + 12, t0 + 30)})
        _sim_steps(b, f"k2_int.{rep}.b1", {5: (t0, t0 + 11), 6: (t0 + 11, t0 + 25)})
    crossover.DROPPED.clear()
    t = crossover.block_table(str(b))
    assert set(t["arms"]) == {"k2_int.r0", "k2_int.r1"}
    for arm in t["arms"].values():
        assert arm["layout"] == "overlapping"
        assert arm["branches"] == ["b1", "ctrl"]
        last = arm["rows"][-1]
        assert last["seq_cum_s"] == 40.0 and last["con_cum_s"] == 30.0 and last["ratio"] == 0.75
        assert last["hit_con"] == [0.5, 0.5]


def test_crossover_keeps_only_the_last_restarted_run(tmp_path):
    p = tmp_path / "x.jsonl"
    _write(p, [{"step": 5}, {"step": 6}, {"step": 5}, {"step": 6}, {"step": 7}])
    crossover.DROPPED.clear()
    assert [r["step"] for r in crossover._last_run(str(p))] == [5, 6, 7]
    assert crossover.DROPPED["x"] == 2


@pytest.fixture(scope="module")
def modal_oasis():
    pytest.importorskip("modal")
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        return _load("modal_oasis", ROOT / "scripts" / "modal_oasis.py")
    finally:
        sys.path.remove(str(ROOT / "scripts"))


def test_parse_arms(modal_oasis):
    items = modal_oasis._parse_arms(
        "k2warm_int=staggered;stagger=1;flush=none;rewarm|iso_int=sequential;flush=each|k2_int=concurrent;repeat=2",
        ["ctrl", "b1"], "w30")
    assert [i["name"] for i in items] == ["k2warm_int", "iso_int", "k2_int"]
    w = items[0]
    assert (w["layout"], w["stagger_steps"], w["flush"], w["rewarm"]) == ("staggered", 1, "none", True)
    assert items[1]["flush"] == "each" and items[2]["repeat"] == 2 and items[2]["flush"] == "before"
    with pytest.raises(SystemExit):
        modal_oasis._parse_arms("k2_int=concurrent", ["ctrl"], "w")  # no iso* sequential arm
    with pytest.raises(SystemExit):
        modal_oasis._parse_arms("iso_int;flush=sometimes", ["ctrl"], "w")
    with pytest.raises(SystemExit):
        modal_oasis._parse_arms("iso_int=parallel", ["ctrl"], "w")


def test_parse_blocks_and_flags(modal_oasis):
    assert modal_oasis._parse_flags("--a-flag, other=3") == {"a-flag": True, "other": "3"}
    blocks = modal_oasis._parse_blocks("lru;mru:radix-eviction-policy=mru,schedule-policy=lpm")
    assert blocks == [{"id": "lru", "server": {}},
                      {"id": "mru", "server": {"radix-eviction-policy": "mru", "schedule-policy": "lpm"}}]
    assert modal_oasis._parse_blocks("") == [{"id": "fcfs", "server": {}}]
    with pytest.raises(SystemExit):
        modal_oasis._parse_blocks("a;a")
    with pytest.raises(SystemExit):
        modal_oasis._parse_blocks("a/b:x=1")
