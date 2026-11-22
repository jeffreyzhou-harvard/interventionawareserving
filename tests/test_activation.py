"""Seeded per-step activation (run_sim.active_agents): same schedule in every branch."""
import ast
import hashlib
import json
import random
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "bench" / "oasis_steptime" / "run_sim.py"


def load():
    """active_agents without importing run_sim (it needs OASIS and camel)."""
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "active_agents")
    ns = {"random": random, "instrument": type("I", (), {"key_int": staticmethod(
        lambda *p: int.from_bytes(hashlib.sha256(json.dumps(p).encode()).digest()[:8], "big"))})}
    exec(compile(ast.Module([fn], []), str(SRC), "exec"), ns)
    return ns["active_agents"]


def test_full_activation_is_every_agent():
    assert load()(list(range(5)), 3, 1.0, 7) == [0, 1, 2, 3, 4]


def test_schedule_depends_on_seed_and_step_only():
    f, order = load(), list(range(1000))
    a, b = f(order, 4, 0.1, 7), f(order, 4, 0.1, 7)
    assert a == b and a == sorted(a)
    assert f(order, 5, 0.1, 7) != a and f(order, 4, 0.1, 8) != a
    assert 60 < len(a) < 140  # about 100 of 1000


def test_key_int_matches_instrument():
    src = (SRC.parent / "instrument.py").read_text()
    assert 'hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big"' in src
