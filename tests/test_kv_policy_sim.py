"""kv_policy_sim.simulate: vLLM's free-queue order, shared in-flight blocks, and the policies' ordering."""
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication" / "mac"))
import kv_policy_sim as ks  # noqa: E402


def req(blocks, t0, t1, opening=0, extra=0, run="r"):
    return ks.Req(run, t0, t1, list(blocks), len(blocks) * ks.BLOCK, extra, opening, None)


A = ["a1", "a2", "a3", "a4"]
FILL = [req([f"f{n}{k}" for k in range(4)], 10 + 2 * n, 11 + 2 * n) for n in range(2)]


def test_vllm_evicts_in_free_order_and_keep_opening_retains_the_opening():
    reqs = [req(A, 0, 1, opening=2)] + FILL + [req(["a1", "a2", "x3", "x4"], 20, 21, opening=2)]
    assert ks.simulate(reqs, 8, "vllm")[0][-1] == 0
    assert ks.simulate(reqs, 8, "keep-opening")[0][-1] == 2
    assert ks.simulate(reqs, 8, "inf")[0][-1] == 2


def test_keep_reused_retains_blocks_that_were_hit():
    reqs = [req(A, 0, 1), req(A, 2, 3)] + FILL + [req(A, 20, 21)]
    assert ks.simulate(reqs, 8, "vllm")[0] == [0, 4, 0, 0, 0]
    assert ks.simulate(reqs, 8, "keep-reused")[0] == [0, 4, 0, 0, 4]


def test_a_block_is_freed_last_block_first():
    # 6 blocks: after A ends the queue is 2 empty blocks, then a4..a1; a 4-block request takes a4 and a3 only.
    reqs = [req(A, 0, 1), req(["g1", "g2", "g3", "g4"], 2, 3), req(["a1", "a2", "y3"], 4, 5)]
    assert ks.simulate(reqs, 6, "vllm")[0][-1] == 2


def test_running_requests_share_blocks_and_hold_them():
    reqs = [req(A, 0, 10), req(A, 1, 2), req(["z1", "z2", "z3", "z4"], 3, 4)]
    hits, conjured = ks.simulate(reqs, 4, "vllm")
    assert hits == [0, 4, 0] and conjured == 4  # the third request finds every block held


def test_reply_and_partial_blocks_take_room_but_are_never_reused():
    reqs = [req(A, 0, 1, extra=2), req(A, 2, 3, extra=2)]
    assert ks.simulate(reqs, 6, "vllm") == ([0, 4], 0)
    assert ks.simulate(reqs, 5, "vllm")[1] == 1


@pytest.mark.parametrize("seed", range(3))
def test_policy_ordering_on_agents_with_fixed_openings(seed):
    rng = random.Random(seed)
    reqs, t = [], 0.0
    for n in range(300):
        agent = rng.randrange(25)
        blocks = [f"open{agent}.{k}" for k in range(3)] + [f"feed{n}.{k}" for k in range(5)]
        reqs.append(req(blocks, t, t + 2.5, opening=3))
        t += 1.0
    total = {p: sum(ks.simulate(reqs, 60, p)[0]) for p in ks.POLICIES}
    assert total["vllm"] < total["keep-opening"] <= total["belady"] <= total["inf"]
    assert total["vllm"] <= total["keep-reused"] <= total["inf"]
    assert all(ks.simulate(reqs, 60, p)[1] == 0 for p in ks.POLICIES)


def test_hit_rates_per_run():
    reqs = [req(A, 0, 1, run="x"), req(A, 2, 3, run="y")]
    rates = ks.hit_rates(reqs, [0, 2])
    assert rates == {"all": 0.25, "x": 0.0, "y": 0.5}
