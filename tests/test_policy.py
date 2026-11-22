import pytest

from iaserve.sched.policy import (
    AcceptanceHistory,
    Action,
    PendingCall,
    PolicyConfig,
    decide,
    plan_order,
    schedule_tick,
)


def test_plan_order_is_donor_first():
    assert plan_order(["2", "1", "0"], {"1": "0", "2": "1"}) == ["0", "1", "2"]
    assert plan_order(["b", "a"], {}) == ["b", "a"]
    with pytest.raises(ValueError):
        plan_order(["0", "1"], {"0": "1", "1": "0"})


def test_decide():
    cfg = PolicyConfig(max_wait_steps=2, min_accept_per_forward=1.0)
    lineage = {"1": "0"}
    assert decide(PendingCall("0", "a", 1), lineage, set(), cfg) is Action.RUN
    assert decide(PendingCall("1", "a", 1), lineage, {("0", "a", 1)}, cfg) is Action.RUN
    c = PendingCall("1", "a", 1)
    assert decide(c, lineage, set(), cfg) is Action.WAIT
    c.waited = 2
    assert decide(c, lineage, set(), cfg) is Action.RUN_INDEPENDENT
    hist = AcceptanceHistory()
    hist.record("1", 0.2)
    assert decide(PendingCall("1", "a", 2), lineage, set(), cfg, hist) is Action.RUN_INDEPENDENT
    hist.record("1", 3.0)  # mean 1.6 -> worth waiting again
    assert decide(PendingCall("1", "a", 2), lineage, set(), cfg, hist) is Action.WAIT


def test_schedule_tick_partitions_and_increments_wait():
    cfg = PolicyConfig(max_wait_steps=1)
    pending = [PendingCall("0", "a", 0), PendingCall("1", "a", 0), PendingCall("1", "b", 0, waited=1)]
    run, indep, wait = schedule_tick(pending, {"1": "0"}, set(), cfg)
    assert [c.branch for c in run] == ["0"]
    assert [c.agent for c in indep] == ["b"]
    assert [c.agent for c in wait] == ["a"] and wait[0].waited == 1
