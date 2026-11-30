from types import SimpleNamespace

import pytest

from iaserve.sched.registry import BranchDraftRegistry, DraftProposalPolicy, propose_from_donor


def test_propose_prefix_position_ngram():
    donor = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert propose_from_donor(donor, [1, 2], 3, "prefix") == [3, 4, 5]
    assert propose_from_donor(donor, [1, 9], 3, "prefix") == []
    assert propose_from_donor(donor, [1, 9], 3, "position") == [3, 4, 5]
    # ngram: diverged at position 1, resync on the last two tokens [6, 7]
    assert propose_from_donor(donor, [0, 0, 6, 7], 3, "ngram") == [8, 9, 10]
    assert propose_from_donor(donor, [0, 0, 0, 0], 3, "ngram") == []
    assert propose_from_donor(donor, [], 2, "prefix") == [1, 2]
    assert propose_from_donor(donor, list(donor), 2, "prefix") == []  # donor exhausted
    assert propose_from_donor([], [1], 2, "prefix") == []
    assert propose_from_donor(donor, [1], 0, "prefix") == []
    with pytest.raises(ValueError):
        propose_from_donor(donor, [1], 2, "nope")


def test_lineage_and_lookup():
    reg = BranchDraftRegistry(policy="prefix")
    assert reg.set_lineage({"1": "0", 2: 0}) == {"1": "0", "2": "0"}
    assert reg.donor_for(1) == "0" and reg.donor_for("0") is None
    with pytest.raises(ValueError):
        reg.set_lineage({"3": "3"})
    reg.set_lineage({"2": None})
    assert reg.donor_for("2") is None

    assert reg.register("0", 17, 3, [10, 11, 12, 13])
    assert not reg.register(None, 17, 3, [1])
    rec = reg.lookup("0", "17", 3)
    assert rec is not None and rec.output_ids == [10, 11, 12, 13]
    assert reg.lookup("0", "17", 4) is None
    # step None -> latest record for the agent
    reg.register("0", 17, 4, [20, 21])
    assert reg.lookup("0", 17, None).output_ids == [20, 21]
    assert len(reg) == 2


def test_propose_for_req_caches_divergence_under_prefix_policy():
    reg = BranchDraftRegistry(policy=DraftProposalPolicy.PREFIX)
    reg.set_lineage({"1": "0"})
    reg.register("0", "7", 1, [1, 2, 3, 4, 5, 6])
    req = SimpleNamespace(branch_id="1", agent_id="7", sim_step=1, output_ids=[1, 2])
    assert reg.propose_for_req(req, 3) == [3, 4, 5]
    assert not getattr(req, "_sibling_diverged", False)
    req.output_ids = [1, 2, 9]
    assert reg.propose_for_req(req, 3) == []
    assert req._sibling_diverged is True
    req.output_ids = [1, 2, 3]  # even if it re-aligns, prefix policy stays off for this request
    assert reg.propose_for_req(req, 3) == []
    # donor branch itself never gets drafts; requests without branch tags never get drafts
    assert reg.propose_for_req(SimpleNamespace(branch_id="0", agent_id="7", sim_step=1, output_ids=[]), 3) == []
    assert reg.propose_for_req(SimpleNamespace(branch_id=None, agent_id="7", sim_step=1, output_ids=[]), 3) == []
    # an exhausted donor is not a divergence
    req2 = SimpleNamespace(branch_id="1", agent_id="7", sim_step=1, output_ids=[1, 2, 3, 4, 5, 6])
    assert reg.propose_for_req(req2, 3) == []
    assert not getattr(req2, "_sibling_diverged", False)


def test_register_req_and_stats_and_reset():
    reg = BranchDraftRegistry(policy="ngram", max_records=2)
    reg.set_lineage({"1": "0"})
    for step in range(3):
        reg.register_req(SimpleNamespace(branch_id="0", agent_id="a", sim_step=step, output_ids=[step]))
    assert len(reg) == 2  # oldest evicted
    assert reg.lookup("0", "a", 0) is None
    snap = reg.stats_snapshot()
    assert snap["policy"] == "ngram" and snap["registered"] == 3 and snap["lineage"] == {"1": "0"}
    reg.set_lineage({"1": "0"}, reset=True)
    assert len(reg) == 0 and reg.lineage == {"1": "0"}
