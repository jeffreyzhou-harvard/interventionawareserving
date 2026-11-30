import pytest

from iaserve.sim.run_branches import _stats_delta


def _snap(forwards, reqs, drafted, accepted, committed, records, lineage):
    return {
        "stats": {
            "verify_forwards": forwards,
            "reqs_verified": reqs,
            "reqs_with_draft": reqs // 2,
            "drafted_tokens": drafted,
            "accepted_tokens": accepted,
            "committed_tokens": committed,
            "accepted_per_verified_req": accepted / reqs if reqs else 0.0,
            "committed_per_verified_req": committed / reqs if reqs else 0.0,
            "draft_acceptance_rate": accepted / drafted if drafted else 0.0,
        },
        "registry": {
            "policy": "prefix",
            "records": records,
            "lineage": lineage,
            "registered": records,
            "lookups": reqs,
            "hits": reqs // 2,
            "proposals": reqs // 2,
            "proposed_tokens": drafted,
        },
    }


def test_stats_delta_subtracts_counters_and_recomputes_rates():
    before = _snap(10, 20, 25, 10, 30, 3, {})
    after = _snap(30, 60, 125, 70, 130, 9, {"1": "0"})
    d = _stats_delta(before, after)
    assert d["stats"]["verify_forwards"] == 20
    assert d["stats"]["reqs_verified"] == 40
    assert d["stats"]["drafted_tokens"] == 100
    assert d["stats"]["accepted_tokens"] == 60
    assert d["stats"]["accepted_per_verified_req"] == pytest.approx(60 / 40)
    assert d["stats"]["committed_per_verified_req"] == pytest.approx(100 / 40)
    assert d["stats"]["draft_acceptance_rate"] == pytest.approx(0.6)
    assert d["registry"]["registered"] == 6
    assert d["registry"]["policy"] == "prefix"
    assert d["registry"]["lineage"] == {"1": "0"}


def test_stats_delta_handles_missing_snapshots():
    after = _snap(1, 2, 3, 1, 3, 1, {})
    assert _stats_delta(None, None) is None
    assert _stats_delta(None, after) == after
    zero = _stats_delta(after, after)
    assert zero["stats"]["verify_forwards"] == 0
    assert zero["stats"]["accepted_per_verified_req"] == 0.0
