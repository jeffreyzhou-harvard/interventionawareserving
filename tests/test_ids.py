from iaserve.ids import make_tags, pair_key, record_key


def test_tags_and_keys():
    assert make_tags(1, 17, 3) == {"agent_id": "17", "branch_id": "1", "sim_step": 3}
    assert make_tags("b", "a", None) == {"agent_id": "a", "branch_id": "b"}
    assert record_key(0, 1, "2") == ("0", "1", 2)
    assert pair_key(1, None) == ("1", None)
