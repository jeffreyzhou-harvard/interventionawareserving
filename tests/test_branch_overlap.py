import pytest

np = pytest.importorskip("numpy")

from iaserve.overlap.branch_overlap import _oasis_output_text, best_lcp, lcp, pair_by_step, run  # noqa: E402


def a(*xs):
    return np.asarray(xs, dtype=np.int32)


def test_lcp_and_best_lcp():
    assert lcp(a(1, 2, 3), a(1, 2, 4)) == 2
    assert lcp(a(1, 2), a(1, 2, 3)) == 2
    assert lcp(a(), a(1)) == 0
    assert best_lcp(a(1, 2, 3, 4), [a(1, 9), a(1, 2, 3), a(5)]) == 3
    assert best_lcp(a(1), []) == 0


def test_pair_by_step_identical_and_diverging():
    donor = {(0, 5, 0): {"prompt": a(1, 2, 3, 4), "output": [7, 8]},
             (0, 6, 0): {"prompt": a(1, 2, 3, 4, 7, 8, 9), "output": [5]}}
    recv = {(0, 5, 0): {"prompt": a(1, 2, 3, 4), "output": [7, 8]},
            (0, 6, 0): {"prompt": a(1, 2, 3, 4, 7, 8, 6), "output": [6]}}
    rows = []
    out = pair_by_step(donor, recv, ks=[2], rows_out=rows)
    assert out[5]["prompt_identical"] == 1.0 and out[5]["output_identical"] == 1.0
    assert out[6]["prompt_identical"] == 0.0
    assert out[6]["prompt_lcp_frac"] == pytest.approx(6 / 7)
    # the receiver's own step-5 prompt is a 4-token prefix of its step-6 prompt
    assert rows[1]["prompt_best_within"] == 4
    assert len(rows) == 2


def test_within_pool_excludes_same_agent_later_calls():
    # call 1 extends call 0's prompt; it must not count as cache call 0 could have hit
    recv = {(0, 5, 0): {"prompt": a(1, 2, 3), "output": [1]},
            (0, 5, 1): {"prompt": a(1, 2, 3, 4, 5), "output": [1]}}
    rows = []
    pair_by_step(recv, recv, ks=[2], rows_out=rows)
    by_call = {r["call"]: r for r in rows}
    assert by_call[0]["prompt_best_within"] == 0
    assert by_call[1]["prompt_best_within"] == 3


def test_run_divergence_histogram_and_clustering_guard():
    same = {(0, 5, 0): {"prompt": a(1, 2), "output": [1]}, (1, 5, 0): {"prompt": a(3, 4), "output": [2]}}
    diff = {(0, 5, 0): {"prompt": a(1, 9), "output": [1]}, (1, 5, 0): {"prompt": a(3, 4), "output": [2]}}
    s = run({"ctrl": same, "b1": diff}, ks=[2], source="t", tok_name="t")
    assert s["pairs"]["ctrl->b1"]["first_prompt_divergence_step_hist"] == {"5": 1, "never": 1}
    assert "clustering" not in s  # needs three branches


def test_oasis_output_text_tool_call_arguments():
    msg = {"content": "hi", "tool_calls": [{"function": {"name": "like", "arguments": '{"post_id": 3}'}},
                                            {"function": {"name": "f", "arguments": {"x": 1}}}]}
    text = _oasis_output_text(msg)
    assert text.startswith("hi\n<tool_call>\n")
    assert '"arguments": {"post_id": 3}' in text and '"arguments": {"x": 1}' in text
