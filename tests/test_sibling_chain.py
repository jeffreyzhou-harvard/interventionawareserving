"""CPU tests for the engine's linear-chain verify tensors (engine/kvflow/.../sibling_chain.py)."""

import random

import pytest

torch = pytest.importorskip("torch")

from iaserve._engine import load_engine_module  # noqa: E402

chain = load_engine_module("sibling_chain")


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def test_layout_matches_build_tree_kernel_for_topk1():
    roots = [11, 22, 33]
    drafts = [[1, 2, 3], [], [7, 8, 9, 10, 11, 12, 13]]  # last one is truncated to N-1
    seq_lens = torch.tensor([5, 2, 4])
    N = 5
    out = chain.build_linear_chain_verify_tensors(roots, drafts, seq_lens, N)

    assert out.draft_token.dtype == torch.int64 and out.draft_token.shape == (15,)
    assert out.draft_token.view(3, 5).tolist() == [
        [11, 1, 2, 3, 0],
        [22, 0, 0, 0, 0],
        [33, 7, 8, 9, 10],
    ]
    assert out.retrive_index.tolist() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14]]
    assert out.retrive_next_token.tolist() == [[1, 2, 3, -1, -1], [-1] * 5, [1, 2, 3, 4, -1]]
    assert (out.retrive_next_sibling == -1).all()
    for t in (out.retrive_index, out.retrive_next_token, out.retrive_next_sibling, out.positions):
        assert t.dtype == torch.int64
    assert out.positions.tolist() == [5, 6, 7, 8, 9, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8]
    assert out.draft_lens == [3, 0, 4]

    # FULL_MASK layout: per request N rows of length (L + N), requests back to back.
    assert out.custom_mask.dtype == torch.bool
    expected_numel = 5 * (5 + 5) + 5 * (2 + 5) + 5 * (4 + 5)
    assert out.custom_mask.numel() == expected_numel == chain.expected_custom_mask_numel(seq_lens, N)
    block1 = out.custom_mask[5 * 10 : 5 * 10 + 5 * 7].view(5, 7).int().tolist()
    assert block1 == [
        [1, 1, 1, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1],
    ]


def test_reference_verifier_partial_full_and_zero_acceptance():
    cand = [[11, 1, 2, 3, 0]]
    nxt = [[1, 2, 3, -1, -1]]
    # target predicts 1, 2 then 99: accept two drafts, bonus 99
    acc, committed, pos = chain.verify_linear_chain_greedy_reference(cand, [[1, 2, 99, 5, 6]], nxt)
    assert acc == [2] and committed == [[1, 2, 99]] and pos == [[0, 1, 2]]
    # all drafts accepted, bonus is the prediction at the last draft node
    acc, committed, _ = chain.verify_linear_chain_greedy_reference(cand, [[1, 2, 3, 42, 0]], nxt)
    assert acc == [3] and committed == [[1, 2, 3, 42]]
    # nothing accepted: one bonus token
    acc, committed, _ = chain.verify_linear_chain_greedy_reference(cand, [[9, 9, 9, 9, 9]], nxt)
    assert acc == [0] and committed == [[9]]


def test_padding_is_never_accepted_as_a_draft():
    out = chain.build_linear_chain_verify_tensors([11], [[1]], [3], 5, pad_token_id=0)
    cand = out.draft_token.view(1, 5).tolist()
    nxt = out.retrive_next_token.tolist()
    # the target happens to predict the pad id after the real draft
    acc, committed, _ = chain.verify_linear_chain_greedy_reference(cand, [[1, 0, 0, 0, 0]], nxt)
    assert acc == [1]  # not 2: the chain ends at the last real draft
    assert committed == [[1, 0]]  # 0 is committed only as the bonus token


def test_reference_equals_lcp_of_drafts_with_truth():
    rng = random.Random(0)
    for _ in range(300):
        N = rng.randint(1, 8)
        drafts = [rng.randint(0, 3) for _ in range(rng.randint(0, N - 1))]
        truth = [rng.randint(0, 3) for _ in range(N)]  # target prediction at each chain node
        out = chain.build_linear_chain_verify_tensors([5], [drafts], [3], N)
        acc, committed, _ = chain.verify_linear_chain_greedy_reference(
            out.draft_token.view(1, N).tolist(), [truth], out.retrive_next_token.tolist()
        )
        m = lcp(drafts, truth)
        assert acc == [m]
        assert committed == [truth[: m + 1]]


def test_batch_of_mixed_requests_is_independent_per_row():
    out = chain.build_linear_chain_verify_tensors([1, 2], [[5, 6], [7]], [10, 20], 4)
    acc, committed, _ = chain.verify_linear_chain_greedy_reference(
        out.draft_token.view(2, 4).tolist(), [[5, 6, 8, 0], [0, 0, 0, 0]], out.retrive_next_token.tolist()
    )
    assert acc == [2, 0]
    assert committed == [[5, 6, 8], [0]]


def test_input_validation():
    with pytest.raises(ValueError):
        chain.build_linear_chain_verify_tensors([1], [[1], [2]], [3], 4)
    with pytest.raises(ValueError):
        chain.build_linear_chain_verify_tensors([1], [[1]], [3, 4], 4)
