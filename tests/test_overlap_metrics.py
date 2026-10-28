from iaserve.overlap.metrics import (
    exact_match,
    first_divergence,
    lcp_len,
    ngram_overlap_after_divergence,
    pair_metrics,
    simulate_chain_decode,
)


def test_basic_overlap_functions():
    assert lcp_len([1, 2, 3], [1, 2, 4]) == 2
    assert exact_match([1, 2], [1, 2]) and not exact_match([1, 2], [1, 2, 3])
    assert first_divergence([1, 2], [1, 2]) is None
    assert first_divergence([1, 2, 3], [1, 2]) == 2
    assert ngram_overlap_after_divergence([1, 2], [1, 2], 2) is None
    donor = [1, 2, 3, 4, 5, 6, 7]
    recv = [1, 9, 3, 4, 5, 8, 7]
    # receiver bigrams after divergence (index 1): (9,3) (3,4) (4,5) (5,8) (8,7); donor tail has (3,4) (4,5)
    assert ngram_overlap_after_divergence(donor, recv, 2) == 2 / 5


def test_chain_simulation_identical_outputs():
    seq = list(range(10))
    sim = simulate_chain_decode(seq, seq, k=3, policy="prefix")
    # prefill commits 1 token; then 3 forwards commit 4 + 4 + 1 tokens
    assert sim.decode_forwards == 3 and sim.plain_decode_forwards == 9
    assert sim.total_forwards == 4 and sim.plain_total_forwards == 10
    assert sim.accepted_tokens == 7 and sim.forward_reduction == 0.6
    assert abs(sim.tokens_per_forward - 2.5) < 1e-9


def test_chain_simulation_divergence_prefix_vs_ngram():
    donor = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    recv = [1, 2, 3, 4, 99, 6, 7, 8, 9, 10]
    prefix = simulate_chain_decode(donor, recv, k=3, policy="prefix")
    ngram = simulate_chain_decode(donor, recv, k=3, policy="ngram")
    assert prefix.decode_forwards == 6
    assert ngram.decode_forwards == 4
    assert ngram.forward_reduction > prefix.forward_reduction
    none = simulate_chain_decode([], recv, k=3)
    assert none.decode_forwards == 9 and none.forward_reduction == 0.0


def test_pair_metrics_keys():
    m = pair_metrics([1, 2, 3], [1, 2, 4], ks=(2,), policies=("prefix",))
    assert m["lcp"] == 2 and m["exact_match"] is False and m["first_divergence"] == 2
    assert "prefix_k2_forward_reduction" in m and "prefix_k2_accepted_per_forward" in m
