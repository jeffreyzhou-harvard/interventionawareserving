"""Overlap metrics between a donor branch's output and a receiver branch's output.

All functions take token sequences (lists of ints or strings); tokenisation is the caller's job.

The headline quantity for the hypothesis test is :func:`simulate_chain_decode`: given the donor's
tokens as drafts and the receiver's *independent greedy* tokens as ground truth, it replays the
exact acceptance rule of the engine's linear-chain verifier (``k`` drafts per target forward)
and reports how many target forwards the receiver would need versus plain decoding. It uses the
same proposal policies as the engine (``prefix``, ``position``, ``ngram``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from iaserve.sched.registry import propose_from_donor


def lcp_len(a: Sequence[Any], b: Sequence[Any]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def exact_match(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return len(a) == len(b) and lcp_len(a, b) == len(a)


def first_divergence(a: Sequence[Any], b: Sequence[Any]) -> Optional[int]:
    """Index of the first differing position, or None when the sequences are identical."""
    if exact_match(a, b):
        return None
    return lcp_len(a, b)


def _ngrams(seq: Sequence[Any], n: int) -> List[tuple]:
    return [tuple(seq[i : i + n]) for i in range(0, len(seq) - n + 1)]


def ngram_overlap_after_divergence(
    donor: Sequence[Any], receiver: Sequence[Any], n: int = 3
) -> Optional[float]:
    """Fraction of the receiver's n-grams after the first divergence that also occur in the donor
    after the divergence. None if there are no such n-grams (identical outputs or too short)."""
    d = first_divergence(donor, receiver)
    if d is None:
        return None
    recv_tail = list(receiver[d:])
    donor_tail = list(donor[d:])
    grams = _ngrams(recv_tail, n)
    if not grams:
        return None
    donor_set = set(_ngrams(donor_tail, n))
    hits = sum(1 for g in grams if g in donor_set)
    return hits / len(grams)


@dataclass
class ChainSim:
    k: int
    policy: str
    receiver_len: int
    decode_forwards: int  # target forwards after prefill under chain verification
    plain_decode_forwards: int  # receiver_len - 1 (one token comes from prefill)
    accepted_tokens: int
    drafted_tokens: int
    steps_with_draft: int

    @property
    def total_forwards(self) -> int:
        return 1 + self.decode_forwards

    @property
    def plain_total_forwards(self) -> int:
        return 1 + self.plain_decode_forwards

    @property
    def tokens_per_forward(self) -> float:
        return self.receiver_len / self.total_forwards if self.total_forwards else 0.0

    @property
    def forward_reduction(self) -> float:
        """1 - chain_forwards / plain_forwards (0 means no benefit)."""
        if self.plain_total_forwards == 0:
            return 0.0
        return 1.0 - self.total_forwards / self.plain_total_forwards

    @property
    def mean_accepted_per_forward(self) -> float:
        return self.accepted_tokens / self.decode_forwards if self.decode_forwards else 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.update(
            total_forwards=self.total_forwards,
            plain_total_forwards=self.plain_total_forwards,
            tokens_per_forward=self.tokens_per_forward,
            forward_reduction=self.forward_reduction,
            mean_accepted_per_forward=self.mean_accepted_per_forward,
        )
        return d


def simulate_chain_decode(
    donor: Sequence[Any],
    receiver: Sequence[Any],
    k: int,
    policy: str = "prefix",
    prefill_tokens: int = 1,
) -> ChainSim:
    """Replay linear-chain verification of ``receiver`` using ``donor`` as the draft source.

    The receiver's own greedy output is the ground truth, so a draft is accepted exactly when it
    equals the receiver's next token; each verify forward commits the accepted drafts plus one
    bonus token. ``prefill_tokens`` tokens are assumed committed by the prefill forward.
    """
    donor = list(donor)
    receiver = list(receiver)
    L = len(receiver)
    n = min(prefill_tokens, L)
    forwards = 0
    accepted = 0
    drafted = 0
    steps_with_draft = 0
    while n < L:
        drafts = propose_from_donor(donor, receiver[:n], k, policy)
        if drafts:
            steps_with_draft += 1
        drafted += len(drafts)
        m = lcp_len(drafts, receiver[n : n + len(drafts)])
        accepted += m
        n += m + 1
        forwards += 1
    return ChainSim(
        k=int(k),
        policy=str(policy),
        receiver_len=L,
        decode_forwards=forwards,
        plain_decode_forwards=max(0, L - prefill_tokens),
        accepted_tokens=accepted,
        drafted_tokens=drafted,
        steps_with_draft=steps_with_draft,
    )


def pair_metrics(
    donor: Sequence[Any],
    receiver: Sequence[Any],
    ks: Sequence[int] = (3, 5, 8),
    policies: Sequence[str] = ("prefix", "ngram"),
    ngram_n: int = 3,
) -> Dict[str, Any]:
    """All per-pair statistics used by the Track A report."""
    out: Dict[str, Any] = {
        "donor_len": len(donor),
        "receiver_len": len(receiver),
        "exact_match": exact_match(donor, receiver),
        "lcp": lcp_len(donor, receiver),
        "lcp_frac_of_receiver": (lcp_len(donor, receiver) / len(receiver)) if receiver else 0.0,
        "first_divergence": first_divergence(donor, receiver),
        f"ngram{ngram_n}_overlap_after_div": ngram_overlap_after_divergence(donor, receiver, ngram_n),
    }
    for policy in policies:
        for k in ks:
            sim = simulate_chain_decode(donor, receiver, k, policy)
            out[f"{policy}_k{k}_forward_reduction"] = sim.forward_reduction
            out[f"{policy}_k{k}_accepted_per_forward"] = sim.mean_accepted_per_forward
            out[f"{policy}_k{k}_tokens_per_forward"] = sim.tokens_per_forward
    return out
