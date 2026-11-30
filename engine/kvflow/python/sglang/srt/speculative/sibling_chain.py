# Copyright 2026 CS2430 intervention-aware serving project.
# Licensed under the Apache License, Version 2.0 (same license as SGLang / KVFlow).
"""Linear-chain verify tensors for sibling-branch speculative decoding (``SIBLING``).

This module is dependency-light on purpose (``torch`` only) so the construction can be unit
tested on a CPU-only machine and reused by offline analysis. The layout mirrors what
``sgl_kernel.build_tree_kernel_efficient`` emits for ``topk == 1`` (a linear chain), which is
exactly what ``EagleVerifyInput.verify`` / ``verify_tree_greedy`` consume.

Per request ``b`` with committed context length ``L_b = seq_lens[b]`` and a fixed chain length
``N = num_draft_tokens`` (``N == speculative_num_steps + 1``):

* ``draft_token`` (flat ``[bs * N]``, int64): row ``b`` is ``[root_b, d_1, ..., d_m, pad, ...]``
  where ``root_b`` is the last committed token (sampled but not yet forwarded through the
  target) and ``d_1 .. d_m`` are the sibling drafts (``m <= N - 1``).
* ``positions`` (flat ``[bs * N]``, int64): ``positions[b * N + i] = L_b + i``.
* ``retrive_index`` (``[bs, N]``, int64): ``b * N + i``.
* ``retrive_next_token`` (``[bs, N]``, int64): ``i + 1`` for ``i < m`` and ``-1`` otherwise, so
  the greedy walk stops at the last real draft and padding can never be accepted.
* ``retrive_next_sibling`` (``[bs, N]``, int64): all ``-1`` (a chain has no siblings).
* ``custom_mask`` (flat, bool): request blocks in batch order; block ``b`` holds ``N`` rows of
  length ``L_b + N`` where row ``i`` is ``[True] * L_b + [j <= i for j in range(N)]``.

The greedy acceptance semantics of ``verify_tree_greedy`` (sgl-kernel
``csrc/speculative/eagle_utils.cu``) are mirrored in
:func:`verify_linear_chain_greedy_reference` for tests and offline simulation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import torch

SeqLens = Union[torch.Tensor, Sequence[int]]


@dataclass
class LinearChainTensors:
    draft_token: torch.Tensor
    custom_mask: torch.Tensor
    positions: torch.Tensor
    retrive_index: torch.Tensor
    retrive_next_token: torch.Tensor
    retrive_next_sibling: torch.Tensor
    # Number of real (non-padding) drafts per request, for instrumentation.
    draft_lens: List[int]


def _as_int_list(seq_lens: SeqLens) -> List[int]:
    if isinstance(seq_lens, torch.Tensor):
        return [int(x) for x in seq_lens.tolist()]
    return [int(x) for x in seq_lens]


def expected_custom_mask_numel(seq_lens: SeqLens, num_draft_tokens: int) -> int:
    """Size of the flattened FULL_MASK for a batch (matches ``build_tree_kernel_efficient``)."""
    lens = _as_int_list(seq_lens)
    return sum(num_draft_tokens * (L + num_draft_tokens) for L in lens)


def build_linear_chain_verify_tensors(
    root_tokens: Sequence[int],
    drafts: Sequence[Sequence[int]],
    seq_lens: SeqLens,
    num_draft_tokens: int,
    device: Union[str, torch.device] = "cpu",
    pad_token_id: int = 0,
) -> LinearChainTensors:
    """Build the tensors of a linear-chain ``EagleVerifyInput``.

    Args:
        root_tokens: last committed token per request (``req.output_ids[-1]``).
        drafts: proposed continuation per request; each is truncated to ``N - 1`` tokens and
            may be empty (the request then verifies a 1-token chain, i.e. plain decoding).
        seq_lens: committed context length per request (``batch.seq_lens``), CPU or device.
        num_draft_tokens: chain length ``N`` (``speculative_num_draft_tokens``).
        device: destination device for all returned tensors.
        pad_token_id: filler for unused chain slots; never accepted because the chain is
            terminated with ``retrive_next_token == -1`` before the first pad.
    """
    bs = len(root_tokens)
    if len(drafts) != bs:
        raise ValueError(f"drafts has {len(drafts)} rows but root_tokens has {bs}")
    N = int(num_draft_tokens)
    if N < 1:
        raise ValueError("num_draft_tokens must be >= 1")
    lens = _as_int_list(seq_lens)
    if len(lens) != bs:
        raise ValueError(f"seq_lens has {len(lens)} entries but batch size is {bs}")

    rows: List[List[int]] = []
    draft_lens: List[int] = []
    retrive_next_token = torch.full((bs, N), -1, dtype=torch.int64)
    for b in range(bs):
        d = [int(t) for t in list(drafts[b])[: N - 1]]
        m = len(d)
        draft_lens.append(m)
        rows.append([int(root_tokens[b])] + d + [int(pad_token_id)] * (N - 1 - m))
        if m > 0:
            retrive_next_token[b, :m] = torch.arange(1, m + 1, dtype=torch.int64)

    draft_token = torch.tensor(rows, dtype=torch.int64).reshape(-1)
    retrive_index = torch.arange(bs * N, dtype=torch.int64).reshape(bs, N)
    retrive_next_sibling = torch.full((bs, N), -1, dtype=torch.int64)
    positions = (
        torch.tensor(lens, dtype=torch.int64).unsqueeze(1)
        + torch.arange(N, dtype=torch.int64).unsqueeze(0)
    ).reshape(-1)

    tri = torch.tril(torch.ones((N, N), dtype=torch.bool))
    blocks = [
        torch.cat([torch.ones((N, L), dtype=torch.bool), tri], dim=1).reshape(-1)
        for L in lens
    ]
    custom_mask = (
        torch.cat(blocks) if blocks else torch.empty((0,), dtype=torch.bool)
    )

    def _to(t: torch.Tensor) -> torch.Tensor:
        return t.to(device, non_blocking=True) if str(device) != "cpu" else t

    return LinearChainTensors(
        draft_token=_to(draft_token),
        custom_mask=_to(custom_mask),
        positions=_to(positions),
        retrive_index=_to(retrive_index),
        retrive_next_token=_to(retrive_next_token),
        retrive_next_sibling=_to(retrive_next_sibling),
        draft_lens=draft_lens,
    )


def verify_linear_chain_greedy_reference(
    candidates: Sequence[Sequence[int]],
    target_predict: Sequence[Sequence[int]],
    retrive_next_token: Sequence[Sequence[int]],
) -> Tuple[List[int], List[List[int]], List[List[int]]]:
    """Pure-Python mirror of ``verify_tree_greedy`` specialised to linear chains.

    Args:
        candidates: ``[bs][N]`` draft tokens (row 0 is the root).
        target_predict: ``[bs][N]`` argmax of the target logits at every chain position.
        retrive_next_token: ``[bs][N]`` chain links (``-1`` terminates).

    Returns:
        ``(accept_lengths, committed_tokens, accepted_positions)`` where ``accept_lengths[b]`` is
        the number of accepted *draft* tokens, ``committed_tokens[b]`` the tokens appended to the
        request (accepted drafts followed by the bonus token, i.e. the target prediction at every
        accepted node including the root), and ``accepted_positions[b]`` the local chain indices
        that were accepted (always starting with ``0``).
    """
    accept_lengths: List[int] = []
    committed: List[List[int]] = []
    accepted_positions: List[List[int]] = []
    for cand, tgt, nxt in zip(candidates, target_predict, retrive_next_token):
        N = len(cand)
        last = 0
        accepted = [0]
        cur = 0
        for _ in range(1, N):  # num_speculative_tokens == N for topk == 1
            cur = nxt[cur]
            if cur == -1:
                break
            if cand[cur] == tgt[last]:
                accepted.append(cur)
                last = cur
            else:
                # A chain has no siblings, so a mismatch ends the walk.
                cur = -1
                break
        accept_lengths.append(len(accepted) - 1)
        committed.append([int(tgt[i]) for i in accepted])
        accepted_positions.append(accepted)
    return accept_lengths, committed, accepted_positions
