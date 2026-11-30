# Copyright 2026 CS2430 intervention-aware serving project.
# Licensed under the Apache License, Version 2.0 (same license as SGLang / KVFlow).
"""Branch draft registry for sibling-branch speculative decoding (``SIBLING``).

Pure Python, no ``sglang`` imports, so the same code runs inside the scheduler process and in
offline analysis (``iaserve`` imports this file by path).

Concepts
--------
* A simulation **branch** (``branch_id``) is one world, e.g. baseline ``"0"`` and intervention
  ``"1"``. The **lineage** maps a branch to the branch it drafts from (its *donor*).
* Every finished request is registered under ``(branch_id, agent_id, sim_step)`` with the
  token ids it committed. A request from branch ``b`` for ``(agent, step)`` looks up the donor's
  record for the same ``(agent, step)`` and asks a :class:`DraftProposalPolicy` for up to ``k``
  draft tokens given what the receiver has committed so far.

Policies
--------
``prefix``   propose ``donor[n:n+k]`` only while the receiver's ``n`` committed tokens equal
             ``donor[:n]``; after the first divergence propose nothing. This isolates the
             "accepted prefix length" quantity the hypothesis test cares about.
``position`` always propose ``donor[n:n+k]`` (position-aligned, ignores divergence).
``ngram``    like ``prefix`` until divergence, then re-synchronise by finding the receiver's last
             4/3/2 tokens in the donor output and proposing what followed there (a cheap
             retrieval-style proposer; the documented fallback if prefix overlap is short).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


class DraftProposalPolicy(str, Enum):
    PREFIX = "prefix"
    POSITION = "position"
    NGRAM = "ngram"

    @classmethod
    def parse(cls, value: Any) -> "DraftProposalPolicy":
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as e:
            raise ValueError(
                f"unknown draft proposal policy {value!r}; expected one of "
                f"{[p.value for p in cls]}"
            ) from e


def _find_last(haystack: Sequence[int], needle: Sequence[int]) -> int:
    """Index of the last occurrence of ``needle`` in ``haystack`` (``-1`` if absent)."""
    m = len(needle)
    if m == 0 or m > len(haystack):
        return -1
    for j in range(len(haystack) - m, -1, -1):
        if list(haystack[j : j + m]) == list(needle):
            return j
    return -1


def propose_from_donor(
    donor: Sequence[int],
    receiver_so_far: Sequence[int],
    k: int,
    policy: Any = DraftProposalPolicy.PREFIX,
    ngram_orders: Sequence[int] = (4, 3, 2),
) -> List[int]:
    """Return up to ``k`` draft tokens for a receiver that has committed ``receiver_so_far``."""
    policy = DraftProposalPolicy.parse(policy)
    k = int(k)
    if k <= 0 or not donor:
        return []
    n = len(receiver_so_far)
    donor_l = list(donor)
    recv_l = list(receiver_so_far)

    if policy is DraftProposalPolicy.POSITION:
        return donor_l[n : n + k]

    aligned = n <= len(donor_l) and donor_l[:n] == recv_l
    if aligned:
        return donor_l[n : n + k]
    if policy is DraftProposalPolicy.PREFIX:
        return []

    # NGRAM: re-synchronise on the receiver's most recent tokens.
    for order in ngram_orders:
        if n < order:
            continue
        j = _find_last(donor_l, recv_l[n - order :])
        if j >= 0:
            start = j + order
            return donor_l[start : start + k]
    return []


@dataclass
class DraftRecord:
    branch_id: str
    agent_id: str
    sim_step: Optional[int]
    output_ids: List[int]
    created_at: float = field(default_factory=time.time)


def _norm_branch(branch_id: Any) -> Optional[str]:
    return None if branch_id is None else str(branch_id)


def _norm_agent(agent_id: Any) -> Optional[str]:
    return None if agent_id is None else str(agent_id)


def _norm_step(sim_step: Any) -> Optional[int]:
    return None if sim_step is None else int(sim_step)


class BranchDraftRegistry:
    """Stores committed outputs per ``(branch, agent, step)`` and proposes drafts for siblings."""

    def __init__(
        self,
        policy: Any = DraftProposalPolicy.PREFIX,
        max_records: int = 200_000,
        max_draft_len: Optional[int] = None,
    ):
        self.policy = DraftProposalPolicy.parse(policy)
        self.max_records = int(max_records)
        self.max_draft_len = max_draft_len
        self.lineage: Dict[str, str] = {}
        self._records: "OrderedDict[Tuple[str, str, Optional[int]], DraftRecord]" = (
            OrderedDict()
        )
        self._latest: Dict[Tuple[str, str], DraftRecord] = {}
        self.num_registered = 0
        self.num_lookups = 0
        self.num_hits = 0
        self.num_proposals = 0
        self.num_proposed_tokens = 0

    # ------------------------------------------------------------------ lineage
    def set_lineage(
        self, lineage: Mapping[Any, Any], reset: bool = False
    ) -> Dict[str, str]:
        """Set ``branch -> donor`` edges. ``reset=True`` also drops all stored records.

        A ``None`` donor removes the edge. Self-loops are rejected.
        """
        if reset:
            self.clear()
        for b, donor in dict(lineage).items():
            bn = _norm_branch(b)
            dn = _norm_branch(donor)
            if bn is None:
                continue
            if dn is None:
                self.lineage.pop(bn, None)
            elif dn == bn:
                raise ValueError(f"branch {bn!r} cannot draft from itself")
            else:
                self.lineage[bn] = dn
        return dict(self.lineage)

    def donor_for(self, branch_id: Any) -> Optional[str]:
        bn = _norm_branch(branch_id)
        return None if bn is None else self.lineage.get(bn)

    # ------------------------------------------------------------------ records
    def register(
        self,
        branch_id: Any,
        agent_id: Any,
        sim_step: Any,
        output_ids: Sequence[int],
    ) -> bool:
        bn, an, sn = _norm_branch(branch_id), _norm_agent(agent_id), _norm_step(sim_step)
        if bn is None or an is None:
            return False
        rec = DraftRecord(bn, an, sn, [int(t) for t in output_ids])
        key = (bn, an, sn)
        if key in self._records:
            self._records.pop(key)
        self._records[key] = rec
        self._latest[(bn, an)] = rec
        self.num_registered += 1
        while len(self._records) > self.max_records:
            old_key, old = self._records.popitem(last=False)
            if self._latest.get((old.branch_id, old.agent_id)) is old:
                self._latest.pop((old.branch_id, old.agent_id), None)
        return True

    def register_req(self, req: Any) -> bool:
        """Register a finished scheduler ``Req`` (duck-typed: branch_id, agent_id, sim_step, output_ids)."""
        return self.register(
            getattr(req, "branch_id", None),
            getattr(req, "agent_id", None),
            getattr(req, "sim_step", None),
            list(getattr(req, "output_ids", []) or []),
        )

    def lookup(self, branch_id: Any, agent_id: Any, sim_step: Any) -> Optional[DraftRecord]:
        """Exact ``(branch, agent, step)`` record; with ``sim_step=None`` the latest for the agent."""
        bn, an, sn = _norm_branch(branch_id), _norm_agent(agent_id), _norm_step(sim_step)
        if bn is None or an is None:
            return None
        self.num_lookups += 1
        rec = self._records.get((bn, an, sn)) if sn is not None else self._latest.get((bn, an))
        if rec is not None:
            self.num_hits += 1
        return rec

    # ------------------------------------------------------------------ proposals
    def propose(
        self,
        branch_id: Any,
        agent_id: Any,
        sim_step: Any,
        receiver_so_far: Sequence[int],
        k: int,
    ) -> List[int]:
        donor = self.donor_for(branch_id)
        if donor is None:
            return []
        rec = self.lookup(donor, agent_id, sim_step)
        if rec is None:
            return []
        if self.max_draft_len is not None:
            k = min(int(k), int(self.max_draft_len))
        drafts = propose_from_donor(rec.output_ids, receiver_so_far, k, self.policy)
        if drafts:
            self.num_proposals += 1
            self.num_proposed_tokens += len(drafts)
        return drafts

    def propose_for_req(self, req: Any, k: int) -> List[int]:
        """Drafts for a scheduler ``Req``; caches permanent divergence under the ``prefix`` policy."""
        if getattr(req, "branch_id", None) is None:
            return []
        if self.policy is DraftProposalPolicy.PREFIX and getattr(req, "_sibling_diverged", False):
            return []
        drafts = self.propose(
            req.branch_id,
            getattr(req, "agent_id", None),
            getattr(req, "sim_step", None),
            req.output_ids,
            k,
        )
        if not drafts and self.policy is DraftProposalPolicy.PREFIX:
            donor = self.donor_for(req.branch_id)
            rec = (
                self.lookup(donor, getattr(req, "agent_id", None), getattr(req, "sim_step", None))
                if donor is not None
                else None
            )
            # Only mark divergence when a donor record exists and is longer than what the
            # receiver has committed; an exhausted donor is not a divergence.
            if rec is not None and len(rec.output_ids) > len(req.output_ids):
                try:
                    req._sibling_diverged = True
                except Exception:
                    pass
        return drafts

    # ------------------------------------------------------------------ misc
    def clear(self) -> None:
        self._records.clear()
        self._latest.clear()
        self.lineage.clear()

    def __len__(self) -> int:
        return len(self._records)

    def stats_snapshot(self) -> Dict[str, Any]:
        return {
            "policy": self.policy.value,
            "records": len(self._records),
            "lineage": dict(self.lineage),
            "registered": self.num_registered,
            "lookups": self.num_lookups,
            "hits": self.num_hits,
            "proposals": self.num_proposals,
            "proposed_tokens": self.num_proposed_tokens,
        }
