"""Re-export of the engine's ``BranchDraftRegistry`` so analysis and the server share one implementation.

The canonical code is ``engine/kvflow/python/sglang/srt/speculative/sibling_registry.py``.
"""

from __future__ import annotations

from iaserve._engine import load_engine_module

_mod = load_engine_module("sibling_registry")

BranchDraftRegistry = _mod.BranchDraftRegistry
DraftProposalPolicy = _mod.DraftProposalPolicy
DraftRecord = _mod.DraftRecord
propose_from_donor = _mod.propose_from_donor

__all__ = ["BranchDraftRegistry", "DraftProposalPolicy", "DraftRecord", "propose_from_donor"]
