"""Request tags shared by the simulator client, the engine and the analysis.

Wire format (fields on the OpenAI-compatible request body, understood by the vendored engine):

* ``agent_id``  : the agent's identity, the same string in every branch. ScaleSim keys KV/LoRA
                  hold priorities on it and expects integer-like strings, so use ``"17"`` not
                  ``"agent-17"`` when running ScaleSim's prefetch path.
* ``branch_id`` : the world/branch the request belongs to, e.g. ``"0"`` (baseline), ``"1"``.
* ``sim_step``  : the simulation step (int). Together with ``agent_id`` it addresses the sibling
                  branch's output that may serve as draft tokens.

Stock OpenAI-compatible servers ignore the extra fields, so the same client works everywhere.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple


def normalize_agent(agent: Any) -> str:
    return str(agent)


def normalize_branch(branch: Any) -> str:
    return str(branch)


def normalize_step(step: Any) -> Optional[int]:
    return None if step is None else int(step)


def make_tags(branch: Any, agent: Any, step: Any) -> Dict[str, Any]:
    """Extra request-body fields for one agent call."""
    tags: Dict[str, Any] = {
        "agent_id": normalize_agent(agent),
        "branch_id": normalize_branch(branch),
    }
    s = normalize_step(step)
    if s is not None:
        tags["sim_step"] = s
    return tags


def record_key(branch: Any, agent: Any, step: Any) -> Tuple[str, str, Optional[int]]:
    """Canonical key used by the engine's draft registry and by the overlap analysis."""
    return (normalize_branch(branch), normalize_agent(agent), normalize_step(step))


def pair_key(agent: Any, step: Any) -> Tuple[str, Optional[int]]:
    """Key that aligns the same agent call across two branches."""
    return (normalize_agent(agent), normalize_step(step))
