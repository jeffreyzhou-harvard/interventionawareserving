"""Branch scheduling policy: when should a sibling branch's request run, wait, or go independent?

This is the client-side half of the scheduler described in the proposal. The engine verifies
whatever drafts exist; this module decides *ordering* so that drafts exist when they help:

* the donor branch (no donor of its own) always runs immediately;
* a sibling runs as soon as its donor has committed the same ``(agent, step)``;
* otherwise it waits up to ``max_wait_steps`` scheduler ticks, then runs independently;
* if recent acceptance for that branch is below ``min_accept_per_forward`` waiting is not worth
  it and the request runs independently right away.

Everything here is pure and unit-testable; the runner wires it to real requests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, Iterable, List, Mapping, Optional, Set, Tuple


class Action(str, Enum):
    RUN = "run"  # run now; drafts may be available
    WAIT = "wait"  # hold the request for another tick
    RUN_INDEPENDENT = "run_independent"  # run now without expecting drafts


@dataclass
class PolicyConfig:
    max_wait_steps: int = 1
    min_accept_per_forward: float = 1.0  # accepted drafts per verify forward
    history_window: int = 64


@dataclass
class PendingCall:
    branch: str
    agent: str
    step: int
    waited: int = 0


@dataclass
class AcceptanceHistory:
    """Rolling acceptance statistics per branch, fed from server stats or client estimates."""

    window: int = 64
    _hist: Dict[str, Deque[float]] = field(default_factory=dict)

    def record(self, branch: str, accepted_per_forward: float) -> None:
        q = self._hist.setdefault(branch, deque(maxlen=self.window))
        q.append(float(accepted_per_forward))

    def mean(self, branch: str) -> Optional[float]:
        q = self._hist.get(branch)
        if not q:
            return None
        return sum(q) / len(q)


def plan_order(branches: Iterable[str], lineage: Mapping[str, Optional[str]]) -> List[str]:
    """Donor-first topological order of branches (cycles raise)."""
    branches = list(dict.fromkeys(str(b) for b in branches))
    donors = {str(b): (None if d is None else str(d)) for b, d in lineage.items()}
    order: List[str] = []
    state: Dict[str, int] = {}  # 0 unvisited, 1 visiting, 2 done

    def visit(b: str, chain: Tuple[str, ...]) -> None:
        st = state.get(b, 0)
        if st == 2:
            return
        if st == 1:
            raise ValueError(f"lineage cycle: {' -> '.join(chain + (b,))}")
        state[b] = 1
        d = donors.get(b)
        if d is not None:
            visit(d, chain + (b,))
        state[b] = 2
        order.append(b)

    for b in branches:
        visit(b, ())
    return [b for b in order if b in branches] + [b for b in order if b not in branches]


def decide(
    call: PendingCall,
    lineage: Mapping[str, Optional[str]],
    donor_committed: Set[Tuple[str, str, int]],
    cfg: PolicyConfig,
    history: Optional[AcceptanceHistory] = None,
) -> Action:
    """Decide what to do with one pending agent call.

    Args:
        call: the sibling branch's pending request.
        lineage: ``branch -> donor``.
        donor_committed: set of ``(branch, agent, step)`` the server has finished.
        cfg: thresholds.
        history: optional rolling acceptance stats per branch.
    """
    donor = lineage.get(call.branch)
    if donor is None:
        return Action.RUN
    if (donor, call.agent, call.step) in donor_committed:
        return Action.RUN
    if history is not None:
        m = history.mean(call.branch)
        if m is not None and m < cfg.min_accept_per_forward:
            return Action.RUN_INDEPENDENT
    if call.waited < cfg.max_wait_steps:
        return Action.WAIT
    return Action.RUN_INDEPENDENT


def schedule_tick(
    pending: List[PendingCall],
    lineage: Mapping[str, Optional[str]],
    donor_committed: Set[Tuple[str, str, int]],
    cfg: PolicyConfig,
    history: Optional[AcceptanceHistory] = None,
) -> Tuple[List[PendingCall], List[PendingCall], List[PendingCall]]:
    """Partition pending calls into (run_with_drafts, run_independent, still_waiting).

    Calls that wait have their ``waited`` counter incremented.
    """
    run: List[PendingCall] = []
    independent: List[PendingCall] = []
    waiting: List[PendingCall] = []
    for call in pending:
        action = decide(call, lineage, donor_committed, cfg, history)
        if action is Action.RUN:
            run.append(call)
        elif action is Action.RUN_INDEPENDENT:
            independent.append(call)
        else:
            call.waited += 1
            waiting.append(call)
    return run, independent, waiting
