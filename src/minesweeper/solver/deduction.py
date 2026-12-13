"""Guaranteed cells from exact component searches, subject to correct input."""

from dataclasses import dataclass
from enum import Enum

from .board import Coordinate
from .components import Component
from .constraints import Constraint
from .search import SearchStatus, _propagate, search


class DeductionStatus(str, Enum):
    COMPLETE = "complete"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CONTRADICTORY = "contradictory"


@dataclass(frozen=True)
class ComponentDeduction:
    """Ordered guarantees, remaining cells, status, and search work performed."""

    safe: tuple[Coordinate, ...]
    mines: tuple[Coordinate, ...]
    unresolved: tuple[Coordinate, ...]
    status: DeductionStatus
    nodes: int
    search_calls: int


def deduce_component(component: Component, node_budget: int | None = None) -> ComponentDeduction:
    """Prove all individually forced values, or retain proofs when budget runs out.

    The node budget is shared by all calls to search. No global mine-count
    constraints are considered. A complete result does not mean every variable
    is resolved; remaining cells have witnesses for both values.
    """
    if node_budget is not None and (type(node_budget) is not int or node_budget < 0):
        raise ValueError("node_budget must be a nonnegative integer or None")
    nodes = 0
    calls = 0
    proven: dict[Coordinate, int] = {}
    variables = set(component.variables)

    def run(working: Component, assumptions: dict[Coordinate, int] | None = None):
        nonlocal nodes, calls
        remaining = None if node_budget is None else node_budget - nodes
        result = search(working, assumptions, node_budget=remaining)
        nodes += result.nodes
        calls += 1
        return result

    def finish(status: DeductionStatus) -> ComponentDeduction:
        return ComponentDeduction(
            tuple(sorted(cell for cell, value in proven.items() if value == 0)),
            tuple(sorted(cell for cell, value in proven.items() if value == 1)),
            tuple(sorted(variables - proven.keys())), status, nodes, calls,
        )

    initial = run(component)
    if initial.status == SearchStatus.BUDGET_EXHAUSTED:
        return finish(DeductionStatus.BUDGET_EXHAUSTED)
    if initial.status == SearchStatus.UNSATISFIABLE:
        return finish(DeductionStatus.CONTRADICTORY)

    # Propagation is sound independently of the witness and uses no search nodes.
    _propagate(component, proven)
    witness = dict(initial.assignment)
    safe_candidates = {cell for cell in variables - proven.keys() if witness[cell] == 0}
    mine_candidates = {cell for cell in variables - proven.keys() if witness[cell] == 1}

    while safe_candidates or mine_candidates:
        remaining = variables - proven.keys()
        constraints = tuple(
            Constraint(c.clue, c.cells & remaining,
                       c.mines - sum(proven[v] for v in c.cells if v in proven))
            for c in component.constraints if c.cells & remaining
        )
        working = Component(tuple(sorted(remaining)), constraints)
        candidates = safe_candidates if safe_candidates else mine_candidates
        degree = {cell: sum(cell in c.cells for c in constraints) for cell in candidates}
        cell = min(candidates, key=lambda v: (-degree[v], v))
        expected = 0 if cell in safe_candidates else 1
        result = run(working, {cell: 1 - expected})
        if result.status == SearchStatus.BUDGET_EXHAUSTED:
            return finish(DeductionStatus.BUDGET_EXHAUSTED)
        if result.status == SearchStatus.UNSATISFIABLE:
            proven[cell] = expected
            _propagate(component, proven)
            safe_candidates.difference_update(proven)
            mine_candidates.difference_update(proven)
        else:
            witness = dict(result.assignment)
            safe_candidates = {v for v in safe_candidates if witness[v] == 0}
            mine_candidates = {v for v in mine_candidates if witness[v] == 1}

    return finish(DeductionStatus.COMPLETE)
