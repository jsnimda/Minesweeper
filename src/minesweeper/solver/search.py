"""Deterministic binary search over a component's local constraints."""

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Mapping

from .board import Coordinate
from .components import Component


class SearchStatus(str, Enum):
    SATISFIABLE = "satisfiable"
    UNSATISFIABLE = "unsatisfiable"
    BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True)
class SearchResult:
    """Outcome, a sorted witness if satisfiable, and visited search nodes."""

    status: SearchStatus
    assignment: tuple[tuple[Coordinate, int], ...] | None
    nodes: int


def _propagate(component: Component, assignment: dict[Coordinate, int]) -> bool:
    """Apply zero/full rules in place; return false on contradiction."""
    while True:
        changed = False
        for constraint in component.constraints:
            remaining = constraint.mines
            unknown = []
            for cell in constraint.cells:
                if cell in assignment:
                    remaining -= assignment[cell]
                else:
                    unknown.append(cell)
            if remaining < 0 or remaining > len(unknown):
                return False
            if unknown and (remaining == 0 or remaining == len(unknown)):
                value = int(remaining != 0)
                for cell in unknown:
                    assignment[cell] = value
                changed = True
        if not changed:
            return True


def _traverse(component: Component, initial: dict[Coordinate, int],
              node_budget: int | None,
              visit: Callable[[dict[Coordinate, int]], bool]) -> tuple[int, bool, bool]:
    """Visit models until exhausted, budget reached, or visit returns true.

    Return node count, whether traversal exhausted its budget, and whether the
    visitor stopped it. Each popped partial assignment counts as one node.
    """
    stack = [initial.copy()]
    nodes = 0
    while stack:
        if node_budget is not None and nodes >= node_budget:
            return nodes, True, False
        assignment = stack.pop()
        nodes += 1
        if not _propagate(component, assignment):
            continue
        remaining = set(component.variables) - assignment.keys()
        if not remaining:
            if visit(assignment):
                return nodes, False, True
            continue
        # Count active constraints per variable, then use coordinates as a tie-break.
        degrees = {cell: 0 for cell in remaining}
        for constraint in component.constraints:
            for cell in constraint.cells & remaining:
                degrees[cell] += 1
        chosen = min(remaining, key=lambda cell: (-degrees[cell], cell))
        # LIFO traversal tries safe before mine.
        for value in (1, 0):
            child = assignment.copy()
            child[chosen] = value
            stack.append(child)
    return nodes, False, False


def _validate_search_input(component: Component, node_budget: int | None) -> set[Coordinate]:
    """Validate component structure and the shared traversal budget."""
    variables = set(component.variables)
    if len(variables) != len(component.variables):
        raise ValueError("component variables must be unique")
    if any(not constraint.cells <= variables for constraint in component.constraints):
        raise ValueError("constraint contains a variable outside the component")
    if node_budget is not None and (type(node_budget) is not int or node_budget < 0):
        raise ValueError("node_budget must be a nonnegative integer or None")
    return variables


def search(component: Component, initial_assignments: Mapping[Coordinate, int] | None = None,
           node_budget: int | None = None) -> SearchResult:
    """Find the first model, prove no model exists, or report budget exhaustion.

    A node is a partial assignment processed by propagation, including the root.
    A budget of zero performs no work. Assumptions must reference component
    variables and be integers 0 or 1. A contradictory assumption is a valid
    search input and yields unsatisfiable if the search completes.
    """
    variables = _validate_search_input(component, node_budget)
    initial = dict(initial_assignments) if initial_assignments is not None else {}
    if any(cell not in variables or type(value) is not int or value not in (0, 1)
           for cell, value in initial.items()):
        raise ValueError("initial assignments must map component variables to 0 or 1")
    witness = None

    def visit(assignment: dict[Coordinate, int]) -> bool:
        nonlocal witness
        witness = tuple(sorted(assignment.items()))
        return True

    nodes, exhausted, found = _traverse(component, initial, node_budget, visit)
    status = (SearchStatus.SATISFIABLE if found else
              SearchStatus.BUDGET_EXHAUSTED if exhausted else SearchStatus.UNSATISFIABLE)
    return SearchResult(status, witness, nodes)
