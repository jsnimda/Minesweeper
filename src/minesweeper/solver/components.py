"""Connected components of local constraints after basic propagation."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, ContextManager

from .board import Board, Coordinate
from .constraints import Constraint, build_constraints
from .propagation import DeductionResult, deduce


@dataclass(frozen=True)
class Component:
    """Sorted variables and clue-ordered reduced local constraints."""

    variables: tuple[Coordinate, ...]
    constraints: tuple[Constraint, ...]


@dataclass(frozen=True)
class ComponentResult:
    """Partition and its propagation result; no partition is returned on contradiction."""

    components: tuple[Component, ...]
    unconstrained: tuple[Coordinate, ...]
    propagation: DeductionResult


def build_components(board: Board, *, scope: Callable[[str], ContextManager] | None = None) -> ComponentResult:
    """Propagate, then partition remaining variables by local constraint connectivity.

    The global mine count participates in propagation but is not a graph edge;
    components may therefore still be coupled by that count. On contradiction,
    both partition fields are empty and details are in propagation.contradictions.
    """
    trace = scope if scope is not None else lambda _: nullcontext()
    with trace('Basic constraint propagation'):
        result = deduce(board)
    if result.contradictions:
        return ComponentResult((), (), result)
    with trace('Component decomposition'):
        return _partition_constraints(board, result)


def _partition_constraints(board: Board, result: DeductionResult) -> ComponentResult:
    safe, mines = set(result.safe), set(result.mines)
    reduced = []
    for constraint in build_constraints(board):
        cells = constraint.cells - safe - mines
        if cells:
            reduced.append(Constraint(constraint.clue, cells,
                                      constraint.mines - len(constraint.cells & mines)))

    by_variable: dict[Coordinate, list[int]] = {}
    for i, constraint in enumerate(reduced):
        for variable in constraint.cells:
            by_variable.setdefault(variable, []).append(i)

    components = []
    visited: set[Coordinate] = set()
    for start in sorted(by_variable):
        if start in visited:
            continue
        pending = [start]
        variables: set[Coordinate] = set()
        indexes: set[int] = set()
        while pending:
            variable = pending.pop()
            if variable in variables:
                continue
            variables.add(variable)
            for index in by_variable[variable]:
                if index not in indexes:
                    indexes.add(index)
                    pending.extend(reduced[index].cells - variables)
        visited.update(variables)
        components.append(Component(tuple(sorted(variables)),
                                    tuple(reduced[i] for i in sorted(indexes))))
    unconstrained = tuple(sorted(set(result.unresolved) - visited))
    return ComponentResult(tuple(components), unconstrained, result)
