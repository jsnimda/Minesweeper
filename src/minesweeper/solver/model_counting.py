"""Exact component model counts, without global mine-count weighting."""

from dataclasses import dataclass
from enum import Enum

from .board import Coordinate
from .components import Component
from .search import _traverse, _validate_search_input


class ModelCountStatus(str, Enum):
    COMPLETE = "complete"
    CONTRADICTORY = "contradictory"
    BUDGET_EXHAUSTED = "budget_exhausted"


@dataclass(frozen=True)
class ModelCounts:
    """Exact counts, sorted by mine total and coordinate; zero buckets omitted.

    Every component variable appears in ``cell_mine_counts``, including cells
    that are never mines. Counts describe this component alone.
    """

    total: int
    by_mines: tuple[tuple[int, int], ...]
    cell_mine_counts: tuple[tuple[Coordinate, tuple[tuple[int, int], ...]], ...]


@dataclass(frozen=True)
class ModelCountResult:
    """Counts are None on budget exhaustion; nodes counts visited search nodes."""

    status: ModelCountStatus
    counts: ModelCounts | None
    nodes: int


def count_models(component: Component, node_budget: int | None = None) -> ModelCountResult:
    """Enumerate models using a shared traversal; interrupted counts are discarded.

    A node is a partial assignment processed by propagation, including the root.
    An exhausted traversal with no models is contradictory and has exact zero
    counts. The optional budget must be a nonnegative integer.
    """
    variables = _validate_search_input(component, node_budget)
    total = 0
    by_mines: dict[int, int] = {}
    per_cell: dict[Coordinate, dict[int, int]] = {cell: {} for cell in variables}

    def visit(assignment: dict[Coordinate, int]) -> bool:
        nonlocal total
        total += 1
        mines = sum(assignment.values())
        by_mines[mines] = by_mines.get(mines, 0) + 1
        for cell, value in assignment.items():
            if value:
                buckets = per_cell[cell]
                buckets[mines] = buckets.get(mines, 0) + 1
        return False

    nodes, exhausted, _ = _traverse(component, {}, node_budget, visit)
    if exhausted:
        return ModelCountResult(ModelCountStatus.BUDGET_EXHAUSTED, None, nodes)
    counts = ModelCounts(total, tuple(sorted(by_mines.items())), tuple(
        (cell, tuple(sorted(per_cell[cell].items()))) for cell in sorted(variables)
    ))
    status = ModelCountStatus.COMPLETE if total else ModelCountStatus.CONTRADICTORY
    return ModelCountResult(status, counts, nodes)
