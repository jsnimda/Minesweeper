"""Board-level deduction using one independent CSP pass per component."""

from dataclasses import dataclass
from enum import Enum

from .board import Board, Coordinate
from .components import build_components
from .deduction import DeductionStatus, deduce_component
from .propagation import _deduce_with_known


class AnalysisStatus(str, Enum):
    COMPLETE = "complete"
    BUDGET_EXHAUSTED = "budget_exhausted"
    CONTRADICTORY = "contradictory"


class Consistency(str, Enum):
    CONSISTENT = "consistent"
    UNKNOWN = "unknown"
    CONTRADICTORY = "contradictory"


@dataclass(frozen=True)
class ComponentStatistics:
    variables: tuple[Coordinate, ...]
    status: DeductionStatus
    nodes: int
    search_calls: int


@dataclass(frozen=True)
class BoardAnalysis:
    safe: tuple[Coordinate, ...]
    mines: tuple[Coordinate, ...]
    unresolved: tuple[Coordinate, ...]
    status: AnalysisStatus
    consistency: Consistency
    contradictions: tuple[str, ...]
    nodes: int
    search_calls: int
    components: tuple[ComponentStatistics, ...]


def analyze_board(board: Board, node_budget: int | None = None) -> BoardAnalysis:
    """Run basic propagation and one CSP deduction pass per component.

    ``node_budget`` applies separately to each component. Completion describes
    this algorithm's pass, not global deduction completeness. A supplied total
    can couple locally satisfiable components; consistency remains unknown while
    unresolved cells remain. Budget exhaustion also leaves consistency unknown.
    On contradiction, no deductions are actionable and unresolved contains all
    originally unresolved cells. Results depend on correct input.
    """
    if node_budget is not None and (type(node_budget) is not int or node_budget < 0):
        raise ValueError("node_budget must be a nonnegative integer or None")
    original_unknown = tuple((r, c) for r, row in enumerate(board.cells)
                             for c, value in enumerate(row) if value == -1)
    partition = build_components(board)
    stats: list[ComponentStatistics] = []

    def contradiction(errors: tuple[str, ...]) -> BoardAnalysis:
        return BoardAnalysis((), (), original_unknown, AnalysisStatus.CONTRADICTORY,
                             Consistency.CONTRADICTORY, errors,
                             sum(s.nodes for s in stats), sum(s.search_calls for s in stats),
                             tuple(stats))

    basic = partition.propagation
    if basic.contradictions:
        return contradiction(basic.contradictions)
    safe, mines = set(basic.safe), set(basic.mines)
    for component in partition.components:
        result = deduce_component(component, node_budget)
        stats.append(ComponentStatistics(component.variables, result.status,
                                         result.nodes, result.search_calls))
        if result.status == DeductionStatus.CONTRADICTORY:
            return contradiction((f"contradictory component at {component.variables[0]}",))
        safe.update(result.safe)
        mines.update(result.mines)
    merged = _deduce_with_known(board, safe, mines)
    if merged.contradictions:
        return contradiction(merged.contradictions)
    exhausted = any(s.status == DeductionStatus.BUDGET_EXHAUSTED for s in stats)
    status = AnalysisStatus.BUDGET_EXHAUSTED if exhausted else AnalysisStatus.COMPLETE
    consistency = (Consistency.UNKNOWN if exhausted or (board.total_mines is not None and merged.unresolved)
                   else Consistency.CONSISTENT)
    return BoardAnalysis(merged.safe, merged.mines, merged.unresolved, status, consistency, (),
                         sum(s.nodes for s in stats), sum(s.search_calls for s in stats), tuple(stats))
