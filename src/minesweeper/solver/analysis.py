"""Board-level deduction and exact local or global probability analysis."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from typing import Callable, ContextManager

from .board import Board, Coordinate
from .components import Component, build_components
from .constraints import Constraint
from .deduction import DeductionStatus, deduce_component
from .model_counting import ModelCounts, ModelCountStatus, count_models
from .probability import global_probabilities, local_probabilities
from .propagation import _deduce_with_known


class AnalysisMode(str, Enum):
    DEDUCTION = "deduction"
    PROBABILITY = "probability"
    AUTO = "auto"


class AnalysisMethod(str, Enum):
    BASIC = "basic"
    DEDUCTION = "deduction"
    LOCAL_PROBABILITY = "local_probability"
    GLOBAL_PROBABILITY = "global_probability"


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
    safe: tuple[Coordinate, ...] = ()
    mines: tuple[Coordinate, ...] = ()


@dataclass(frozen=True)
class CountingStatistics:
    variables: tuple[Coordinate, ...]
    status: ModelCountStatus
    nodes: int
    partition_index: int
    constraints: tuple[Constraint, ...]
    model_total: int | None
    counts: ModelCounts | None = None
    outside_weights: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class GlobalWeighting:
    """Inputs at probability time and exact totals, including a computed zero."""
    total_mines: int
    confirmed_mines: int
    deduced_mines: int
    remaining_mines: int
    unconstrained_count: int
    normalization: int | None
    unconstrained_numerator: int | None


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
    mode: AnalysisMode = AnalysisMode.DEDUCTION
    method: AnalysisMethod = AnalysisMethod.DEDUCTION
    probabilities: tuple[tuple[Coordinate, Fraction | None], ...] | None = None
    counting: tuple[CountingStatistics, ...] = ()
    # None means decomposition never ran. Deduction statistics cover a prefix
    # of this partition. Counting may skip indices after substituting proofs.
    partition: tuple[Component, ...] | None = None
    global_weighting: GlobalWeighting | None = None


def analyze_board(board: Board, node_budget: int | None = None,
                  mode: AnalysisMode | str = AnalysisMode.DEDUCTION, *,
                  scope: Callable[[str], ContextManager] | None = None) -> BoardAnalysis:
    """Analyze a board with independent node budgets for each component/stage.

    ``scope`` optionally accepts a name and returns a context manager, such as
    Recognition Lab's ``trace_scope``. Its nested scopes cover only work that
    runs; no scopes are opened for individual search nodes. Probabilities list
    originally unresolved cells, with None for unavailable values. Local models
    are uniformly weighted; global probabilities use the total mine count.
    Completion is distinct from consistency. Results depend on correct input.
    """
    trace = scope if scope is not None else lambda _: nullcontext()
    with trace('Board analysis'):
        return _analyze_board(board, node_budget, mode, trace)


def _analyze_board(board, node_budget, mode, trace):
    if node_budget is not None and (type(node_budget) is not int or node_budget < 0):
        raise ValueError("node_budget must be a nonnegative integer or None")
    try:
        mode = AnalysisMode(mode)
    except ValueError as exc:
        raise ValueError("mode must be deduction, probability or auto") from exc
    method = AnalysisMethod.BASIC
    original_unknown = tuple((r, c) for r, row in enumerate(board.cells)
                             for c, value in enumerate(row) if value == -1)
    partition = build_components(board, scope=trace)
    stats: list[ComponentStatistics] = []
    counting: list[CountingStatistics] = []
    global_weighting = None

    def finish(safe: set[Coordinate], mines: set[Coordinate], status: AnalysisStatus,
               consistency: Consistency, errors: tuple[str, ...] = (),
               probabilities: tuple[tuple[Coordinate, Fraction | None], ...] | None = None
               ) -> BoardAnalysis:
        if status == AnalysisStatus.CONTRADICTORY:
            safe, mines, probabilities = set(), set(), None
        return BoardAnalysis(tuple(sorted(safe)), tuple(sorted(mines)),
                             tuple(sorted(set(original_unknown) - safe - mines)), status,
                             consistency, errors,
                             sum(s.nodes for s in stats) + sum(s.nodes for s in counting),
                             sum(s.search_calls for s in stats) + len(counting), tuple(stats),
                             mode, method, probabilities, tuple(counting),
                             None if partition.propagation.contradictions else partition.components,
                             global_weighting)

    def contradiction(errors: tuple[str, ...]) -> BoardAnalysis:
        return finish(set(), set(), AnalysisStatus.CONTRADICTORY, Consistency.CONTRADICTORY, errors)

    basic = partition.propagation
    if basic.contradictions:
        return contradiction(basic.contradictions)
    safe, mines = set(basic.safe), set(basic.mines)
    if mode == AnalysisMode.AUTO and safe:
        # Basic rules alone cannot establish satisfiability of unresolved clues.
        consistency = (Consistency.UNKNOWN if partition.components or
                       (board.total_mines is not None and basic.unresolved)
                       else Consistency.CONSISTENT)
        return finish(safe, mines, AnalysisStatus.COMPLETE, consistency)

    exhausted = False
    if mode in (AnalysisMode.DEDUCTION, AnalysisMode.AUTO):
        method = AnalysisMethod.DEDUCTION
        with trace('CSP deduction') if partition.components else nullcontext():
            for index, component in enumerate(partition.components, 1):
                with trace(f'CSP component {index}'):
                    result = deduce_component(component, node_budget)
                stats.append(ComponentStatistics(component.variables, result.status,
                                                 result.nodes, result.search_calls,
                                                 result.safe, result.mines))
                if result.status == DeductionStatus.CONTRADICTORY:
                    return contradiction((f"contradictory component at {component.variables[0]}",))
                safe.update(result.safe)
                mines.update(result.mines)
        with trace('Final propagation'):
            merged = _deduce_with_known(board, safe, mines)
        if merged.contradictions:
            return contradiction(merged.contradictions)
        safe, mines = set(merged.safe), set(merged.mines)
        exhausted = any(s.status == DeductionStatus.BUDGET_EXHAUSTED for s in stats)
        if mode == AnalysisMode.DEDUCTION or safe:
            status = AnalysisStatus.BUDGET_EXHAUSTED if exhausted else AnalysisStatus.COMPLETE
            consistency = (Consistency.UNKNOWN if exhausted or
                           (board.total_mines is not None and merged.unresolved)
                           else Consistency.CONSISTENT)
            return finish(safe, mines, status, consistency)

    method = (AnalysisMethod.GLOBAL_PROBABILITY if board.total_mines is not None
              else AnalysisMethod.LOCAL_PROBABILITY)
    counts = []
    with ExitStack() as count_scope:
        for index, component in enumerate(partition.components, 1):
            # Substitute deductions without regrouping or re-running CSP deduction.
            known = safe | mines
            remaining = tuple(v for v in component.variables if v not in known)
            if not remaining:
                continue
            if len(remaining) == len(component.variables):
                reduced = component.constraints
            else:
                reduced = tuple(Constraint(c.clue, c.cells - known, c.mines - len(c.cells & mines))
                                for c in component.constraints if c.cells - known)
            if not counts:
                count_scope.enter_context(trace('Model counting'))
            with trace(f'Model counting component {index}'):
                result = count_models(Component(remaining, reduced), node_budget)
            counts.append(result)
            counting.append(CountingStatistics(
                remaining, result.status, result.nodes, index - 1, reduced,
                result.counts.total if result.counts is not None else None, result.counts,
            ))
            if result.status == ModelCountStatus.CONTRADICTORY:
                return contradiction((f"contradictory component at {remaining[0]}",))

    probabilities: dict[Coordinate, Fraction | None] = {v: None for v in original_unknown}
    probabilities.update((v, Fraction(0)) for v in safe)
    probabilities.update((v, Fraction(1)) for v in mines)
    incomplete = any(c.status == ModelCountStatus.BUDGET_EXHAUSTED for c in counts)
    if board.total_mines is not None:
        confirmed = sum(value == -2 for row in board.cells for value in row)
        remaining_mines = board.total_mines - confirmed - len(mines)
        with trace('Global probability calculation'):
            result = global_probabilities(counts, (v for v in partition.unconstrained
                                                   if v not in safe and v not in mines), remaining_mines)
        global_weighting = GlobalWeighting(
            board.total_mines, confirmed, len(mines), remaining_mines, result.unconstrained_count,
            result.normalization, result.unconstrained_numerator,
        )
        if result.status == ModelCountStatus.COMPLETE:
            # Both sequences follow the same counting calls, including skipped partition indices.
            counting = [replace(stat, outside_weights=weights)
                        for stat, weights in zip(counting, result.outside_weights, strict=True)]
        if result.status == ModelCountStatus.CONTRADICTORY:
            return contradiction(("no globally compatible mine arrangement",))
        if result.probabilities is not None:
            probabilities.update(result.probabilities)
            safe.update(result.safe)
            mines.update(result.mines)
        consistency = Consistency.UNKNOWN if incomplete else Consistency.CONSISTENT
    else:
        with trace('Local probability calculation') if counts else nullcontext():
            for count in counts:
                result = local_probabilities(count)
                if result.probabilities is not None:
                    probabilities.update(result.probabilities)
                    safe.update(result.safe)
                    mines.update(result.mines)
        consistency = Consistency.UNKNOWN if incomplete else Consistency.CONSISTENT
    status = AnalysisStatus.BUDGET_EXHAUSTED if incomplete else AnalysisStatus.COMPLETE
    return finish(safe, mines, status, consistency, probabilities=tuple(sorted(probabilities.items())))
