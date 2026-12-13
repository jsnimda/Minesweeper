"""Exact local probabilities under uniform weighting of component models.

These probabilities do not account for a board-wide mine count or other
components. Cells outside the counted component remain unknown.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable

from .board import Coordinate
from .model_counting import ModelCountResult, ModelCountStatus


@dataclass(frozen=True)
class LocalProbabilityResult:
    """Sorted local probabilities, guaranteed cells, and unconstrained cells.

    Probabilities are None when enumeration did not complete or has no models.
    """

    status: ModelCountStatus
    probabilities: tuple[tuple[Coordinate, Fraction], ...] | None
    safe: tuple[Coordinate, ...]
    mines: tuple[Coordinate, ...]
    unconstrained: tuple[Coordinate, ...]


def local_probabilities(count_result: ModelCountResult,
                        unconstrained: Iterable[Coordinate] = ()) -> LocalProbabilityResult:
    """Convert exact model counts to local probabilities without further search.

    ``unconstrained`` identifies other unresolved cells whose probabilities are
    unknown. A complete result with zero models is treated as contradictory.
    """
    unknown = tuple(sorted(set(unconstrained)))
    if count_result.status != ModelCountStatus.COMPLETE:
        return LocalProbabilityResult(count_result.status, None, (), (), unknown)
    counts = count_result.counts
    if counts is None:
        raise ValueError("complete model count result must contain counts")
    if counts.total == 0:
        return LocalProbabilityResult(ModelCountStatus.CONTRADICTORY, None, (), (), unknown)
    if counts.total < 0:
        raise ValueError("model count cannot be negative")
    cells = [cell for cell, _ in counts.cell_mine_counts]
    if len(set(cells)) != len(cells) or set(cells) & set(unknown):
        raise ValueError("counted and unconstrained cells must be unique and disjoint")
    probabilities = tuple(sorted(
        (cell, Fraction(sum(count for _, count in buckets), counts.total))
        for cell, buckets in counts.cell_mine_counts
    ))
    if any(probability < 0 or probability > 1 for _, probability in probabilities):
        raise ValueError("cell mine counts must be between zero and the total")
    safe = tuple(cell for cell, probability in probabilities if probability == 0)
    mines = tuple(cell for cell, probability in probabilities if probability == 1)
    return LocalProbabilityResult(ModelCountStatus.COMPLETE, probabilities, safe, mines, unknown)
