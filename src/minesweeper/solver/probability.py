"""Exact local and globally weighted mine probabilities."""

from dataclasses import dataclass
from fractions import Fraction
from math import comb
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


@dataclass(frozen=True)
class GlobalProbabilityResult:
    """Globally weighted probabilities and the exact number of arrangements.

    Probabilities and arrangement count are None if a required count is
    incomplete or the global constraints are contradictory.
    """

    status: ModelCountStatus
    probabilities: tuple[tuple[Coordinate, Fraction], ...] | None
    safe: tuple[Coordinate, ...]
    mines: tuple[Coordinate, ...]
    arrangements: int | None
    # Unlike arrangements, normalization preserves a calculated zero.
    normalization: int | None = None
    outside_weights: tuple[tuple[tuple[int, int], ...], ...] = ()
    unconstrained_count: int = 0
    unconstrained_numerator: int | None = None


def _convolve(left: dict[int, int], right: dict[int, int]) -> dict[int, int]:
    result: dict[int, int] = {}
    for a, x in left.items():
        for b, y in right.items():
            result[a + b] = result.get(a + b, 0) + x * y
    return result


def global_probabilities(component_counts: Iterable[ModelCountResult],
                         unconstrained: Iterable[Coordinate],
                         remaining_mines: int) -> GlobalProbabilityResult:
    """Weight component models by the number of compatible global arrangements.

    ``remaining_mines`` counts mines among the component and unconstrained
    variables, after subtracting already confirmed and deduced mines. All
    compatible full assignments receive equal weight. Component variables and
    unconstrained cells must be pairwise disjoint.
    """
    if type(remaining_mines) is not int or remaining_mines < 0:
        raise ValueError("remaining_mines must be a nonnegative integer")
    results = tuple(component_counts)
    unknown = tuple(unconstrained)
    if len(set(unknown)) != len(unknown):
        raise ValueError("unconstrained cells must be unique")
    if any(r.status == ModelCountStatus.CONTRADICTORY for r in results):
        return GlobalProbabilityResult(ModelCountStatus.CONTRADICTORY, None, (), (), None, unconstrained_count=len(unknown))
    if any(r.status != ModelCountStatus.COMPLETE for r in results):
        return GlobalProbabilityResult(ModelCountStatus.BUDGET_EXHAUSTED, None, (), (), None, unconstrained_count=len(unknown))
    counts = []
    seen = set(unknown)
    for result in results:
        count = result.counts
        if count is None:
            raise ValueError("complete model count result must contain counts")
        if count.total < 0:
            raise ValueError("model count cannot be negative")
        if count.total == 0:
            return GlobalProbabilityResult(ModelCountStatus.CONTRADICTORY, None, (), (), None, unconstrained_count=len(unknown))
        cells = [cell for cell, _ in count.cell_mine_counts]
        if len(set(cells)) != len(cells) or seen.intersection(cells):
            raise ValueError("component and unconstrained cells must be disjoint")
        seen.update(cells)
        counts.append(count)

    distributions = [dict(c.by_mines) for c in counts]
    prefix = [{0: 1}]
    for distribution in distributions:
        prefix.append(_convolve(prefix[-1], distribution))
    suffix = [{} for _ in range(len(counts) + 1)]
    suffix[-1] = {0: 1}
    for i in range(len(counts) - 1, -1, -1):
        suffix[i] = _convolve(distributions[i], suffix[i + 1])

    def choose(n: int, k: int) -> int:
        return comb(n, k) if 0 <= k <= n else 0

    arrangements = sum(n * choose(len(unknown), remaining_mines - mines)
                       for mines, n in prefix[-1].items())
    if not arrangements:
        return GlobalProbabilityResult(ModelCountStatus.CONTRADICTORY, None, (), (), None,
                                       normalization=arrangements, unconstrained_count=len(unknown))

    probabilities = []
    weights = []
    for i, count in enumerate(counts):
        others = _convolve(prefix[i], suffix[i + 1])
        outside = {
            k: sum(n * choose(len(unknown), remaining_mines - k - other_mines)
                   for other_mines, n in others.items())
            for k, _ in count.by_mines
        }
        weights.append(tuple(outside.items()))
        for cell, buckets in count.cell_mine_counts:
            numerator = sum(occurrences * outside[k] for k, occurrences in buckets)
            probabilities.append((cell, Fraction(numerator, arrangements)))
    unconstrained_numerator = None
    if unknown:
        numerator = sum(n * choose(len(unknown) - 1, remaining_mines - mines - 1)
                        for mines, n in prefix[-1].items())
        unconstrained_numerator = numerator
        probabilities.extend((cell, Fraction(numerator, arrangements)) for cell in unknown)
    ordered = tuple(sorted(probabilities))
    safe = tuple(cell for cell, chance in ordered if chance == 0)
    mines = tuple(cell for cell, chance in ordered if chance == 1)
    return GlobalProbabilityResult(ModelCountStatus.COMPLETE, ordered, safe, mines, arrangements,
                                   arrangements, tuple(weights), len(unknown), unconstrained_numerator)
