from fractions import Fraction

import pytest

from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.model_counting import ModelCountResult, ModelCounts, ModelCountStatus, count_models
from minesweeper.solver.probability import local_probabilities


def component(size, *constraints):
    return Component(tuple((0, i) for i in range(size)), tuple(
        Constraint((1, i), frozenset((0, v) for v in cells), count)
        for i, (cells, count) in enumerate(constraints)))


def test_distinct_probabilities_and_guarantees():
    board = component(5, ([0, 1, 2], 1), ([3], 0), ([4], 1))
    counts = count_models(board)
    result = local_probabilities(counts, [(9, 2), (9, 0)])
    assert result.status == ModelCountStatus.COMPLETE
    assert result.probabilities == (((0, 0), Fraction(1, 3)), ((0, 1), Fraction(1, 3)),
                                    ((0, 2), Fraction(1, 3)), ((0, 3), Fraction(0)),
                                    ((0, 4), Fraction(1)))
    assert result.safe == ((0, 3),)
    assert result.mines == ((0, 4),)
    assert result.unconstrained == ((9, 0), (9, 2))
    assert counts == count_models(board)
    assert result == local_probabilities(counts, [(9, 0), (9, 2)])


def test_multiple_mine_count_buckets_are_weighted_by_model_count():
    # Models have mine totals 1, 2, 2: the middle variable is mined once.
    board = component(4, ([0, 1, 2], 1), ([1, 3], 1))
    counts = count_models(board)
    assert counts.counts.by_mines == ((1, 1), (2, 2))
    result = local_probabilities(counts)
    assert result.probabilities == (((0, 0), Fraction(1, 3)), ((0, 1), Fraction(1, 3)),
                                    ((0, 2), Fraction(1, 3)), ((0, 3), Fraction(2, 3)))


def test_contradiction_and_budget_exhaustion_have_no_probabilities():
    board = component(2, ([0, 1], 1))
    for counts, status in [(count_models(board, 1), ModelCountStatus.BUDGET_EXHAUSTED),
                           (count_models(component(1, ([0], 2))), ModelCountStatus.CONTRADICTORY)]:
        result = local_probabilities(counts, [(8, 8)])
        assert result.status == status
        assert result.probabilities is None
        assert result.safe == result.mines == ()
        assert result.unconstrained == ((8, 8),)


def test_complete_zero_counts_are_contradictory():
    result = local_probabilities(ModelCountResult(ModelCountStatus.COMPLETE, ModelCounts(0, (), ()), 0))
    assert result.status == ModelCountStatus.CONTRADICTORY
    assert result.probabilities is None


def test_overlapping_unconstrained_cells_are_rejected():
    with pytest.raises(ValueError):
        local_probabilities(count_models(component(1)), [(0, 0)])
