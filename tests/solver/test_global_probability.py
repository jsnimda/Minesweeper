from fractions import Fraction
from itertools import product
from random import Random

import pytest

from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.model_counting import ModelCountStatus, count_models
from minesweeper.solver.probability import global_probabilities


def component(offset, size, *constraints):
    return Component(tuple((0, offset + i) for i in range(size)), tuple(
        Constraint((1, i), frozenset((0, offset + v) for v in cells), count)
        for i, (cells, count) in enumerate(constraints)))


def test_global_weighting_components_and_unconstrained_cells():
    first = count_models(component(0, 3, ([0, 1], 1), ([1, 2], 1)))
    second = count_models(component(3, 2, ([0, 1], 1)))
    result = global_probabilities([first, second], [(0, 6), (0, 5)], 3)
    assert result.status == ModelCountStatus.COMPLETE
    assert result.arrangements == 6
    assert result.probabilities == (((0, 0), Fraction(1, 3)), ((0, 1), Fraction(2, 3)),
                                    ((0, 2), Fraction(1, 3)), ((0, 3), Fraction(1, 2)),
                                    ((0, 4), Fraction(1, 2)), ((0, 5), Fraction(1, 3)),
                                    ((0, 6), Fraction(1, 3)))
    assert result == global_probabilities([first, second], [(0, 5), (0, 6)], 3)


def test_globally_forced_cells():
    counts = count_models(component(0, 3, ([0, 1], 1), ([1, 2], 1)))
    result = global_probabilities([counts], [(0, 3)], 1)
    assert result.arrangements == 1
    assert result.safe == ((0, 0), (0, 2), (0, 3))
    assert result.mines == ((0, 1),)


def test_empty_cases_and_unconstrained_only():
    result = global_probabilities([], [], 0)
    assert result.arrangements == 1 and result.probabilities == ()
    assert global_probabilities([], [], 1).status == ModelCountStatus.CONTRADICTORY
    result = global_probabilities([], [(0, 0), (0, 1), (0, 2)], 2)
    assert result.arrangements == 3
    assert all(p == Fraction(2, 3) for _, p in result.probabilities)
    assert global_probabilities([], [(0, 0)], 0).safe == ((0, 0),)
    assert global_probabilities([], [(0, 0)], 1).mines == ((0, 0),)


def test_contradiction_and_incomplete_counts():
    counts = count_models(component(0, 2, ([0, 1], 1)))
    incomplete = count_models(component(2, 2, ([0, 1], 1)), 1)
    impossible = count_models(component(4, 1, ([0], 2)))
    for result, status in [(global_probabilities([counts], [], 0), ModelCountStatus.CONTRADICTORY),
                           (global_probabilities([counts, incomplete], [], 1), ModelCountStatus.BUDGET_EXHAUSTED),
                           (global_probabilities([incomplete, impossible], [], 1), ModelCountStatus.CONTRADICTORY)]:
        assert result.status == status
        assert result.probabilities is None and result.arrangements is None
        assert result.safe == result.mines == ()


def test_invalid_input():
    count = count_models(component(0, 1))
    for args in [([count, count], [], 1), ([count], [(0, 0)], 1), ([], [(0, 1), (0, 1)], 1),
                 ([], [], -1), ([], [], True)]:
        with pytest.raises(ValueError):
            global_probabilities(*args)


def test_generated_boards_against_brute_force():
    rng = Random(824)
    for _ in range(150):
        sizes = [rng.randrange(1, 4), rng.randrange(1, 4)]
        constraints = []
        counts = []
        offset = 0
        for size in sizes:
            local = []
            for _ in range(rng.randrange(1, 4)):
                cells = [i for i in range(size) if rng.randrange(2)]
                local.append((cells, rng.randrange(len(cells) + 1)))
                constraints.append(([offset + i for i in cells], local[-1][1]))
            counts.append(count_models(component(offset, size, *local)))
            offset += size
        unknown = [(0, offset + i) for i in range(rng.randrange(3))]
        size = offset + len(unknown)
        total = rng.randrange(size + 1)
        models = [m for m in product((0, 1), repeat=size) if sum(m) == total and
                  all(sum(m[i] for i in cells) == count for cells, count in constraints)]
        result = global_probabilities(counts, unknown, total)
        if not models:
            assert result.status == ModelCountStatus.CONTRADICTORY
            assert result.probabilities is None
        else:
            assert result.status == ModelCountStatus.COMPLETE
            assert result.arrangements == len(models)
            assert result.probabilities == tuple(((0, i), Fraction(sum(m[i] for m in models), len(models)))
                                                 for i in range(size))
