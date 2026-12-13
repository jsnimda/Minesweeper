from itertools import product
from random import Random

import pytest

from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.model_counting import ModelCountStatus, count_models


def component(size, *constraints):
    return Component(tuple((0, i) for i in range(size)), tuple(
        Constraint((1, i), frozenset((0, v) for v in cells), count)
        for i, (cells, count) in enumerate(constraints)))


def test_unique_solution_and_input_immutability():
    board = component(3, ([0, 1], 2), ([1, 2], 1))
    result = count_models(board)
    assert result.status == ModelCountStatus.COMPLETE
    assert result.counts.total == 1
    assert result.counts.by_mines == ((2, 1),)
    assert result.counts.cell_mine_counts == (((0, 0), ((2, 1),)),
                                               ((0, 1), ((2, 1),)), ((0, 2), ()))
    assert board == component(3, ([0, 1], 2), ([1, 2], 1))
    assert result == count_models(board)


def test_multiple_solutions_with_different_mine_totals():
    result = count_models(component(3, ([0, 1], 1), ([1, 2], 1)))
    assert result.counts.total == 2
    assert result.counts.by_mines == ((1, 1), (2, 1))
    assert result.counts.cell_mine_counts == (((0, 0), ((2, 1),)),
                                               ((0, 1), ((1, 1),)),
                                               ((0, 2), ((2, 1),)))


def test_contradiction_and_empty_component():
    result = count_models(component(1, ([0], 2)))
    assert result.status == ModelCountStatus.CONTRADICTORY
    assert result.counts.total == 0
    assert result.counts.by_mines == ()
    assert result.counts.cell_mine_counts == (((0, 0), ()),)
    empty = count_models(component(0))
    assert empty.status == ModelCountStatus.COMPLETE
    assert empty.counts.total == 1
    assert empty.counts.by_mines == ((0, 1),)


def test_budget_never_exposes_partial_counts():
    board = component(2, ([0, 1], 1))
    complete = count_models(board)
    assert complete.nodes == 3
    for budget in range(complete.nodes):
        result = count_models(board, budget)
        assert result.status == ModelCountStatus.BUDGET_EXHAUSTED
        assert result.counts is None
        assert result.nodes == budget
    assert count_models(board, complete.nodes) == complete
    assert count_models(component(1, ([0], 2)), 0).status == ModelCountStatus.BUDGET_EXHAUSTED


@pytest.mark.parametrize('budget', [-1, True, 1.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        count_models(component(1), budget)


def test_invalid_component():
    with pytest.raises(ValueError):
        count_models(Component(((0, 0), (0, 0)), ()))
    with pytest.raises(ValueError):
        count_models(Component((), (Constraint((0, 0), frozenset({(0, 1)}), 0),)))


def test_generated_components_against_brute_force():
    rng = Random(547)
    for size in range(7):
        for _ in range(100):
            constraints = []
            for _ in range(rng.randrange(1, 7)):
                cells = [i for i in range(size) if rng.randrange(2)]
                constraints.append((cells, rng.randrange(len(cells) + 2)))
            board = component(size, *constraints)
            models = [m for m in product((0, 1), repeat=size)
                      if all(sum(m[i] for i in cells) == count for cells, count in constraints)]
            result = count_models(board)
            assert result.status == (ModelCountStatus.COMPLETE if models else ModelCountStatus.CONTRADICTORY)
            assert result.counts.total == len(models)
            totals = sorted({sum(m) for m in models})
            assert result.counts.by_mines == tuple((k, sum(sum(m) == k for m in models)) for k in totals)
            assert result.counts.cell_mine_counts == tuple(
                ((0, i), tuple((k, n) for k in totals
                               if (n := sum(m[i] == 1 and sum(m) == k for m in models))))
                for i in range(size))
