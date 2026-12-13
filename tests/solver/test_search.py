from itertools import product
from random import Random

import pytest

from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.search import SearchStatus, search


A, B, C = (0, 0), (0, 1), (0, 2)


def component(variables, *constraints):
    return Component(tuple(variables), tuple(Constraint((i, 0), frozenset(cells), count)
                                              for i, (cells, count) in enumerate(constraints)))


def test_unique_solution_and_propagation_at_root():
    board = component([A, B, C], ([A, B], 2), ([B, C], 1))
    result = search(board, node_budget=1)
    assert result.status == SearchStatus.SATISFIABLE
    assert result.assignment == ((A, 1), (B, 1), (C, 0))
    assert result.nodes == 1


def test_multiple_solutions_and_early_termination():
    board = component([A, B], ([A, B], 1))
    result = search(board, node_budget=2)
    assert result.status == SearchStatus.SATISFIABLE
    assert result.assignment == ((A, 0), (B, 1))
    assert result.nodes == 2


def test_unsatisfiable_and_budget_are_distinct():
    board = component([A, B, C], ([A, B], 1), ([B, C], 1), ([A, C], 1))
    assert search(board, node_budget=1).status == SearchStatus.BUDGET_EXHAUSTED
    assert search(board).status == SearchStatus.UNSATISFIABLE
    assert search(board).assignment is None
    assert search(board, node_budget=0).status == SearchStatus.BUDGET_EXHAUSTED


def test_assumptions_and_input_immutability():
    board = component([A, B], ([A, B], 1))
    assumptions = {A: 1}
    assert search(board, assumptions).assignment == ((A, 1), (B, 0))
    assert assumptions == {A: 1}
    assert board == component([A, B], ([A, B], 1))
    assert search(board, {A: 1, B: 1}).status == SearchStatus.UNSATISFIABLE


def test_empty_and_impossible_constraints():
    assert search(component([])).assignment == ()
    assert search(component([], ([], 1))).status == SearchStatus.UNSATISFIABLE
    assert search(component([A], ([A], -1))).status == SearchStatus.UNSATISFIABLE


@pytest.mark.parametrize('kwargs', [dict(initial_assignments={C: 1}),
                                   dict(initial_assignments={A: True}),
                                   dict(initial_assignments={A: 2}),
                                   dict(node_budget=-1), dict(node_budget=True)])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        search(component([A, B], ([A, B], 1)), **kwargs)


def test_generated_components_against_brute_force():
    rng = Random(42)
    for size in range(1, 7):
        variables = tuple((0, i) for i in range(size))
        for _ in range(100):
            constraints = []
            for _ in range(rng.randrange(1, 7)):
                cells = [v for v in variables if rng.randrange(2)]
                constraints.append((cells, rng.randrange(-1, len(cells) + 2)))
            board = component(variables, *constraints)
            assumptions = {v: rng.randrange(2) for v in variables if rng.randrange(5) == 0}
            models = []
            for values in product((0, 1), repeat=size):
                candidate = dict(zip(variables, values))
                if all(candidate[v] == value for v, value in assumptions.items()) and all(
                    sum(candidate[v] for v in cells) == count for cells, count in constraints
                ):
                    models.append(candidate)
            result = search(board, assumptions)
            assert result.status == (SearchStatus.SATISFIABLE if models else SearchStatus.UNSATISFIABLE)
            assert (dict(result.assignment) in models) if models else (result.assignment is None)


def test_selects_most_constrained_variable_before_coordinate_order():
    board = component([A, B, C], ([A, B], 1), ([B, C], 1))
    result = search(board, node_budget=2)
    assert result.assignment == ((A, 1), (B, 0), (C, 1))
    assert result.nodes == 2


def test_budget_exactly_covering_unsatisfiable_tree_proves_unsatisfiable():
    board = component([A, B, C], ([A, B], 1), ([B, C], 1), ([A, C], 1))
    result = search(board, node_budget=3)
    assert result.status == SearchStatus.UNSATISFIABLE
    assert result.nodes == 3
