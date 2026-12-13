from itertools import product
from random import Random

import pytest

from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.deduction import DeductionStatus, deduce_component


def component(size, *constraints):
    return Component(tuple((0, i) for i in range(size)), tuple(
        Constraint((1, i), frozenset((0, v) for v in cells), count)
        for i, (cells, count) in enumerate(constraints)))


def test_multiple_guarantees_and_propagation_after_proof():
    # The first two constraints force cell 2 safe only by search; the third
    # then forces cell 3 to be a mine by ordinary propagation.
    board = component(4, ([0, 1], 1), ([0, 1, 2], 1), ([2, 3], 1))
    result = deduce_component(board)
    assert result.status == DeductionStatus.COMPLETE
    assert result.safe == ((0, 2),)
    assert result.mines == ((0, 3),)
    assert result.unresolved == ((0, 0), (0, 1))
    assert result.search_calls == 3
    assert board == component(4, ([0, 1], 1), ([0, 1, 2], 1), ([2, 3], 1))


def test_witness_filtering_removes_both_safe_and_mine_candidates():
    result = deduce_component(component(2, ([0, 1], 1)))
    assert result.status == DeductionStatus.COMPLETE
    assert result.safe == result.mines == ()
    assert result.unresolved == ((0, 0), (0, 1))
    assert result.search_calls == 2


def test_multiple_safe_proofs_and_order():
    board = component(6, ([0, 1], 1), ([0, 1, 2], 1),
                      ([3, 4], 1), ([3, 4, 5], 1))
    result = deduce_component(board)
    assert result.safe == ((0, 2), (0, 5))
    assert result.mines == ()
    assert result.unresolved == ((0, 0), (0, 1), (0, 3), (0, 4))
    assert result == deduce_component(board)


def test_contradiction_and_budget_exhaustion():
    impossible = component(3, ([0, 1], 1), ([1, 2], 1), ([0, 2], 1))
    assert deduce_component(impossible).status == DeductionStatus.CONTRADICTORY
    interrupted = deduce_component(impossible, 1)
    assert interrupted.status == DeductionStatus.BUDGET_EXHAUSTED
    assert interrupted.nodes == 1
    assert interrupted.safe == interrupted.mines == ()
    assert interrupted.unresolved == ((0, 0), (0, 1), (0, 2))


def test_budget_retains_propagated_proofs():
    board = component(6, ([0, 1], 1), ([0, 1, 2], 1), ([2, 3], 1), ([4, 5], 1))
    complete = deduce_component(board)
    results = [deduce_component(board, n) for n in range(complete.nodes)]
    assert any(r.status == DeductionStatus.BUDGET_EXHAUSTED and
               r.safe == ((0, 2),) and r.mines == ((0, 3),) for r in results)
    assert all(r.nodes <= n for n, r in enumerate(results))
    assert deduce_component(board, complete.nodes).status == DeductionStatus.COMPLETE


@pytest.mark.parametrize('budget', [-1, True, 1.5])
def test_invalid_budget(budget):
    with pytest.raises(ValueError):
        deduce_component(component(1), budget)


def test_generated_components_against_brute_force():
    rng = Random(224)
    for size in range(1, 7):
        for _ in range(100):
            constraints = []
            for _ in range(rng.randrange(1, 7)):
                cells = [i for i in range(size) if rng.randrange(2)]
                constraints.append((cells, rng.randrange(len(cells) + 2)))
            board = component(size, *constraints)
            models = [values for values in product((0, 1), repeat=size)
                      if all(sum(values[i] for i in cells) == count
                             for cells, count in constraints)]
            result = deduce_component(board)
            if not models:
                assert result.status == DeductionStatus.CONTRADICTORY
                assert result.safe == result.mines == ()
            else:
                assert result.status == DeductionStatus.COMPLETE
                assert result.safe == tuple((0, i) for i in range(size)
                                            if all(m[i] == 0 for m in models))
                assert result.mines == tuple((0, i) for i in range(size)
                                             if all(m[i] == 1 for m in models))
                assert set(result.unresolved) == set(board.variables) - set(result.safe) - set(result.mines)
