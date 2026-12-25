from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisStatus, Consistency

from recognition_lab.gameplay import plan_step, select_guess


def board(*states):
    return SimpleNamespace(rows=1, columns=len(states), extraction_valid=np.ones((1, len(states)), dtype=bool),
                           visible_predictions=np.array([[VISIBLE_CLASSES.index(s) for s in states]]))


def analysis(*, safe=(), mines=(), unresolved=(), probabilities=(),
             status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT):
    return SimpleNamespace(safe=safe, mines=mines, unresolved=unresolved, probabilities=probabilities,
                           status=status, consistency=consistency)


def test_plan_orders_and_deduplicates_flag_changes_and_safe_reveals():
    value = analysis(safe=((0, 0), (0, 0)), mines=((0, 1), (0, 2)))
    plan = plan_step(value, board('flag', 'flag', 'hidden', 'flag'))
    assert plan.unflag == ((0, 0), (0, 3))
    assert plan.flag == ((0, 2),)
    assert plan.reveal == ((0, 0),)


def test_guess_uses_exact_known_probabilities_and_row_major_ties():
    value = analysis(unresolved=((0, 0), (0, 1), (0, 2), (0, 3)),
                     probabilities=(((0, 0), None), ((0, 1), Fraction(1, 3)),
                                    ((0, 2), Fraction(333, 1000)), ((0, 3), Fraction(333, 1000))))
    assert select_guess(value, board('hidden', 'hidden', 'flag', 'hidden')) == (Fraction(333, 1000), (0, 2))
    assert plan_step(value, board('hidden', 'hidden', 'flag', 'hidden')).reveal == ((0, 2),)
    value.safe = ((0, 1),)
    assert select_guess(value, board('hidden', 'hidden', 'flag', 'hidden')) is None


def test_guess_excludes_invalid_or_unsupported_cells():
    b = board('question_mark', 'hidden', 'hidden')
    b.extraction_valid[0, 1] = False
    value = analysis(unresolved=((0, 0), (0, 1), (0, 2)),
                     probabilities=(((0, 0), Fraction(0)), ((0, 1), Fraction(0)), ((0, 2), None)))
    assert select_guess(value, b) is None


@pytest.mark.parametrize('status,consistency', [
    (AnalysisStatus.BUDGET_EXHAUSTED, Consistency.CONSISTENT),
    (AnalysisStatus.CONTRADICTORY, Consistency.CONSISTENT),
    (AnalysisStatus.COMPLETE, Consistency.UNKNOWN),
    (AnalysisStatus.COMPLETE, Consistency.CONTRADICTORY),
])
def test_guess_requires_complete_consistent_analysis(status, consistency):
    value = analysis(unresolved=((0, 0),), probabilities=(((0, 0), Fraction(1, 2)),),
                     status=status, consistency=consistency)
    assert select_guess(value, board('hidden')) is None
    assert plan_step(value, board('hidden')).reveal == ()


@pytest.mark.parametrize('target', ['safe', 'mines'])
@pytest.mark.parametrize('state,valid', [
    ('question_mark', True), ('one', True), ('hidden', False), ('flag', False),
])
def test_plan_rejects_unsupported_or_invalid_targets(target, state, valid):
    b = board(state)
    b.extraction_valid[0, 0] = valid
    value = analysis(**{target: ((0, 0),)})
    with pytest.raises(ValueError, match='Unsupported or invalid gameplay target'):
        plan_step(value, b)


def test_disabling_auto_flag_only_unflags_reveal_targets():
    value = analysis(safe=((0, 0),), mines=((0, 1),))
    b = board('flag', 'hidden', 'flag')
    plan = plan_step(value, b, auto_flag=False)
    assert plan.unflag == ((0, 0),) and plan.flag == () and plan.reveal == ((0, 0),)
    enabled = plan_step(value, b, auto_flag=True)
    assert enabled.unflag == ((0, 0), (0, 2)) and enabled.flag == ((0, 1),)


def test_disabling_auto_flag_keeps_guess_and_necessary_unflag():
    value = analysis(mines=((0, 1),), unresolved=((0, 0), (0, 2)),
                     probabilities=(((0, 0), Fraction(1, 4)), ((0, 2), Fraction(1, 2))))
    plan = plan_step(value, board('flag', 'hidden', 'flag'), auto_flag=False)
    assert plan.unflag == ((0, 0),) and plan.flag == () and plan.reveal == ((0, 0),)
    assert plan.guess_probability == Fraction(1, 4)


@pytest.mark.parametrize('auto_flag', [True, False])
@pytest.mark.parametrize('consistency', [Consistency.UNKNOWN, Consistency.CONSISTENT])
def test_budget_only_reveals_safe_targets(auto_flag, consistency):
    value = analysis(safe=((0, 2), (0, 0)), mines=((0, 1),), unresolved=((0, 3),),
                     probabilities=(((0, 3), Fraction(1, 4)),),
                     status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=consistency)
    plan = plan_step(value, board('flag', 'hidden', 'hidden', 'flag'), auto_flag=auto_flag)
    assert plan.unflag == ((0, 0),) and not plan.flag
    assert plan.reveal == ((0, 0), (0, 2)) and plan.guess_probability is None


@pytest.mark.parametrize('status, consistency', [
    (AnalysisStatus.CONTRADICTORY, Consistency.UNKNOWN),
    (AnalysisStatus.BUDGET_EXHAUSTED, Consistency.CONTRADICTORY),
    ('failed', Consistency.UNKNOWN),
])
def test_unsupported_analysis_blocks_apparent_proofs(status, consistency):
    value = analysis(safe=((0, 0),), mines=((0, 1),), status=status, consistency=consistency)
    plan = plan_step(value, board('flag', 'hidden'))
    assert not (plan.unflag or plan.flag or plan.reveal)


def test_real_exhausted_component_deductions():
    from minesweeper.solver.analysis import analyze_board
    from minesweeper.solver.board import Board

    cells = [[1, -1, 1, 0, -1, -1, -1], [-1, -1, 2, 1, 1, -1, -1],
             [1, -1, -2, 1, 2, -1, -1], [-1, 1, -1, -1, -1, -1, 1]]
    value = analyze_board(Board(cells), node_budget=3)
    assert value.status == AnalysisStatus.BUDGET_EXHAUSTED and value.safe and value.mines
    visible = board(*(['hidden'] * 28))
    visible.rows, visible.columns = 4, 7
    visible.visible_predictions = visible.visible_predictions.reshape(4, 7)
    visible.extraction_valid = visible.extraction_valid.reshape(4, 7)
    plan = plan_step(value, visible)
    assert plan.reveal == tuple(sorted(value.safe)) and not plan.flag
