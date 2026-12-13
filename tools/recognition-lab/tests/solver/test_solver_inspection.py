from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency
from recognition_lab.inspection.solver_inspection import format_solver_cell_details, solver_cell_details


def fixture_result(*, status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT,
                   carried=False, workload=None):
    board = SimpleNamespace(rows=1, columns=5,
        visible_predictions=np.array([[VISIBLE_CLASSES.index(x) for x in
                                       ('one', 'hidden', 'flag', 'question_mark', 'hidden')]]),
        extraction_valid=np.ones((1, 5), dtype=bool), incremental_workload=workload)
    recognition = SimpleNamespace(board=board, carried_forward=carried)
    analysis = SimpleNamespace(method=AnalysisMethod.LOCAL_PROBABILITY, status=status,
        consistency=consistency, safe=((0, 1),), mines=((0, 2),),
        unresolved=((0, 3), (0, 4)),
        probabilities=(((0, 1), Fraction(0)), ((0, 2), Fraction(1)),
                       ((0, 3), Fraction(1, 3)), ((0, 4), None)))
    return recognition, SimpleNamespace(request=SimpleNamespace(recognition=recognition), analysis=analysis)


@pytest.mark.parametrize(('cell', 'state', 'probability', 'exact'), [
    ((0, 0), 'revealed', None, 'unknown'),
    ((0, 1), 'proven safe', Fraction(0), '0/1 (exact)'),
    ((0, 2), 'proven mine', Fraction(1), '1/1 (exact)'),
    ((0, 3), 'unresolved', Fraction(1, 3), '1/3 (exact)'),
    ((0, 4), 'unresolved', None, 'unknown'),
])
def test_cell_state_and_exact_probability(cell, state, probability, exact):
    recognition, result = fixture_result()
    details = solver_cell_details(recognition, cell, result)
    assert (details.state, details.probability) == (state, probability)
    text = format_solver_cell_details(details)
    assert 'Mine probability: ' + exact in text
    assert 'Method: local probability' in text
    assert 'Completion: complete' in text
    assert 'Consistency: proven consistent' in text
    assert 'confidence' not in text.lower()


def test_unavailable_selection_missing_analysis_and_contradiction():
    recognition, result = fixture_result()
    assert solver_cell_details(None, None, None).state == 'unavailable'
    assert solver_cell_details(recognition, None, result).state == 'unavailable'
    assert solver_cell_details(recognition, (1, 0), result).state == 'unavailable'
    assert solver_cell_details(recognition, (0, 1), None).state == 'unavailable'
    assert solver_cell_details(recognition, (0, 0), None).state == 'revealed'
    result.request.recognition = object()
    assert solver_cell_details(recognition, (0, 1), result).state == 'unavailable'
    result.request.recognition = recognition
    result.analysis.status = AnalysisStatus.CONTRADICTORY
    result.analysis.consistency = Consistency.CONTRADICTORY
    details = solver_cell_details(recognition, (0, 1), result)
    assert details.state == 'unavailable' and details.probability is None
    assert 'contradiction proven' in format_solver_cell_details(details)
    recognition.board.extraction_valid[0, 1] = False
    assert solver_cell_details(recognition, (0, 1), result).state == 'unavailable'


def test_budget_carried_and_unknown_consistency_warnings():
    recognition, result = fixture_result(status=AnalysisStatus.BUDGET_EXHAUSTED,
                                         consistency=Consistency.UNKNOWN, carried=True)
    details = solver_cell_details(recognition, (0, 1), result)
    text = format_solver_cell_details(details)
    assert details.state == 'proven safe' and details.probability == 0
    assert 'budget exhausted' in text and 'consistency is unknown' in text
    assert 'carried forward' in text
    recognition.carried_forward = False
    recognition.board.incremental_workload = SimpleNamespace(targeted=True, unrequested_slots=2)
    assert 'carried forward' in format_solver_cell_details(
        solver_cell_details(recognition, (0, 1), result, carried_geometry=True))
