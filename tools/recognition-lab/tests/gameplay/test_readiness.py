from fractions import Fraction
from types import SimpleNamespace

import numpy as np
from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisStatus, Consistency

from recognition_lab.gameplay_readiness import gameplay_readiness, plan_description


def context():
    board = SimpleNamespace(rows=1, columns=2, extraction_valid=np.ones((1, 2), dtype=bool),
                            visible_predictions=np.full((1, 2), VISIBLE_CLASSES.index('hidden')))
    recognition = SimpleNamespace(board=board, carried_forward=False)
    analysis = SimpleNamespace(safe=((0, 0),), mines=(), unresolved=((0, 1),), probabilities=None,
                               status=AnalysisStatus.COMPLETE, consistency=Consistency.UNKNOWN)
    result = SimpleNamespace(request=SimpleNamespace(recognition=recognition), analysis=analysis)
    session = SimpleNamespace(frame=SimpleNamespace(capture=object(), mapping=object()),
                              selection=SimpleNamespace(grid=lambda: SimpleNamespace(accepted_geometry=True)),
                              result=SimpleNamespace(carried_geometry=False))
    return session, SimpleNamespace(current_result=result), SimpleNamespace(cell=object())


def test_complete_auto_deductions_allow_unknown_consistency():
    session, solver, pipeline = context()
    errors, plan = gameplay_readiness(session, solver, pipeline)
    assert not errors and plan.reveal == ((0, 0),)
    assert '1 reveal' in plan_description(plan)


def test_guess_preview_requires_consistency_and_describes_local_risk():
    session, solver, pipeline = context()
    analysis = solver.current_result.analysis
    analysis.safe = ()
    analysis.probabilities = (((0, 1), Fraction(1, 3)),)
    errors, plan = gameplay_readiness(session, solver, pipeline)
    assert 'executable actions' in errors and not plan.reveal
    analysis.consistency = Consistency.CONSISTENT
    errors, plan = gameplay_readiness(session, solver, pipeline)
    assert not errors and 'lowest known risk 33.33%' in plan_description(plan)


def test_rejects_stale_predictions_incomplete_and_missing_capture():
    session, solver, pipeline = context()
    session.frame.capture = None
    solver.current_result.request.recognition.carried_forward = True
    solver.current_result.analysis.status = AnalysisStatus.BUDGET_EXHAUSTED
    errors, plan = gameplay_readiness(session, solver, pipeline, busy=True)
    assert len(errors) == 4 and plan is None


def test_readiness_uses_auto_flag_preference():
    session, solver, pipeline = context()
    analysis = solver.current_result.analysis
    analysis.safe = ()
    analysis.mines = ((0, 0),)
    errors, plan = gameplay_readiness(session, solver, pipeline, auto_flag=True)
    assert not errors and plan.flag == ((0, 0),)
    errors, plan = gameplay_readiness(session, solver, pipeline, auto_flag=False)
    assert 'executable actions' in errors and not plan.flag and not plan.unflag and not plan.reveal
