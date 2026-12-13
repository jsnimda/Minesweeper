from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import skia

from minesweeper.solver.analysis import AnalysisStatus, Consistency
from recognition_lab.viewer.solver_visualization import (SAFE_COLOR, draw_solver_safe_cells,
                                                         solver_overlay_description,
                                                         visible_solver_result)


class Canvas:
    def __init__(self):
        self.rects = []

    def drawRect(self, rect, paint):
        self.rects.append(((rect.left(), rect.top(), rect.right(), rect.bottom()), paint.getColor()))


def result(*, status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT,
           carried=False, workload=None):
    board = SimpleNamespace(rows=2, columns=3, x_edges=np.array([1.25, 3.5, 8.75, 12.]),
                            y_edges=np.array([.5, 4.25, 11.5]), incremental_workload=workload)
    recognition = SimpleNamespace(board=board, carried_forward=carried)
    return SimpleNamespace(request=SimpleNamespace(recognition=recognition),
                           analysis=SimpleNamespace(safe=((0, 2), (1, 0)), mines=((1, 1),),
                                                    unresolved=((1, 2),), status=status,
                                                    consistency=consistency))


def test_safe_cell_mapping_and_transparency_for_both_views():
    value = result()
    controller = SimpleNamespace(current_result=value)
    canvas = Canvas()
    draw_solver_safe_cells(canvas, controller, True, 'Source image')
    assert canvas.rects == [((8.75, .5, 12., 4.25), SAFE_COLOR),
                            ((1.25, 4.25, 3.5, 11.5), SAFE_COLOR)]
    canvas = Canvas()
    draw_solver_safe_cells(canvas, controller, True, 'Recognized board')
    assert canvas.rects == [((64., 0., 96., 32.), SAFE_COLOR),
                            ((0., 32., 32., 64.), SAFE_COLOR)]
    assert 0 < skia.ColorGetA(SAFE_COLOR) < 255


def test_visibility_and_contradictions():
    value = result()
    controller = SimpleNamespace(current_result=value)
    for enabled, mode in [(False, 'Source image'), (True, 'Model input'), (True, 'Known mask')]:
        canvas = Canvas()
        draw_solver_safe_cells(canvas, controller, enabled, mode)
        assert canvas.rects == []
    controller.current_result = result(status=AnalysisStatus.CONTRADICTORY)
    assert visible_solver_result(controller, True, 'Source image') is None
    controller.current_result = result(consistency=Consistency.CONTRADICTORY)
    assert visible_solver_result(controller, True, 'Source image') is None


def test_budget_exhaustion_and_unknown_or_carried_recognition_are_explained():
    value = result(status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN,
                   carried=True)
    canvas = Canvas()
    draw_solver_safe_cells(canvas, SimpleNamespace(current_result=value), True, 'Source image')
    assert len(canvas.rects) == 2
    text = solver_overlay_description(value)
    assert 'consistency is unknown' in text
    assert 'carried forward' in text
    assert 'incomplete' in text
    assert 'carried forward' in solver_overlay_description(
        result(workload=SimpleNamespace(targeted=True, unrequested_slots=2)), carried_geometry=True)
    assert 'carried forward' not in solver_overlay_description(
        result(workload=SimpleNamespace(targeted=True, unrequested_slots=2)), carried_geometry=False)
    assert solver_overlay_description(None).endswith('unavailable or off.')
