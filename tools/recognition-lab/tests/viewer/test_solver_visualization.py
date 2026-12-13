from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import skia

from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency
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
                           analysis=SimpleNamespace(method=AnalysisMethod.DEDUCTION, safe=((0, 2), (1, 0)), mines=((1, 1),),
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


def test_exact_probability_colors_and_labels():
    from fractions import Fraction
    from recognition_lab.viewer.solver_visualization import probability_color, probability_label

    assert probability_color(Fraction(0)) == SAFE_COLOR
    assert probability_color(Fraction(1, 10**100)) == 0x66ffeb3b
    assert probability_color(Fraction(1, 2)) == 0x66ff9800
    assert probability_color(Fraction(1)) == 0x66dc2626
    colors = [probability_color(Fraction(i, 10)) for i in range(1, 11)]
    assert len(set(colors)) == len(colors)
    assert [probability_label(p) for p in (Fraction(0), Fraction(1, 10000), Fraction(1, 2),
                                          Fraction(9999, 10000), Fraction(1))] == [
                                              '0%', '<1%', '50%', '>99%', '100%']


def test_probability_mode_uses_actual_method_and_skips_revealed_or_unknown():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.viewer.solver_visualization import probability_color

    value = result()
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.array([
        [VISIBLE_CLASSES.index('hidden'), VISIBLE_CLASSES.index('hidden'), VISIBLE_CLASSES.index('one')],
        [VISIBLE_CLASSES.index('flag'), VISIBLE_CLASSES.index('question_mark'), VISIBLE_CLASSES.index('hidden')],
    ])
    value.analysis.mode = 'auto'
    value.analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    value.analysis.probabilities = (((0, 0), Fraction(0)), ((0, 1), None), ((0, 2), Fraction(1)),
                                    ((1, 0), Fraction(1, 3)), ((1, 1), Fraction(1)),
                                    ((1, 2), Fraction(1, 10**100)))
    canvas = Canvas()
    draw_solver_safe_cells(canvas, SimpleNamespace(current_result=value), True, 'Recognized board')
    assert canvas.rects == [((0., 0., 32., 32.), SAFE_COLOR),
                            ((0., 32., 32., 64.), probability_color(Fraction(1, 3))),
                            ((32., 32., 64., 64.), probability_color(Fraction(1))),
                            ((64., 32., 96., 64.), probability_color(Fraction(1, 10**100)))]
    assert 'Local mine probability' in solver_overlay_description(value)
    value.analysis.method = AnalysisMethod.GLOBAL_PROBABILITY
    assert 'Global mine probability' in solver_overlay_description(value)
    value.analysis.method = AnalysisMethod.DEDUCTION
    canvas = Canvas()
    draw_solver_safe_cells(canvas, SimpleNamespace(current_result=value), True, 'Recognized board')
    assert canvas.rects == [((64., 0., 96., 32.), SAFE_COLOR), ((0., 32., 32., 64.), SAFE_COLOR)]


def test_percentage_labels_require_space_and_can_be_disabled():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES

    class TextCanvas(Canvas):
        def __init__(self):
            super().__init__()
            self.labels = []
        def drawString(self, text, x, y, font, paint):
            self.labels.append(text)

    value = result()
    value.request.recognition.board.extraction_valid = np.ones((2, 3), dtype=bool)
    value.request.recognition.board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    value.analysis.method = AnalysisMethod.GLOBAL_PROBABILITY
    value.analysis.probabilities = (((0, 0), Fraction(0)), ((1, 1), Fraction(1)))
    controller = SimpleNamespace(current_result=value)
    canvas = TextCanvas()
    draw_solver_safe_cells(canvas, controller, True, 'Recognized board', labels=True, magnification=2)
    assert canvas.labels == ['0%', '100%']
    canvas = TextCanvas()
    draw_solver_safe_cells(canvas, controller, True, 'Recognized board', labels=True, magnification=.5)
    assert not canvas.labels and len(canvas.rects) == 2
    canvas = TextCanvas()
    draw_solver_safe_cells(canvas, controller, True, 'Recognized board', labels=False, magnification=2)
    assert not canvas.labels and len(canvas.rects) == 2
