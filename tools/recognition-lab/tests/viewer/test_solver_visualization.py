from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import skia

from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency
from recognition_lab.viewer.solver_visualization import (MINE_COLOR, SAFE_COLOR, draw_solver_overlay,
                                                         solver_overlay_description,
                                                         visible_solver_results)


class Canvas:
    def __init__(self):
        self.rects = []

    def drawRect(self, rect, paint):
        self.rects.append(((rect.left(), rect.top(), rect.right(), rect.bottom()), paint.getColor()))


def result(*, status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT):
    board = SimpleNamespace(rows=2, columns=3, x_edges=np.array([1.25, 3.5, 8.75, 12.]),
                            y_edges=np.array([.5, 4.25, 11.5]))
    recognition = SimpleNamespace(board=board)
    return SimpleNamespace(request=SimpleNamespace(recognition=recognition),
                           analysis=SimpleNamespace(method=AnalysisMethod.DEDUCTION, safe=((0, 2), (1, 0)), mines=((1, 1),),
                                                    unresolved=((1, 2),), status=status,
                                                    consistency=consistency))


def test_safe_cell_mapping_and_transparency_in_source():
    value = result()
    canvas = Canvas()
    draw_solver_overlay(canvas, value)
    assert canvas.rects == [((8.75, .5, 12., 4.25), SAFE_COLOR),
                            ((1.25, 4.25, 3.5, 11.5), SAFE_COLOR),
                            ((3.5, 4.25, 8.75, 11.5), MINE_COLOR)]
    assert 0 < skia.ColorGetA(SAFE_COLOR) < 255


def test_visibility_and_contradictions():
    value = result()
    controller = SimpleNamespace(results=lambda: ((0, value),))
    assert visible_solver_results(controller) == (value,)
    value = result(status=AnalysisStatus.CONTRADICTORY)
    assert visible_solver_results(controller) == ()
    value = result(consistency=Consistency.CONTRADICTORY)
    assert visible_solver_results(controller) == ()


def test_budget_exhaustion_and_unknown_consistency_are_explained():
    value = result(status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN)
    canvas = Canvas()
    draw_solver_overlay(canvas, value)
    assert len(canvas.rects) == 3
    text = solver_overlay_description(value)
    assert 'consistency is unknown' in text
    assert 'incomplete' in text
    assert solver_overlay_description(None).endswith('unavailable or off.')


def test_exact_probability_colors_and_labels():
    from fractions import Fraction
    from recognition_lab.viewer.solver_visualization import probability_color

    assert probability_color(Fraction(0)) == SAFE_COLOR
    assert probability_color(Fraction(1, 10**100)) == 0x66ffeb3b
    assert probability_color(Fraction(1, 2)) == 0x66ff9800
    assert probability_color(Fraction(1)) == 0x66dc2626
    colors = [probability_color(Fraction(i, 10)) for i in range(1, 11)]
    assert len(set(colors)) == len(colors)


def test_compact_probability_label_preserves_exact_endpoints_and_rounding():
    from fractions import Fraction
    from recognition_lab.viewer.solver_visualization import probability_label

    tiny = Fraction(1, 10**400)
    for risk, label in [
        (Fraction(0), '0%'), (tiny, '<1%'), (Fraction(1, 10000), '<1%'),
        (Fraction(1, 200), '<1%'), (Fraction(1, 199), '1%'),
        (Fraction(1, 3), '33%'), (Fraction(1, 2), '50%'),
        (Fraction(198, 199), '99%'), (Fraction(199, 200), '>99%'),
        (Fraction(9999, 10000), '>99%'), (1 - tiny, '>99%'), (Fraction(1), '100%'),
    ]:
        assert probability_label(risk) == label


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
    draw_solver_overlay(canvas, value)
    assert canvas.rects == [((1.25, .5, 3.5, 4.25), SAFE_COLOR),
                            ((1.25, 4.25, 3.5, 11.5), probability_color(Fraction(1, 3))),
                            ((3.5, 4.25, 8.75, 11.5), probability_color(Fraction(1))),
                            ((8.75, 4.25, 12., 11.5), probability_color(Fraction(1, 10**100)))]
    assert 'Local mine probability' in solver_overlay_description(value)
    value.analysis.method = AnalysisMethod.GLOBAL_PROBABILITY
    assert 'Global mine probability' in solver_overlay_description(value)
    value.analysis.method = AnalysisMethod.DEDUCTION
    canvas = Canvas()
    draw_solver_overlay(canvas, value)
    assert canvas.rects == [((8.75, .5, 12., 4.25), SAFE_COLOR), ((1.25, 4.25, 3.5, 11.5), SAFE_COLOR),
                            ((3.5, 4.25, 8.75, 11.5), MINE_COLOR)]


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
    value.analysis.safe = ()
    value.analysis.mines = ()
    value.analysis.probabilities = (((0, 0), Fraction(0)), ((1, 1), Fraction(1)))
    canvas = TextCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=20)
    assert canvas.labels == ['0%', '100%']
    canvas = TextCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=.5)
    assert not canvas.labels and len(canvas.rects) == 2
    canvas = TextCanvas()
    draw_solver_overlay(canvas, value, labels=False, magnification=20)
    assert not canvas.labels and len(canvas.rects) == 2


def test_guess_outline_uses_same_candidate_in_source():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.viewer.solver_visualization import GUESS_COLOR

    value = result()
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    value.analysis.safe = ()
    value.analysis.mines = ()
    value.analysis.unresolved = ((0, 1), (1, 2))
    value.analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    value.analysis.probabilities = (((1, 2), Fraction(1, 3)), ((0, 1), Fraction(1, 3)))
    from recognition_lab.gameplay import plan_step
    from recognition_lab.viewer.solver_visualization import draw_action_outlines
    canvas = Canvas()
    draw_solver_overlay(canvas, value, magnification=2, dpr=2)
    assert not any(color == GUESS_COLOR for _, color in canvas.rects)
    draw_action_outlines(canvas, value, plan_step(value.analysis, board), 2, 2)
    assert [rect for rect, color in canvas.rects if color == GUESS_COLOR] == [(3.5, .5, 8.75, 4.25)]


@pytest.mark.parametrize('status,consistency', [
    (AnalysisStatus.BUDGET_EXHAUSTED, Consistency.CONSISTENT),
    (AnalysisStatus.COMPLETE, Consistency.UNKNOWN),
])
def test_incomplete_or_unconfirmed_analysis_has_no_guess_outline(status, consistency):
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.viewer.solver_visualization import GUESS_COLOR

    value = result(status=status, consistency=consistency)
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    value.analysis.safe = ()
    value.analysis.mines = ()
    value.analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    value.analysis.probabilities = (((1, 2), Fraction(1, 3)),)
    canvas = Canvas()
    draw_solver_overlay(canvas, value)
    assert all(color != GUESS_COLOR for _, color in canvas.rects)


def test_basic_method_displays_proven_mines_in_source():
    value = result(consistency=Consistency.UNKNOWN)
    value.analysis.method = AnalysisMethod.BASIC
    canvas = Canvas()
    draw_solver_overlay(canvas, value)
    assert ((3.5, 4.25, 8.75, 11.5), MINE_COLOR) in canvas.rects


# --- LAB.SOLVER.VIS.1b coverage ---

def _wrapped(pattern):
    from recognition_lab.viewer.solver_visualization import probability_color
    return probability_color(pattern)


def test_evidence_based_classification_global_and_local():
    from minesweeper.solver.analysis import analyze_board
    from minesweeper.solver.board import Board
    from recognition_lab.viewer.solver_visualization import classify_probability_cells

    board = Board([[-1, 1, -1, 1, -1, -1, 1, -1, -1, -1]], 3)
    global_analysis = analyze_board(board, mode='probability')
    constrained = {(0, 0), (0, 2), (0, 4), (0, 5), (0, 7)}
    unconstrained = {(0, 8), (0, 9)}
    classification = classify_probability_cells(global_analysis)
    assert classification.safe == classification.mines == frozenset()
    assert classification.constrained == constrained
    assert classification.unconstrained == unconstrained
    assert classification.unknown == frozenset()
    assert all(dict(global_analysis.probabilities)[cell] is not None for cell in constrained | unconstrained)

    local_board = Board([[-1, 1, -1, 1, -1, -1, 1, -1, -1, -1]])
    local_analysis = analyze_board(local_board, mode='probability')
    assert local_analysis.method.value == 'local_probability'
    local = classify_probability_cells(local_analysis)
    assert local.constrained == frozenset(constrained)
    assert local.unconstrained == frozenset(unconstrained)
    assert all(dict(local_analysis.probabilities)[cell] is None for cell in unconstrained)
    assert local.unknown == frozenset()


def test_classification_reduced_counting_variables_and_proven_cells():
    from minesweeper.solver.analysis import analyze_board
    from minesweeper.solver.board import Board
    from recognition_lab.viewer.solver_visualization import classify_probability_cells

    board = Board([[-1, 2, -1, -1], [2, -1, -1, -1], [-1, 2, 3, -1]])
    analysis = analyze_board(board, mode='auto')
    assert len(analysis.counting) == 1
    count = analysis.counting[0]
    original = set(analysis.partition[count.partition_index].variables)
    reduced = set(count.variables)
    proven = set(analysis.safe) | set(analysis.mines)
    assert original - reduced
    assert (original - reduced) <= proven
    classification = classify_probability_cells(analysis)
    assert classification.constrained == frozenset(reduced - proven)
    assert classification.safe | classification.mines == frozenset(proven)
    assert not (classification.unconstrained & (original | proven))
    assert classification.unconstrained == frozenset({(0, 3)})


def test_classification_incomplete_contradictory_and_unavailable_evidence():
    from minesweeper.solver.analysis import (AnalysisMethod, AnalysisStatus, BoardAnalysis,
                                             Consistency, GlobalWeighting, analyze_board)
    from minesweeper.solver.board import Board
    from minesweeper.solver.components import Component
    from minesweeper.solver.model_counting import ModelCountStatus
    from recognition_lab.viewer.solver_visualization import classify_probability_cells

    contradictory = analyze_board(Board([[0, -1, 1]]), mode='probability')
    assert contradictory.status == AnalysisStatus.CONTRADICTORY
    assert classify_probability_cells(contradictory) == type(classify_probability_cells(contradictory))()

    incomplete = analyze_board(Board([[-1, 1, -1, -1]], 1), node_budget=0, mode='probability')
    assert incomplete.status == AnalysisStatus.BUDGET_EXHAUSTED
    incomplete_class = classify_probability_cells(incomplete)
    assert incomplete_class.unconstrained == frozenset()

    component = Component(((0, 0), (0, 1)), ())
    count = SimpleNamespace(partition_index=0, variables=((0, 0), (0, 1)),
                            status=ModelCountStatus.COMPLETE)
    base = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 2)), AnalysisStatus.COMPLETE,
                         Consistency.CONSISTENT, (), 0, 0,
                         (), method=AnalysisMethod.GLOBAL_PROBABILITY,
                         probabilities=(((0, 0), 1 / 4), ((0, 1), 1 / 2), ((0, 2), 3 / 4)),
                         counting=(count,), partition=(component,),
                         global_weighting=GlobalWeighting(2, 0, 0, 2, 1, 6, 1))
    from fractions import Fraction
    base = replace(base, probabilities=(((0, 0), Fraction(1, 4)), ((0, 1), Fraction(1, 2)),
                                        ((0, 2), Fraction(3, 4))))
    classified = classify_probability_cells(base)
    assert classified.constrained == frozenset({(0, 0), (0, 1)})
    assert classified.unconstrained == frozenset({(0, 2)})

    missing = replace(base, partition=None)
    conservative = classify_probability_cells(missing)
    assert conservative.constrained == conservative.unconstrained == frozenset()
    assert conservative.unknown == frozenset({(0, 0), (0, 1), (0, 2)})

    wrong_count = replace(base, global_weighting=replace(base.global_weighting, unconstrained_count=0))
    mismatch = classify_probability_cells(wrong_count)
    assert mismatch.unconstrained == frozenset()
    assert (0, 2) in mismatch.unknown

    incomplete_weight = replace(base, status=AnalysisStatus.BUDGET_EXHAUSTED,
                                consistency=Consistency.UNKNOWN,
                                global_weighting=replace(base.global_weighting, normalization=None))
    assert classify_probability_cells(incomplete_weight).unconstrained == frozenset()

    unknown_total = replace(base, method=AnalysisMethod.LOCAL_PROBABILITY, global_weighting=None)
    local = classify_probability_cells(unknown_total)
    assert local.unconstrained == frozenset()
    assert (0, 2) in local.unknown
    local_none = replace(unknown_total, probabilities=(((0, 0), Fraction(1, 4)),
                                                       ((0, 1), Fraction(1, 2)),
                                                       ((0, 2), None)))
    assert classify_probability_cells(local_none).unconstrained == frozenset({(0, 2)})

    duplicated = Component(((0, 1),), ())
    conflict = classify_probability_cells(replace(base, partition=(component, duplicated)))
    assert (0, 1) not in conflict.constrained and (0, 1) not in conflict.unconstrained

    missing_count = replace(base, counting=(SimpleNamespace(partition_index=0, variables=((0, 0),),
                                                            status=ModelCountStatus.BUDGET_EXHAUSTED),))
    partial = classify_probability_cells(missing_count)
    assert (0, 1) not in partial.constrained and (0, 1) in partial.unknown


def test_blue_gradient_endpoints_intermediates_and_alpha():
    from fractions import Fraction
    from recognition_lab.viewer.solver_visualization import (SAFE_COLOR, unconstrained_probability_color)

    assert unconstrained_probability_color(Fraction(0)) == 0x66B9E5FF
    assert unconstrained_probability_color(Fraction(1, 2)) == 0x66438EDB
    assert unconstrained_probability_color(Fraction(1)) == 0x66123A91
    values = [unconstrained_probability_color(Fraction(i, 10)) for i in range(11)]
    assert len(set(values)) == 11
    assert all((value >> 24) == 0x66 for value in values)
    assert unconstrained_probability_color(Fraction(1)) == unconstrained_probability_color(1.0)
    with pytest.raises(ValueError):
        unconstrained_probability_color(Fraction(3, 2))


def test_dual_colors_and_unconstrained_visibility_in_draw():
    from fractions import Fraction
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency, GlobalWeighting
    from minesweeper.solver.components import Component
    from minesweeper.solver.model_counting import ModelCountStatus
    from recognition_lab.viewer.solver_visualization import (MINE_COLOR, SAFE_COLOR, probability_color,
                                                             unconstrained_probability_color)

    class TextCanvas(Canvas):
        def __init__(self):
            super().__init__()
            self.labels = []
            self.rejected = []

        def drawString(self, text, x, y, font, paint):
            self.labels.append(text)

        def quickReject(self, rect):
            self.rejected.append(tuple(rect))
            return False

    board = SimpleNamespace(rows=1, columns=5,
                            x_edges=np.array([0., 1., 2., 3., 4., 5.]),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 5), dtype=bool),
                            visible_predictions=np.full((1, 5), 0))
    from cell_recognition.labels import VISIBLE_CLASSES
    board.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
    component = Component(((0, 0), (0, 1)), ())
    count = SimpleNamespace(partition_index=0, variables=((0, 0), (0, 1)),
                            status=ModelCountStatus.COMPLETE)
    probabilities = (((0, 0), Fraction(1, 4)), ((0, 1), Fraction(1, 2)),
                     ((0, 2), Fraction(3, 4)), ((0, 3), Fraction(0)), ((0, 4), Fraction(1)))
    analysis = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 2)), AnalysisStatus.COMPLETE,
                             Consistency.CONSISTENT, (), 0, 0,
                             (), method=AnalysisMethod.GLOBAL_PROBABILITY,
                             probabilities=probabilities,
                             counting=(count,), partition=(component,),
                             global_weighting=GlobalWeighting(2, 0, 0, 2, 1, 6, 1))
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    canvas = TextCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=40)
    colors = [color for _, color in canvas.rects]
    assert colors == [probability_color(Fraction(1, 4)), probability_color(Fraction(1, 2)),
                      unconstrained_probability_color(Fraction(3, 4)), SAFE_COLOR, MINE_COLOR]
    assert canvas.labels == ['25%', '50%', '75%', '0%', '100%']

    unified = TextCanvas()
    draw_solver_overlay(unified, value, labels=True, magnification=40,
                        separate_unconstrained_colors=False)
    assert [color for _, color in unified.rects][2] == probability_color(Fraction(3, 4))

    hidden = TextCanvas()
    hits = []
    draw_solver_overlay(hidden, value, labels=True, magnification=40,
                        unconstrained_probabilities=False, annotation_hits=hits)
    assert len(hidden.rects) == 4
    assert ((2.0, 0.0, 3.0, 1.0), unconstrained_probability_color(Fraction(3, 4))) not in hidden.rects
    assert SAFE_COLOR in [color for _, color in hidden.rects]
    assert MINE_COLOR in [color for _, color in hidden.rects]
    assert hidden.labels == ['25%', '50%', '0%', '100%']
    assert [hit.cell for hit in hits] == [(0, 0), (0, 1), (0, 3), (0, 4)]
    assert all(hit.cell != (0, 2) for hit in hits)


def test_action_outlines_use_explicit_plan_only():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.gameplay import GameplayPlan
    from recognition_lab.viewer.solver_visualization import (GUESS_COLOR, REVEAL_OUTLINE_COLOR,
                                                             draw_action_outlines)

    value = result()
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    board.visible_predictions[0, 0] = VISIBLE_CLASSES.index('flag')
    analysis = value.analysis
    analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    analysis.safe = ((0, 0), (1, 2))
    analysis.probabilities = (((0, 0), Fraction(0)), ((1, 2), Fraction(0)))
    canvas = Canvas()
    draw_solver_overlay(canvas, value, magnification=20, dpr=2)
    assert not any(color == GUESS_COLOR for _, color in canvas.rects)
    plan = GameplayPlan(unflag=((0, 0),), flag=(), reveal=((0, 0), (1, 2)))
    draw_action_outlines(canvas, value, plan, 20, 2)
    outlines = [(rect, color) for rect, color in canvas.rects if color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR)]
    assert outlines == [((1.25, .5, 3.5, 4.25), REVEAL_OUTLINE_COLOR),
                        ((8.75, 4.25, 12., 11.5), REVEAL_OUTLINE_COLOR)]
    guess = Canvas()
    draw_action_outlines(guess, value,
                         GameplayPlan((), (), ((1, 2),), Fraction(1, 3)), 20, 2)
    assert [(rect, color) for rect, color in guess.rects if color == GUESS_COLOR] == [
        ((8.75, 4.25, 12., 11.5), GUESS_COLOR)]
    # Yellow only for a single actual guess cell, never for incomplete plans.
    draw_action_outlines(guess, value, GameplayPlan((), (), ()), 20, 2)
    assert len([item for item in guess.rects if item[1] == GUESS_COLOR]) == 1


@pytest.mark.parametrize('status,consistency', [
    (AnalysisStatus.BUDGET_EXHAUSTED, Consistency.UNKNOWN),
    (AnalysisStatus.COMPLETE, Consistency.UNKNOWN),
])
def test_budget_and_incomplete_plans_never_outline_guess(status, consistency):
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.gameplay import plan_step
    from recognition_lab.viewer.solver_visualization import GUESS_COLOR, REVEAL_OUTLINE_COLOR, draw_action_outlines

    value = result(status=status, consistency=consistency)
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    analysis = value.analysis
    analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    analysis.safe = ((0, 2),)
    analysis.probabilities = (((0, 2), Fraction(0)), ((1, 2), Fraction(1, 3)))
    plan = plan_step(analysis, board)
    canvas = Canvas()
    draw_action_outlines(canvas, value, plan, 20, 2)
    assert any(color == REVEAL_OUTLINE_COLOR for _, color in canvas.rects)
    assert not any(color == GUESS_COLOR for _, color in canvas.rects)
    if status == AnalysisStatus.BUDGET_EXHAUSTED:
        assert plan.guess_probability is None


class VectorCanvas(Canvas):
    def __init__(self):
        super().__init__()
        self.lines = []
        self.paths = []
        self.texts = []

    def save(self):
        pass

    def restore(self):
        pass

    def clipRect(self, rect, *args):
        pass

    def drawLine(self, x1, y1, x2, y2, paint):
        self.lines.append((x1, y1, x2, y2, paint.getColor()))

    def drawPath(self, path, paint):
        bounds = path.getBounds()
        self.paths.append(((bounds.left(), bounds.top(), bounds.right(), bounds.bottom()),
                           paint.getColor()))

    def drawString(self, text, *args):
        self.texts.append(text)

    def quickReject(self, rect):
        return False


def test_flag_symbols_and_recognized_flag_indicators():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency
    from recognition_lab.viewer.solver_symbols import (INCORRECT_FLAG_COLOR, MINE_FLAG_COLOR,
                                                       UNVERIFIED_FLAG_COLOR)

    board = SimpleNamespace(rows=1, columns=4,
                            x_edges=np.array([0., 1., 2., 3., 4.]),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 4), dtype=bool),
                            visible_predictions=np.array([[VISIBLE_CLASSES.index(name) for name in
                                                           ('hidden', 'flag', 'flag', 'flag')]]))
    analysis = BoardAnalysis((), (), (), AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0,
                             (), method=AnalysisMethod.LOCAL_PROBABILITY,
                             probabilities=(((0, 0), Fraction(1)), ((0, 1), Fraction(1, 2)),
                                            ((0, 2), Fraction(0)), ((0, 3), Fraction(1))),
                             counting=(), partition=())
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                    identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    original = board.visible_predictions.copy()
    canvas = VectorCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=40)
    assert np.array_equal(board.visible_predictions, original)
    assert len(canvas.paths) == 1
    path_bounds, path_color = canvas.paths[0]
    assert path_color == MINE_FLAG_COLOR
    assert 0 <= path_bounds[0] < path_bounds[2] <= 1
    assert 0 <= path_bounds[1] < path_bounds[3] <= 1
    pole_lines = [line for line in canvas.lines if line[4] == MINE_FLAG_COLOR and 0 <= line[0] < 1]
    amber_lines = [line for line in canvas.lines if line[4] == UNVERIFIED_FLAG_COLOR]
    red_cross = [line for line in canvas.lines if line[4] == INCORRECT_FLAG_COLOR and 2 <= line[0] < 3]
    assert len(amber_lines) == 2 and all(1 <= line[0] < 2 for line in amber_lines)
    assert len(red_cross) == 2 and all(2 <= line[0] < 3 for line in red_cross)
    assert len(pole_lines) == 1
    assert not any(3 <= line[0] < 4 for line in canvas.lines)
    assert canvas.texts == ['100%', '50%', '0%']
    assert not any(path_bounds[0] >= 3 for path_bounds, _ in canvas.paths)


def test_symbols_clip_to_fractional_non_square_cells_and_avoid_labels():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency
    from recognition_lab.viewer.cell_labels import CellLabels
    from recognition_lab.viewer.solver_symbols import MINE_FLAG

    batch = CellLabels(20, 1, 'plain')
    rect = skia.Rect.MakeLTRB(10.25, 4.5, 17.75, 9.25)
    batch.add(rect, 'probability', '100%', hit=([], None, (0, 0)), board_id=1)
    batch.add_symbol(rect, MINE_FLAG, board_id=1)
    placements = next(iter(batch._ordered()))[2]
    probability = next(item for item in placements if item.kind == 'probability')
    symbol = next(item for item in placements if item.kind == 'symbol')
    pl, pt, pr, pb = probability.bounds
    sl, st, sr, sb = symbol.bounds
    assert pr <= sl or sr <= pl or pb <= st or sb <= pt
    assert 0 <= sl < sr <= 7.5 and 0 <= st < sb <= 4.75

    board = SimpleNamespace(rows=1, columns=1,
                            x_edges=np.array([10.25, 17.75]),
                            y_edges=np.array([4.5, 9.25]),
                            extraction_valid=np.ones((1, 1), dtype=bool),
                            visible_predictions=np.array([[VISIBLE_CLASSES.index('hidden')]]))
    analysis = BoardAnalysis((), ((0, 0),), (), AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0,
                             (), method=AnalysisMethod.BASIC)
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board)),
                            analysis=analysis)
    canvas = VectorCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=10)
    assert len(canvas.paths) == 1
    (left, top, right, bottom), _ = canvas.paths[0]
    assert 10.25 <= left < right <= 17.75 and 4.5 <= top < bottom <= 9.25


def test_symbol_vector_rendering_is_clipped_inside_fractional_cell():
    import numpy as np
    from recognition_lab.viewer.cell_labels import CellLabels
    from recognition_lab.viewer.solver_symbols import MINE_FLAG

    batch = CellLabels(10, 1, 'plain')
    rect = skia.Rect.MakeLTRB(10.25, 4.5, 17.75, 9.25)
    batch.add_symbol(rect, MINE_FLAG, board_id=1)
    surface = skia.Surface(220, 120)
    canvas = surface.getCanvas()
    canvas.clear(0)
    canvas.scale(10, 10)
    batch.draw(canvas)
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    ys, xs = np.where(pixels[:, :, 3] > 0)
    assert len(xs)
    assert xs.min() >= int(10.25 * 10)
    assert xs.max() <= int(np.ceil(17.75 * 10))
    assert ys.min() >= int(4.5 * 10)
    assert ys.max() <= int(np.ceil(9.25 * 10))
    assert (pixels[ys, xs, 0] > pixels[ys, xs, 2]).any()


# --- VIS.1b final review regressions ---

class ReviewCanvas:
    def __init__(self):
        self.rects = []
        self.labels = []
        self.lines = []
        self.paths = []
        self.rejected = []

    def drawRect(self, rect, paint):
        self.rects.append((tuple(rect), paint.getColor()))

    def drawLine(self, x1, y1, x2, y2, paint):
        self.lines.append((x1, y1, x2, y2, paint.getColor()))

    def drawPath(self, path, paint):
        bounds = path.getBounds()
        self.paths.append(((bounds.left(), bounds.top(), bounds.right(), bounds.bottom()),
                           paint.getColor()))

    def drawString(self, text, *args):
        self.labels.append(text)

    def quickReject(self, rect):
        self.rejected.append(tuple(rect))
        return False

    def save(self): pass
    def restore(self): pass
    def clipRect(self, *args): pass


def test_certainty_fallback_endpoint_none_and_absent_probability_entries():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency
    from recognition_lab.viewer.solver_visualization import MINE_COLOR, SAFE_COLOR

    board = SimpleNamespace(rows=1, columns=6,
                            x_edges=np.arange(7, dtype=float),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 6), dtype=bool),
                            visible_predictions=np.full((1, 6), VISIBLE_CLASSES.index('hidden')))
    safe = ((0, 0), (0, 2), (0, 4))
    mines = ((0, 1), (0, 3), (0, 5))
    probabilities = (((0, 0), Fraction(0)), ((0, 1), Fraction(1)),
                     ((0, 2), None), ((0, 3), None), ((0, 4), None))
    analysis = BoardAnalysis(safe, mines, (), AnalysisStatus.COMPLETE, Consistency.CONSISTENT,
                             (), 0, 0, (), method=AnalysisMethod.GLOBAL_PROBABILITY,
                             probabilities=probabilities, counting=(), partition=(),
                             global_weighting=None)
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                    identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    canvas = ReviewCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=20)
    fills = [color for _, color in canvas.rects]
    assert fills.count(SAFE_COLOR) == 3 and fills.count(MINE_COLOR) == 3
    assert len(canvas.rects) == 6
    # Only explicitly published endpoints receive probability labels.
    assert canvas.labels == ['0%', '100%']
    # Mine symbols are queued once per proven mine cell, not duplicated.
    assert len([path for path, color in canvas.paths if color == 0xFFDC2626]) == 3
    assert len(canvas.lines) == 3
    assert all(color == 0xFFDC2626 for *_, color in canvas.lines)
    assert np.array_equal(board.visible_predictions, np.full((1, 6), VISIBLE_CLASSES.index('hidden')))


def test_real_solver_classification_representative_evidence():
    from minesweeper.solver.analysis import (AnalysisMethod, AnalysisStatus, Consistency,
                                             analyze_board)
    from minesweeper.solver.board import Board
    from recognition_lab.viewer.solver_visualization import classify_probability_cells

    def check(analysis, *, expected_unconstrained=None, expected_safe=(), expected_mines=(),
              expected_constrained=None, expect_complete=True):
        classification = classify_probability_cells(analysis)
        if analysis.status == AnalysisStatus.CONTRADICTORY:
            assert classification.safe == classification.mines == frozenset()
            assert classification.constrained == classification.unconstrained == frozenset()
            assert classification.unknown == frozenset()
            return classification
        assert set(analysis.safe) <= set(classification.safe)
        assert set(analysis.mines) <= set(classification.mines)
        if expected_safe is not None:
            assert set(expected_safe) <= set(classification.safe)
        if expected_mines is not None:
            assert set(expected_mines) <= set(classification.mines)
        if expected_unconstrained is not None:
            assert classification.unconstrained == frozenset(expected_unconstrained)
        if expected_constrained is not None:
            assert classification.constrained == frozenset(expected_constrained)
        if expect_complete and analysis.method in (AnalysisMethod.LOCAL_PROBABILITY,
                                                   AnalysisMethod.GLOBAL_PROBABILITY):
            component_vars = {cell for component in (analysis.partition or ())
                              for cell in component.variables}
            expected = set(analysis.unresolved) - component_vars
            assert classification.unconstrained == frozenset(expected)
            assert set(classification.unconstrained) <= set(analysis.unresolved)
            assert not set(classification.unconstrained) & component_vars
            if classification.unconstrained:
                if analysis.method == AnalysisMethod.GLOBAL_PROBABILITY:
                    weighting = analysis.global_weighting
                    assert len(classification.unconstrained) == weighting.unconstrained_count
                for cell in classification.unconstrained:
                    probability = dict(analysis.probabilities or ()).get(cell)
                    assert probability is None or 0 < probability < 1
        return classification

    no_components_global = analyze_board(Board([[-1, -1, -1]], 1), mode='probability')
    assert no_components_global.method == AnalysisMethod.GLOBAL_PROBABILITY
    check(no_components_global,
          expected_unconstrained=((0, 0), (0, 1), (0, 2)),
          expected_constrained=())

    no_components_local = analyze_board(Board([[-1, -1, -1]]), mode='probability')
    assert no_components_local.method == AnalysisMethod.LOCAL_PROBABILITY
    check(no_components_local,
          expected_unconstrained=((0, 0), (0, 1), (0, 2)),
          expected_constrained=())
    assert all(probability is None for _, probability in no_components_local.probabilities)

    one_component_uncertain = analyze_board(Board([[-1, 1, -1, -1, -1]], 2),
                                            mode='probability')
    check(one_component_uncertain,
          expected_unconstrained=((0, 3), (0, 4)),
          expected_constrained=((0, 0), (0, 2)))

    one_component_safe_endpoint = analyze_board(Board([[-1, 1, -1, -1]], 1),
                                                mode='probability')
    classification = check(one_component_safe_endpoint,
                           expected_unconstrained=(), expected_safe=((0, 3),))
    assert (0, 3) in classification.safe
    assert one_component_safe_endpoint.global_weighting.unconstrained_count == 1
    assert one_component_safe_endpoint.global_weighting.unconstrained_numerator == 0

    one_component_mine_endpoint = analyze_board(Board([[-1, 1, -1, -1]], 2),
                                                mode='probability')
    classification = check(one_component_mine_endpoint,
                           expected_unconstrained=(), expected_mines=((0, 3),))
    assert (0, 3) in classification.mines
    assert one_component_mine_endpoint.global_weighting.unconstrained_count == 1
    assert (0, 3) not in classification.constrained

    none_components_global_forced = analyze_board(
        Board([[-2, 2, -1, -1, 1, -1, 1, -1, -1]], 3), mode='probability')
    classification = check(none_components_global_forced, expected_unconstrained=(),
                           expected_safe=((0, 3), (0, 7), (0, 8)),
                           expected_mines=((0, 2), (0, 5)))
    assert (0, 8) in classification.safe
    assert none_components_global_forced.global_weighting.unconstrained_count == 1
    assert none_components_global_forced.global_weighting.unconstrained_numerator == 0

    multiple_components_global = analyze_board(
        Board([[-1, 1, -1, -1, -1, 1, -1]], 2), mode='probability')
    check(multiple_components_global, expected_unconstrained=(),
          expected_safe=((0, 3),),
          expected_constrained=((0, 0), (0, 2), (0, 4), (0, 6)))

    multiple_components_local = analyze_board(
        Board([[-1, 1, -1, -1, -1, 1, -1]]), mode='probability')
    check(multiple_components_local, expected_unconstrained=((0, 3),),
          expected_constrained=((0, 0), (0, 2), (0, 4), (0, 6)))

    reduced = analyze_board(Board([[-1, 2, -1, -1], [2, -1, -1, -1], [-1, 2, 3, -1]]),
                            mode='auto')
    assert len(reduced.counting) == 1
    count = reduced.counting[0]
    original = set(reduced.partition[count.partition_index].variables)
    reduced_vars = set(count.variables)
    proven = set(reduced.mines)
    classification = check(reduced, expected_unconstrained=((0, 3),),
                           expected_constrained=reduced_vars - proven)
    assert original - reduced_vars <= proven
    assert not (classification.unconstrained & original)
    assert not (classification.unconstrained & proven)

    basic = analyze_board(Board([[0, -1, -1]]), mode='auto')
    assert basic.method == AnalysisMethod.BASIC
    check(basic, expected_unconstrained=(), expected_safe=((0, 1),))

    csp_board = Board([[-1, -1, 1, 1], [-1, 2, -1, -1], [-1, -1, -1, -1]])
    csp = analyze_board(csp_board, mode='auto')
    assert csp.method == AnalysisMethod.DEDUCTION
    check(csp, expected_unconstrained=(), expected_safe=((0, 1),))
    assert all(not component.safe and not component.mines for component in csp.counting)
    assert any(component.safe or component.mines for component in csp.components)
    assert csp.probabilities is None

    incomplete = analyze_board(Board([[-1, 1, -1, -1]], 1), node_budget=0,
                               mode='probability')
    assert incomplete.status == AnalysisStatus.BUDGET_EXHAUSTED
    incomplete_class = check(incomplete, expected_unconstrained=(), expect_complete=False)
    assert incomplete_class.constrained == frozenset()
    assert (0, 3) in incomplete_class.unknown

    partial = analyze_board(
        Board([[-1, -1, -1, -1, -1], [0, 1, -1, -1, 2]]), node_budget=3,
        mode='probability')
    assert partial.status == AnalysisStatus.BUDGET_EXHAUSTED
    partial_class = check(partial, expected_unconstrained=(), expect_complete=False)
    assert partial_class.constrained == frozenset({(0, 2), (1, 2)})
    assert partial_class.unknown == frozenset({(0, 3), (0, 4), (1, 3)})
    assert partial_class.unconstrained == frozenset()

    contradictory = analyze_board(Board([[0, -1, 1]]), mode='probability')
    check(contradictory)

    # Contradictory retained fixture: non-null local unconstrained probability
    # is not justified evidence and stays unclassified.
    from fractions import Fraction as F
    from minesweeper.solver.components import Component
    component = Component(((0, 0), (0, 1)), ())
    count = SimpleNamespace(partition_index=0, variables=((0, 0), (0, 1)),
                            status=__import__('minesweeper.solver.model_counting', fromlist=['ModelCountStatus']).ModelCountStatus.COMPLETE)
    from minesweeper.solver.analysis import BoardAnalysis, GlobalWeighting
    inconsistent_local = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 2)),
                                       AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0, (),
                                       method=AnalysisMethod.LOCAL_PROBABILITY,
                                       probabilities=(((0, 0), F(1, 4)), ((0, 1), F(1, 2)),
                                                       ((0, 2), F(3, 4))),
                                       counting=(count,), partition=(component,),
                                       global_weighting=None)
    result = classify_probability_cells(inconsistent_local)
    assert result.unconstrained == frozenset()
    assert (0, 2) in result.unknown

    mismatched_unresolved = replace(
        inconsistent_local,
        probabilities=(((0, 0), F(1, 4)), ((0, 1), F(1, 2))))
    assert classify_probability_cells(mismatched_unresolved).unconstrained == frozenset()
    assert classify_probability_cells(mismatched_unresolved).unknown


def test_unified_color_compatibility_and_absolute_blue_gradient():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency
    from minesweeper.solver.components import Component
    from minesweeper.solver.model_counting import ModelCountStatus
    from recognition_lab.viewer.solver_visualization import (MINE_COLOR, SAFE_COLOR,
                                                             probability_color,
                                                             unconstrained_probability_color)

    class TextCanvas(ReviewCanvas):
        def drawString(self, text, *args):
            self.labels.append(text)

    component = Component(((0, 0), (0, 1)), ())
    count = SimpleNamespace(partition_index=0, variables=((0, 0), (0, 1)),
                            status=ModelCountStatus.COMPLETE)
    probabilities = (((0, 0), Fraction(1, 5)), ((0, 1), Fraction(2, 5)),
                     ((0, 2), Fraction(3, 5)), ((0, 3), Fraction(4, 5)),
                     ((0, 4), Fraction(0)), ((0, 5), Fraction(1)))
    board = SimpleNamespace(rows=1, columns=6, x_edges=np.arange(7, dtype=float),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 6), dtype=bool),
                            visible_predictions=np.full((1, 6), VISIBLE_CLASSES.index('hidden')))
    analysis = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 2), (0, 3)),
                             AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0, (),
                             method=AnalysisMethod.GLOBAL_PROBABILITY,
                             probabilities=probabilities, counting=(count,),
                             partition=(component,),
                             global_weighting=__import__('minesweeper.solver.analysis', fromlist=['GlobalWeighting']).GlobalWeighting(2, 0, 0, 2, 2, 6, 1))
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                    identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    unified = TextCanvas()
    draw_solver_overlay(unified, value, labels=True, magnification=40,
                        separate_unconstrained_colors=False)
    assert [color for _, color in unified.rects] == [
        probability_color(Fraction(1, 5)), probability_color(Fraction(2, 5)),
        probability_color(Fraction(3, 5)), probability_color(Fraction(4, 5)),
        SAFE_COLOR, MINE_COLOR]
    assert all(((color >> 24) & 0xFF) == 0x66 for _, color in unified.rects[:4])
    assert all(color != unconstrained_probability_color(p)
               for (_, color), (_, p) in zip(unified.rects[:4], probabilities[:4]))
    dual = TextCanvas()
    draw_solver_overlay(dual, value, labels=True, magnification=40,
                        separate_unconstrained_colors=True)
    assert [color for _, color in dual.rects] == [
        probability_color(Fraction(1, 5)), probability_color(Fraction(2, 5)),
        unconstrained_probability_color(Fraction(3, 5)),
        unconstrained_probability_color(Fraction(4, 5)),
        SAFE_COLOR, MINE_COLOR]
    assert all(((color >> 24) & 0xFF) == 0x66 for _, color in dual.rects[:4])
    # Absolute probability: changing the board's minimum/maximum does not
    # change the color of the same probability.
    other_probabilities = (((0, 0), Fraction(3, 5)), ((0, 1), Fraction(1, 5)))
    other_analysis = replace(analysis, probabilities=other_probabilities,
                             unresolved=((0, 0), (0, 1)), partition=(), counting=(),
                             global_weighting=__import__(
                                 'minesweeper.solver.analysis',
                                 fromlist=['GlobalWeighting']).GlobalWeighting(2, 0, 0, 2, 2, 6, 1))
    other = TextCanvas()
    draw_solver_overlay(other, value.__class__(
        request=value.request,
        analysis=other_analysis), labels=True, magnification=40,
        separate_unconstrained_colors=True)
    assert [color for _, color in other.rects] == [
        unconstrained_probability_color(Fraction(3, 5)),
        unconstrained_probability_color(Fraction(1, 5))]


def test_unconstrained_visibility_preserves_certainty_flags_symbols_and_hits():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import (AnalysisMethod, AnalysisStatus, BoardAnalysis,
                                             Consistency, GlobalWeighting)
    from minesweeper.solver.components import Component
    from minesweeper.solver.model_counting import ModelCountStatus
    from recognition_lab.viewer.solver_visualization import (MINE_COLOR, SAFE_COLOR,
                                                             probability_color,
                                                             unconstrained_probability_color)

    class CombinedCanvas(ReviewCanvas):
        def drawString(self, text, *args):
            self.labels.append(text)

    states = ('hidden', 'hidden', 'hidden', 'hidden', 'flag', 'flag', 'flag')
    board = SimpleNamespace(rows=1, columns=7,
                            x_edges=np.arange(8, dtype=float),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 7), dtype=bool),
                            visible_predictions=np.array([[VISIBLE_CLASSES.index(name) for name in states]]))
    probabilities = (((0, 0), Fraction(1, 4)), ((0, 1), Fraction(3, 4)),
                     ((0, 2), Fraction(0)), ((0, 3), Fraction(1)),
                     ((0, 4), Fraction(1, 2)), ((0, 5), Fraction(0)),
                     ((0, 6), Fraction(1)))
    component = Component(((0, 0),), ())
    count = SimpleNamespace(partition_index=0, variables=((0, 0),),
                            status=ModelCountStatus.COMPLETE)
    analysis = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 4)),
                             AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0, (),
                             method=AnalysisMethod.GLOBAL_PROBABILITY,
                             probabilities=probabilities, counting=(count,),
                             partition=(component,),
                             global_weighting=GlobalWeighting(2, 0, 0, 2, 2, 6, 1))
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                    identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    hits = []
    canvas = CombinedCanvas()
    draw_solver_overlay(canvas, value, labels=True, magnification=40,
                        unconstrained_probabilities=False, annotation_hits=hits)
    fills = [color for _, color in canvas.rects]
    assert unconstrained_probability_color(Fraction(3, 4)) not in fills
    assert unconstrained_probability_color(Fraction(1, 2)) not in fills
    assert probability_color(Fraction(1, 4)) in fills
    assert fills.count(SAFE_COLOR) == 2
    assert fills.count(MINE_COLOR) == 1  # hidden mine; not flagged proven-correct mine
    assert not any(rect[0] == 6.0 for rect, color in canvas.rects if color == MINE_COLOR)
    assert '25%' in canvas.labels
    assert '75%' not in canvas.labels and '50%' not in canvas.labels
    assert '100%' in canvas.labels and '0%' in canvas.labels
    assert [hit.cell for hit in hits] == [(0, 0), (0, 2), (0, 3), (0, 5)]
    # Mine flag symbol for unflagged hidden mine, amber cross for unverified
    # flagged cell, red cross for flag proven safe, none for correct flag.
    assert len(canvas.paths) == 1
    assert sum(1 for line in canvas.lines if line[4] == 0xFFF59E0B) == 2
    assert sum(1 for line in canvas.lines if line[4] == 0xFFDC2626) == 3
    assert sum(1 for line in canvas.lines
               if line[4] == 0xFFDC2626 and 5 <= line[0] < 6) == 2
    assert not any(6 <= line[0] < 7 for line in canvas.lines)
    # Re-enabling restores the configured blue/unified preference.
    restored = CombinedCanvas()
    draw_solver_overlay(restored, value, labels=True, magnification=40,
                        unconstrained_probabilities=True,
                        separate_unconstrained_colors=True)
    restored_fills = [color for _, color in restored.rects]
    assert unconstrained_probability_color(Fraction(3, 4)) in restored_fills
    assert unconstrained_probability_color(Fraction(1, 2)) in restored_fills
    assert '75%' in restored.labels and '50%' in restored.labels
    unified = CombinedCanvas()
    draw_solver_overlay(unified, value, labels=True, magnification=40,
                        unconstrained_probabilities=True,
                        separate_unconstrained_colors=False)
    unified_fills = [color for _, color in unified.rects]
    assert unconstrained_probability_color(Fraction(3, 4)) not in unified_fills
    assert probability_color(Fraction(3, 4)) in unified_fills
    assert probability_color(Fraction(1, 2)) in unified_fills

def test_existing_correct_flag_has_no_fill_label_or_symbol_in_both_modes():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency

    board = SimpleNamespace(rows=1, columns=2, x_edges=np.arange(3, dtype=float),
                            y_edges=np.array([0., 1.]),
                            extraction_valid=np.ones((1, 2), dtype=bool),
                            visible_predictions=np.array([[VISIBLE_CLASSES.index('flag'),
                                                           VISIBLE_CLASSES.index('hidden')]]))
    for method, probabilities in (
        (AnalysisMethod.GLOBAL_PROBABILITY,
         (((0, 0), Fraction(1)), ((0, 1), Fraction(1)))),
        (AnalysisMethod.LOCAL_PROBABILITY,
         (((0, 0), None), ((0, 1), None))),
    ):
        analysis = BoardAnalysis((), ((0, 0), (0, 1)), (), AnalysisStatus.COMPLETE,
                                 Consistency.CONSISTENT, (), 0, 0, (),
                                 method=method, probabilities=probabilities,
                                 counting=(), partition=())
        value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                        identity=SimpleNamespace(snapshot=None, index=0)),
                                analysis=analysis)
        canvas = ReviewCanvas()
        draw_solver_overlay(canvas, value, labels=True, magnification=40)
        assert all(rect[0] >= 1 for rect, _ in canvas.rects)  # no fill on flagged col 0
        assert canvas.labels == (['100%'] if method == AnalysisMethod.GLOBAL_PROBABILITY else [])
        assert not any(0 <= x < 1 for x, *_ in canvas.lines)
        assert not any(bounds[2] <= 1 for bounds, _ in canvas.paths)
    # Basic/deduction method display also suppresses the redundant fill.
    analysis = BoardAnalysis((), ((0, 0),), (), AnalysisStatus.COMPLETE,
                             Consistency.UNKNOWN, (), 0, 0, (),
                             method=AnalysisMethod.BASIC)
    value = SimpleNamespace(request=SimpleNamespace(recognition=SimpleNamespace(board=board),
                                                    identity=SimpleNamespace(snapshot=None, index=0)),
                            analysis=analysis)
    canvas = ReviewCanvas()
    draw_solver_overlay(canvas, value)
    assert canvas.rects == []
    assert canvas.labels == []
    assert not canvas.lines and not canvas.paths


def test_action_outlines_reject_incomplete_and_contradictory_plans():
    from fractions import Fraction
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.gameplay import GameplayPlan
    from recognition_lab.viewer.solver_visualization import (GUESS_COLOR, REVEAL_OUTLINE_COLOR,
                                                             draw_action_outlines)

    value = result(status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN)
    board = value.request.recognition.board
    board.extraction_valid = np.ones((2, 3), dtype=bool)
    board.visible_predictions = np.full((2, 3), VISIBLE_CLASSES.index('hidden'))
    value.analysis.method = AnalysisMethod.LOCAL_PROBABILITY
    canvas = ReviewCanvas()
    draw_action_outlines(canvas, value,
                         GameplayPlan((), (), ((0, 1),), Fraction(1, 3)), 20, 2)
    assert canvas.rects == []
    draw_action_outlines(canvas, value,
                         GameplayPlan((), (), ((0, 1),)), 20, 2)
    assert [(rect, color) for rect, color in canvas.rects] == [
        ((3.5, .5, 8.75, 4.25), REVEAL_OUTLINE_COLOR)]
    value.analysis.status = AnalysisStatus.CONTRADICTORY
    canvas = ReviewCanvas()
    draw_action_outlines(canvas, value,
                         GameplayPlan((), (), ((0, 1),)), 20, 2)
    assert canvas.rects == []
