"""Selected-grid visualization of solver deductions and mine probabilities."""
import skia

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

from ..gameplay import select_guess
from ..inspection.cell_inspection import recognition_is_carried, selected_bounds
from .rendering import label_typeface
from .selection import AnnotationHit
from ..recognition.state import ResultId


MINE_COLOR = 0x66dc2626
GUESS_COLOR = 0xffffff00
SAFE_COLOR = 0x6622c55e  # Translucent green; independent of recognition overlay opacity.


def visible_solver_result(controller, enabled, mode):
    """Read the live selected result; never display contradictory analysis."""
    if not enabled or mode not in ('Source image', 'Recognized board'):
        return None
    result = controller.current_result
    if (result is None or result.analysis.status == AnalysisStatus.CONTRADICTORY
            or result.analysis.consistency == Consistency.CONTRADICTORY):
        return None
    return result


def solver_overlay_description(result, *, carried_geometry=False):
    """Describe uncertainty and any predictions carried from an earlier frame."""
    if result is None:
        return 'Solver overlay unavailable or off.'
    analysis = result.analysis
    if analysis.method in (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY):
        scope = 'Local' if analysis.method == AnalysisMethod.LOCAL_PROBABILITY else 'Global'
        message = (f'{scope} mine probability: green safe; yellow to orange to red indicates increasing risk. '
                   'Unknown cells are uncolored; yellow outline: lowest known risk. Conditional on recognition.')
    else:
        message = 'Green: solver-proven safe cells; red: proven mines. Yellow outline: lowest known risk. Conditional on recognition.'
    if analysis.consistency == Consistency.UNKNOWN:
        message += ' Board consistency is unknown.'
    if recognition_is_carried(result.request.recognition, carried_geometry=carried_geometry):
        message += ' Recognition data carried forward from a previous frame.'
    if analysis.status == AnalysisStatus.BUDGET_EXHAUSTED:
        message += ' Analysis is incomplete; retained proofs are shown.'
    return message


def probability_color(probability):
    """Green for exact zero; otherwise a yellow–orange–red risk gradient."""
    if probability == 0:
        return SAFE_COLOR
    if not 0 < probability <= 1:
        raise ValueError('probability must be between zero and one')
    p = float(probability)
    # Yellow (255, 235, 59), orange (255, 152, 0), red (220, 38, 38).
    start, end, t = ((255, 235, 59), (255, 152, 0), 2 * p) if p <= .5 else (
        (255, 152, 0), (220, 38, 38), 2 * p - 1)
    r, g, b = (round(a + (b - a) * t) for a, b in zip(start, end))
    return 0x66000000 | (r << 16) | (g << 8) | b


def probability_label(probability):
    """Avoid labeling a non-guaranteed cell as exactly zero or one."""
    if probability == 0:
        return '0%'
    if probability == 1:
        return '100%'
    rounded = round(probability * 100)
    return '<1%' if rounded == 0 else '>99%' if rounded == 100 else f'{rounded}%'


def _draw_label(canvas, rect, probability, magnification, dpr, *, measure_bounds=False):
    if magnification <= 0 or min(rect.width(), rect.height()) * magnification < 30 * dpr:
        return
    text = probability_label(probability)
    size = min(13 * dpr / magnification, rect.height() * .55)
    font = skia.Font(label_typeface(), size)
    ink = skia.Rect() if measure_bounds else None
    width = font.measureText(text, bounds=ink) if measure_bounds else font.measureText(text)
    if width + 4 * dpr / magnification > rect.width():
        return
    x = (rect.left() + rect.right() - width) / 2
    baseline = (rect.top() + rect.bottom()) / 2 + size * .35
    pad = 2 * dpr / magnification
    background = skia.Rect.MakeLTRB(x - pad, baseline - size, x + width + pad, baseline + size * .25)
    canvas.drawRect(background, skia.Paint(Color=0xb8000000, AntiAlias=True))
    canvas.drawString(text, x, baseline, font, skia.Paint(Color=0xffffffff, AntiAlias=True))
    if ink is not None:
        ink.offset(x, baseline)
        background.join(ink)
        return tuple(background)


def draw_solver_overlay(canvas, controller, enabled, mode, *, labels=False,
                           magnification=1, dpr=1, fills=True, guess_outline=True,
                           annotation_hits=None):
    """Draw the live selected result according to its actual solving method."""
    result = visible_solver_result(controller, enabled, mode)
    if result is None:
        return
    cell_identity = None
    if annotation_hits is not None:
        owner = result.request.identity
        cell_identity = ResultId(owner.snapshot, 'cell', owner.index)
    board = result.request.recognition.board
    analysis = result.analysis
    probability_mode = analysis.method in (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY)
    if not fills and not (probability_mode and labels):
        cells = ()
    elif probability_mode:
        cells = analysis.probabilities or ()
    else:
        cells = (tuple((cell, SAFE_COLOR) for cell in analysis.safe)
                 + tuple((cell, MINE_COLOR) for cell in analysis.mines))
    for cell, probability in cells:
        if probability_mode:
            if probability is None:
                continue
            row, column = cell
            if not (0 <= row < board.rows and 0 <= column < board.columns):
                continue
            if not board.extraction_valid[row, column]:
                continue
            class_id = int(board.visible_predictions[row, column])
            if not 0 <= class_id < len(VISIBLE_CLASSES) or VISIBLE_CLASSES[class_id] not in (
                    'hidden', 'flag', 'question_mark'):
                continue
        bounds = selected_bounds(board, cell, mode)
        if bounds is None:
            continue
        rect = skia.Rect.MakeLTRB(*bounds)
        if fills:
            color = probability_color(probability) if probability_mode else probability
            canvas.drawRect(rect, skia.Paint(Color=color, AntiAlias=True))
        if probability_mode and labels:
            label_bounds = _draw_label(canvas, rect, probability, magnification, dpr,
                                       measure_bounds=cell_identity is not None)
            if label_bounds is not None:
                annotation_hits.append(AnnotationHit(label_bounds, cell_identity, cell))

    if guess_outline:
        _draw_guess_outline(canvas, analysis, board, mode, magnification, dpr)


def draw_solver_guess(canvas, controller, enabled, mode, magnification, dpr):
    result = visible_solver_result(controller, enabled, mode)
    if result is not None:
        _draw_guess_outline(canvas, result.analysis, result.request.recognition.board, mode, magnification, dpr)


def _draw_guess_outline(canvas, analysis, board, mode, magnification, dpr):
    if not getattr(analysis, 'probabilities', None) or magnification <= 0:
        return
    guess = select_guess(analysis, board)
    if guess is None:
        return
    bounds = selected_bounds(board, guess[1], mode)
    if bounds is not None:
        paint = skia.Paint(Color=GUESS_COLOR, AntiAlias=True,
                           Style=skia.Paint.kStroke_Style,
                           StrokeWidth=2 * dpr / magnification)
        canvas.drawRect(skia.Rect.MakeLTRB(*bounds), paint)
