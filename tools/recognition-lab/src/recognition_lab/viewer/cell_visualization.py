"""Diagnostic presentation of canonical cell predictions, without game-state inference."""
import numpy as np
import skia

from cell_recognition.labels import VISIBLE_CLASSES
from .cell_labels import CellLabels, MIN_CELL_PIXELS

# Keys are canonical names, not a second mapping of class IDs.
STATE_LABELS = {'revealed_empty': 'E', 'one': '1', 'two': '2', 'three': '3',
                'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
                'hidden': 'H', 'flag': 'F', 'mine': 'M', 'exploded_mine': 'X',
                'wrong_flag': 'WF', 'question_mark': '?', 'flag_on_mine': 'FM'}
STATE_LEGEND = 'E empty · 1–8 numbers · H hidden · F flag · M mine · X exploded · WF wrong flag · FM flag on mine · ? question · purple cross invalid'
CONFIDENCE_LEGEND = 'Maximum visible probability: 0 red · 0.5 yellow · 1 green; purple cross invalid. Not calibrated reliability.'
def confidence_color(value):
    """Fixed red-yellow-green scale, returned as an opaque Skia ARGB color."""
    t = min(1., max(0., float(value)))
    r, g = min(1., 2 * (1 - t)), min(1., 2 * t)
    return 0xff000000 | (round(255 * r) << 16) | (round(255 * g) << 8)


def _color(color, opacity=1):
    return (round(255 * opacity) << 24) | (color & 0xffffff)


def _paint(color, opacity=1, **kwargs):
    return skia.Paint(Color=_color(color, opacity), AntiAlias=True, **kwargs)


def _invalid_mark(canvas, rect, opacity):
    stroke = _paint(0xffffe8ff, opacity, StrokeWidth=max(.5, min(rect.width(), rect.height()) * .09))
    pad = min(rect.width(), rect.height()) * .2
    canvas.drawLine(rect.left()+pad, rect.top()+pad, rect.right()-pad, rect.bottom()-pad, stroke)
    canvas.drawLine(rect.right()-pad, rect.top()+pad, rect.left()+pad, rect.bottom()-pad, stroke)


def visible_rectangles(board, viewport):
    """Yield row-major slots intersecting the viewport, retaining fractional edges."""
    left, top, right, bottom = viewport
    x, y = board.x_edges, board.y_edges
    c0 = max(0, int(np.searchsorted(x, left, side='right') - 1))
    c1 = min(board.columns, int(np.searchsorted(x, right, side='left')))
    r0 = max(0, int(np.searchsorted(y, top, side='right') - 1))
    r1 = min(board.rows, int(np.searchsorted(y, bottom, side='left')))
    for row in range(r0, r1):
        for col in range(c0, c1):
            yield row, col, (float(x[col]), float(y[row]), float(x[col+1]), float(y[row+1]))


def draw_cells(canvas, board, mode, opacity, magnification, viewport, *, fills=True, annotations=True,
               annotation_hits=None, cell_identity=None, label_batch=None):
    if board is None or mode == 'None' or opacity <= 0:
        return
    batch = label_batch or CellLabels(magnification, 1)
    confidence = board.confidence if mode == 'Confidence' else None
    for row, col, bounds in visible_rectangles(board, viewport):
        rect = skia.Rect.MakeLTRB(*bounds)
        valid = board.extraction_valid[row, col]
        if not fills and valid and mode != 'Predicted states':
            continue
        canvas.save(); canvas.clipRect(rect)
        if not valid:
            if fills:
                fill = _color(0xff702a83, opacity)
                canvas.drawRect(rect, skia.Paint(Color=fill, AntiAlias=True))
                batch.record_fill(rect, fill)
            if annotations:
                _invalid_mark(canvas, rect, opacity)
        elif mode == 'Confidence':
            if fills:
                fill = _color(confidence_color(confidence[row, col]), opacity)
                canvas.drawRect(rect, skia.Paint(Color=fill, AntiAlias=True))
                batch.record_fill(rect, fill)
        elif mode == 'Predicted states':
            if fills:
                fill = _color(0xff202329, opacity)
                canvas.drawRect(rect, skia.Paint(Color=fill, AntiAlias=True))
                batch.record_fill(rect, fill)
            if annotations and min(rect.width(), rect.height()) * magnification >= MIN_CELL_PIXELS:
                name = VISIBLE_CLASSES[int(board.visible_predictions[row, col])]
                hit = None
                if annotation_hits is not None and cell_identity is not None:
                    hit = (annotation_hits, cell_identity, (row, col))
                batch.add(rect, 'state', STATE_LABELS[name], opacity=opacity, hit=hit, board_id=id(board))
        canvas.restore()
    if label_batch is None:
        batch.draw(canvas)


def draw_cell_outline(canvas, bounds, magnification, dpr):
    """Contrasting screen-consistent full outline, independent of overlay opacity."""
    if bounds is None:
        return
    rect = skia.Rect.MakeLTRB(*bounds)
    scale = dpr / magnification
    for color, width in ((0xff000000, 4 * scale), (0xffffffff, 2 * scale)):
        canvas.drawRect(rect, skia.Paint(Color=color, Style=skia.Paint.kStroke_Style,
                                         StrokeWidth=width, AntiAlias=True))
