"""Diagnostic presentation of canonical cell predictions, without game-state inference."""
import numpy as np
from PIL import Image
import skia

from cell_recognition.labels import VISIBLE_CLASSES
from ..inspection.cell_inspection import CELL_SIZE, selected_bounds
from .rendering import label_typeface
from .selection import AnnotationHit

# Keys are canonical names, not a second mapping of class IDs.
STATE_LABELS = {'revealed_empty': 'E', 'one': '1', 'two': '2', 'three': '3',
                'four': '4', 'five': '5', 'six': '6', 'seven': '7', 'eight': '8',
                'hidden': 'H', 'flag': 'F', 'mine': 'M', 'exploded_mine': 'X',
                'wrong_flag': 'WF', 'question_mark': '?', 'flag_on_mine': 'FM'}
STATE_LEGEND = 'E empty · 1–8 numbers · H hidden · F flag · M mine · X exploded · WF wrong flag · FM flag on mine · ? question · purple cross invalid'
CONFIDENCE_LEGEND = 'Maximum visible probability: 0 red · 0.5 yellow · 1 green; purple cross invalid. Not calibrated reliability.'
NUMBER_COLORS = {'one': 0xff1647bb, 'two': 0xff17752e, 'three': 0xffc62828,
                 'four': 0xff291577, 'five': 0xff81231b, 'six': 0xff087d7d,
                 'seven': 0xff222222, 'eight': 0xff686868}


def confidence_color(value):
    """Fixed red-yellow-green scale, returned as an opaque Skia ARGB color."""
    t = min(1., max(0., float(value)))
    r, g = min(1., 2 * (1 - t)), min(1., 2 * t)
    return 0xff000000 | (round(255 * r) << 16) | (round(255 * g) << 8)


def _paint(color, opacity=1, **kwargs):
    return skia.Paint(Color=(round(255 * opacity) << 24) | (color & 0xffffff), AntiAlias=True, **kwargs)


def _text(canvas, text, rect, color, opacity, size, *, measure_bounds=False):
    font = skia.Font(label_typeface(), size)
    ink = skia.Rect() if measure_bounds else None
    width = font.measureText(text, bounds=ink) if measure_bounds else font.measureText(text)
    x = (rect.left() + rect.right() - width) / 2
    y = (rect.top() + rect.bottom()) / 2 + size * .36
    canvas.drawString(text, x, y, font, _paint(color, opacity))
    if ink is not None:
        ink.offset(x, y)
        if ink.intersect(rect):
            return tuple(ink)


def _invalid_mark(canvas, rect, opacity):
    stroke = _paint(0xffffe8ff, opacity, StrokeWidth=max(.5, min(rect.width(), rect.height()) * .09))
    pad = min(rect.width(), rect.height()) * .2
    canvas.drawLine(rect.left()+pad, rect.top()+pad, rect.right()-pad, rect.bottom()-pad, stroke)
    canvas.drawLine(rect.right()-pad, rect.top()+pad, rect.left()+pad, rect.bottom()-pad, stroke)


def _symbol(canvas, name, rect):
    """Draw vector flag and mine symbols in a standardized 32px cell."""
    x, y = rect.left(), rect.top()
    dark = _paint(0xff202020, StrokeWidth=2)
    if name in ('mine', 'exploded_mine', 'wrong_flag', 'flag_on_mine'):
        canvas.drawCircle(x+16, y+17, 6, _paint(0xff202020))
        for dx, dy in ((0, 10), (10, 0), (7, 7), (7, -7)):
            canvas.drawLine(x+16-dx, y+17-dy, x+16+dx, y+17+dy, dark)
        canvas.drawCircle(x+14, y+14, 2, _paint(0xffffffff))
    if name in ('flag', 'wrong_flag', 'flag_on_mine'):
        canvas.drawLine(x+16, y+6, x+16, y+24, dark)
        canvas.drawLine(x+10, y+25, x+22, y+25, dark)
        path = skia.Path(); path.moveTo(x+16, y+6); path.lineTo(x+7, y+11); path.lineTo(x+16, y+15); path.close()
        canvas.drawPath(path, _paint(0xffe02d32))
    if name == 'wrong_flag':
        red = _paint(0xffe00026, StrokeWidth=3)
        canvas.drawLine(x+5, y+5, x+27, y+27, red)
        canvas.drawLine(x+27, y+5, x+5, y+27, red)


def render_board(board):
    """Create an opaque RGB diagnostic board at exactly 32 pixels per cell."""
    surface = skia.Surface(board.columns * CELL_SIZE, board.rows * CELL_SIZE)
    canvas = surface.getCanvas()
    canvas.clear(0xffbdbdbd)
    for row in range(board.rows):
        for column in range(board.columns):
            rect = skia.Rect.MakeXYWH(column * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            canvas.save(); canvas.clipRect(rect)
            if not board.extraction_valid[row, column]:
                canvas.drawRect(rect, _paint(0xff702a83))
                _invalid_mark(canvas, rect, 1)
            else:
                name = VISIBLE_CLASSES[int(board.visible_predictions[row, column])]
                hidden = name in ('hidden', 'flag', 'question_mark')
                background = 0xffe74c3c if name == 'exploded_mine' else 0xffbdbdbd if not hidden else 0xffd4d4d4
                canvas.drawRect(rect, _paint(background))
                if hidden:
                    canvas.drawLine(rect.left()+1, rect.bottom()-2, rect.left()+1, rect.top()+1, _paint(0xffffffff, StrokeWidth=3))
                    canvas.drawLine(rect.left()+1, rect.top()+1, rect.right()-2, rect.top()+1, _paint(0xffffffff, StrokeWidth=3))
                    canvas.drawLine(rect.left()+1, rect.bottom()-1, rect.right()-1, rect.bottom()-1, _paint(0xff777777, StrokeWidth=3))
                    canvas.drawLine(rect.right()-1, rect.top()+1, rect.right()-1, rect.bottom()-1, _paint(0xff777777, StrokeWidth=3))
                else:
                    canvas.drawRect(rect, _paint(0xff858585, Style=skia.Paint.kStroke_Style, StrokeWidth=1))
                if name in ('flag', 'mine', 'exploded_mine', 'wrong_flag', 'flag_on_mine'):
                    _symbol(canvas, name, rect)
                elif name in NUMBER_COLORS or name == 'question_mark':
                    _text(canvas, STATE_LABELS[name], rect, NUMBER_COLORS.get(name, 0xff222222), 1, 23)
            canvas.restore()
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType,
                                                  alphaType=skia.AlphaType.kUnpremul_AlphaType)
    return Image.fromarray(pixels).convert('RGB')


def visible_rectangles(board, viewport, mode='Source image'):
    """Yield row-major slots intersecting the viewport, retaining fractional edges."""
    left, top, right, bottom = viewport
    if mode == 'Recognized board':
        x = range(0, (board.columns + 1) * CELL_SIZE, CELL_SIZE)
        y = range(0, (board.rows + 1) * CELL_SIZE, CELL_SIZE)
    else:
        x, y = board.x_edges, board.y_edges
    c0 = max(0, int(np.searchsorted(x, left, side='right') - 1))
    c1 = min(board.columns, int(np.searchsorted(x, right, side='left')))
    r0 = max(0, int(np.searchsorted(y, top, side='right') - 1))
    r1 = min(board.rows, int(np.searchsorted(y, bottom, side='left')))
    for row in range(r0, r1):
        for col in range(c0, c1):
            yield row, col, (float(x[col]), float(y[row]), float(x[col+1]), float(y[row+1]))


def draw_cells(canvas, board, mode, opacity, magnification, viewport, *, fills=True, annotations=True,
               annotation_hits=None, cell_identity=None, coordinate_mode='Source image'):
    if board is None or mode == 'None' or opacity <= 0:
        return
    confidence = board.confidence if mode == 'Confidence' else None
    for row, col, bounds in visible_rectangles(board, viewport, coordinate_mode):
        rect = skia.Rect.MakeLTRB(*bounds)
        valid = board.extraction_valid[row, col]
        if not fills and valid and mode != 'Predicted states':
            continue
        canvas.save(); canvas.clipRect(rect)
        if not valid:
            if fills:
                canvas.drawRect(rect, _paint(0xff702a83, opacity))
            if annotations:
                _invalid_mark(canvas, rect, opacity)
        elif mode == 'Confidence':
            if fills:
                canvas.drawRect(rect, _paint(confidence_color(confidence[row, col]), opacity))
        elif mode == 'Predicted states':
            if fills:
                canvas.drawRect(rect, _paint(0xff202329, opacity))
            if annotations and min(rect.width(), rect.height()) * magnification >= 12:
                name = VISIBLE_CLASSES[int(board.visible_predictions[row, col])]
                label = STATE_LABELS[name]
                size = min(rect.height() * .62, rect.width() * (.42 if len(label) > 1 else .65), 20 / magnification)
                ink = _text(canvas, label, rect, 0xffffffff, opacity, size,
                            measure_bounds=annotation_hits is not None and cell_identity is not None
                            and round(255 * opacity) > 0)
                if ink is not None:
                    annotation_hits.append(AnnotationHit(ink, cell_identity, (row, col)))
        canvas.restore()


def draw_cell_outline(canvas, bounds, magnification, dpr):
    """Contrasting screen-consistent full outline, independent of overlay opacity."""
    if bounds is None:
        return
    rect = skia.Rect.MakeLTRB(*bounds)
    scale = dpr / magnification
    for color, width in ((0xff000000, 4 * scale), (0xffffffff, 2 * scale)):
        canvas.drawRect(rect, skia.Paint(Color=color, Style=skia.Paint.kStroke_Style,
                                         StrokeWidth=width, AntiAlias=True))


def draw_refresh_cells(canvas, board, cells, mode, magnification, dpr):
    """Tint selected slots separately from the single inspected white outline."""
    if board is None or not cells:
        return
    from itertools import groupby
    fill = _paint(0xff21d5cf, .32)
    stroke = _paint(0xff21d5cf, .95, Style=skia.Paint.kStroke_Style,
                    StrokeWidth=dpr / magnification)
    # Coalesce adjacent selected cells into horizontal runs.
    for row, group in groupby(sorted(cells), key=lambda cell: cell[0]):
        columns = [c for _, c in group]
        for _, run in groupby(enumerate(columns), key=lambda pair: pair[1] - pair[0]):
            cols = [c for _, c in run]
            first = selected_bounds(board, (row, cols[0]), mode)
            last = selected_bounds(board, (row, cols[-1]), mode)
            if first is None or last is None:
                continue
            rect = skia.Rect.MakeLTRB(first[0], first[1], last[2], last[3])
            canvas.drawRect(rect, fill)
            canvas.drawRect(rect, stroke)


class CellVisualizationCache:
    """Retain at most one reconstructed image, keyed by the result object."""
    def __init__(self):
        self.result = None
        self.image = None

    def get(self, result, *, build=True):
        if result is not self.result:
            self.result = result
            self.image = None
        if build and result is not None and self.image is None:
            self.image = render_board(result.board)
        return self.image
