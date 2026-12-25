"""Lightweight vector symbols for solver certainty and recognized-flag status."""
import skia


MINE_FLAG = 'mine_flag'
UNVERIFIED_FLAG = 'unverified_flag'
INCORRECT_FLAG = 'incorrect_flag'
SOLVER_SYMBOLS = (MINE_FLAG, UNVERIFIED_FLAG, INCORRECT_FLAG)

# Single-colour vector symbols; fills remain on their existing translucent layers.
MINE_FLAG_COLOR = 0xFFDC2626
UNVERIFIED_FLAG_COLOR = 0xFFF59E0B
INCORRECT_FLAG_COLOR = 0xFFDC2626

SYMBOL_COLORS = {
    MINE_FLAG: MINE_FLAG_COLOR,
    UNVERIFIED_FLAG: UNVERIFIED_FLAG_COLOR,
    INCORRECT_FLAG: INCORRECT_FLAG_COLOR,
}


def symbol_supported(canvas, kind):
    """Return whether the canvas implements the vector operations a symbol needs."""
    if not all(hasattr(canvas, name) for name in ('save', 'restore', 'clipRect')):
        return False
    if kind == MINE_FLAG:
        return hasattr(canvas, 'drawPath') and hasattr(canvas, 'drawLine')
    return hasattr(canvas, 'drawLine')


def _with_opacity(color, opacity):
    alpha = round(((color >> 24) & 0xFF) * max(0.0, min(1.0, float(opacity))))
    return (alpha << 24) | (color & 0xFFFFFF)


def draw_symbol(canvas, kind, bounds, *, opacity=1.0):
    """Draw one symbol entirely inside bounds, clipped by the owning cell caller."""
    if kind not in SYMBOL_COLORS or not symbol_supported(canvas, kind):
        return
    left, top, right, bottom = bounds
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return
    color = _with_opacity(SYMBOL_COLORS[kind], opacity)
    if kind == MINE_FLAG:
        # Pole plus a filled triangular pennant, both in one red colour.
        stroke = max(min(width, height) * 0.11, 0.001)
        pole_x = left + width * 0.28
        pole_paint = skia.Paint(Color=color, AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                StrokeWidth=stroke, StrokeCap=skia.Paint.kRound_Cap)
        canvas.drawLine(pole_x, top + height * 0.12, pole_x, bottom - height * 0.10, pole_paint)
        path = skia.Path()
        path.moveTo(pole_x, top + height * 0.14)
        path.lineTo(left + width * 0.84, top + height * 0.34)
        path.lineTo(pole_x, top + height * 0.54)
        path.close()
        canvas.drawPath(path, skia.Paint(Color=color, AntiAlias=True, Style=skia.Paint.kFill_Style))
        return
    # Cross indicators for unverified (amber) or incorrect (red) recognized flags.
    inset = min(width, height) * 0.12
    stroke = max(min(width, height) * 0.15, 0.001)
    paint = skia.Paint(Color=color, AntiAlias=True, Style=skia.Paint.kStroke_Style,
                       StrokeWidth=stroke, StrokeCap=skia.Paint.kRound_Cap)
    x0, y0, x1, y1 = left + inset, top + inset, right - inset, bottom - inset
    canvas.drawLine(x0, y0, x1, y1, paint)
    canvas.drawLine(x1, y0, x0, y1, paint)
