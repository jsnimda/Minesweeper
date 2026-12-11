"""Microsoft sidebar numeric formatting and monochrome vector controls."""
import skia

from ..drawing import color, font_for, line
from ..numeric_annotations import draw_numeric_text, measure_numeric_text
from ..numeric_typography import DEFAULT_NUMERIC_TYPOGRAPHY, make_numeric_font


def format_timer(seconds):
    minutes, seconds = divmod(max(0, seconds), 60)
    return f"{minutes}:{seconds:02d}"


def numeric_font(zoom):
    return font_for("Arimo", 20 * zoom, False)


def numeric_font_and_spacing(zoom, height, typography):
    if typography is None or typography == DEFAULT_NUMERIC_TYPOGRAPHY:
        return numeric_font(zoom), 0.0
    return make_numeric_font("Arimo", 20 * zoom, typography, max_ink_height=height)


def draw_icon(canvas, bounds, kind, *, foreground="#FFFFFF"):
    x, y, right, bottom = bounds
    size = min(right - x, bottom - y)
    canvas.save()
    try:
        canvas.translate((x + right - size) / 2, (y + bottom - size) / 2)
        canvas.scale(size / 120, size / 120)
        if kind == "mine":
            cutout = skia.Path()
            cutout.addCircle(49, 49, 7)
            canvas.clipPath(cutout, skia.ClipOp.kDifference, True)
            paint = skia.Paint(Color=color(foreground), AntiAlias=True)
            for index in range(8):
                canvas.save()
                canvas.rotate(index * 45, 60, 60)
                canvas.drawRoundRect(skia.Rect.MakeXYWH(55.5, 20, 9, 20), 2, 2, paint)
                canvas.restore()
            canvas.drawCircle(60, 60, 29, paint)
        elif kind == "timer":
            paint = skia.Paint(Color=color(foreground), AntiAlias=True,
                               Style=skia.Paint.kStroke_Style, StrokeWidth=5.5,
                               StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
            canvas.drawCircle(60, 66, 31, paint)
            path = skia.Path()
            path.moveTo(60, 35)
            path.lineTo(60, 22)
            path.moveTo(50, 22)
            path.lineTo(70, 22)
            path.moveTo(83, 42)
            path.lineTo(91, 34)
            path.moveTo(60, 47)
            path.lineTo(60, 66)
            path.lineTo(72, 74)
            canvas.drawPath(path, paint)
        else:
            raise ValueError(f"Unknown Microsoft icon: {kind}")
    finally:
        canvas.restore()


def draw_row(canvas, bounds, value, kind, zoom, icon_gap, *, numeric_typography=None, foreground="#FFFFFF"):
    x, y, right, bottom = bounds
    height = bottom - y
    draw_icon(canvas, (x, y, x + height, bottom), kind, foreground=foreground)
    text_value = format_timer(value) if kind == "timer" else str(value)
    font, spacing = numeric_font_and_spacing(zoom, height, numeric_typography)
    _, glyph_bounds = measure_numeric_text(text_value, font, spacing)
    baseline = (y + bottom - glyph_bounds.top() - glyph_bounds.bottom()) / 2
    return draw_numeric_text(
        canvas, text_value, value, bounds,
        x + height + icon_gap - glyph_bounds.left(), baseline, font, foreground, spacing=spacing,
    )
