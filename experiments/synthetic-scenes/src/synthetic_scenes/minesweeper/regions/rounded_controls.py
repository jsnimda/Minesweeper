"""Rounded UI icons in a 120-unit reference coordinate system."""
import skia

from ..drawing import color, line


def draw_icon(canvas, bounds, kind):
    x, y, right, bottom = bounds
    size = min(right - x, bottom - y)
    canvas.save()
    try:
        canvas.translate((x + right - size) / 2, (y + bottom - size) / 2)
        canvas.scale(size / 120, size / 120)
        if kind == "flag":
            path = skia.Path()
            path.moveTo(36, 23)
            path.quadTo(58, 18, 87, 34)
            path.quadTo(94, 38, 87, 43)
            path.lineTo(36, 62)
            path.close()
            canvas.drawPath(path, skia.Paint(Color=color("#E16464"), AntiAlias=True))
            line(canvas, (36, 23), (36, 98), "#A54F50", 7)
        elif kind == "clock":
            paint = skia.Paint(Color=color("#607D98"), AntiAlias=True,
                               Style=skia.Paint.kStroke_Style, StrokeWidth=7,
                               StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
            canvas.drawCircle(60, 60, 38, paint)
            path = skia.Path()
            path.moveTo(60, 35)
            path.lineTo(60, 60)
            path.lineTo(79, 73)
            canvas.drawPath(path, paint)
            canvas.drawCircle(60, 60, 4, skia.Paint(Color=color("#607D98"), AntiAlias=True))
        else:
            raise ValueError(f"Unknown Rounded icon: {kind}")
    finally:
        canvas.restore()
