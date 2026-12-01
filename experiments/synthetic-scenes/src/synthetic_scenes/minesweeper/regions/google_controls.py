"""Google toolbar icons drawn in a 120-unit reference coordinate system."""
import skia

from ..drawing import color, line, polygon, rect, rounded_rect


def draw_icon(canvas, bounds, kind):
    x, y, right, bottom = bounds
    size = min(right - x, bottom - y)
    canvas.save()
    try:
        canvas.translate((x + right - size) / 2, (y + bottom - size) / 2)
        canvas.scale(size / 120, size / 120)
        if kind == "flag":
            line(canvas, (36, 22), (36, 99), "#A54220", 7)
            polygon(canvas, [(39, 23), (91, 40), (39, 59)], "#F4511E")
        elif kind == "stopwatch":
            rounded_rect(canvas, 47, 12, 26, 10, 2, "#FBC02D")
            rect(canvas, 55, 21, 10, 9, "#FBC02D")
            canvas.save()
            canvas.rotate(42, 87.5, 30)
            rounded_rect(canvas, 83, 22, 9, 16, 2, "#FBC02D")
            canvas.restore()
            canvas.drawCircle(60, 66, 37, skia.Paint(Color=color("#FBC02D"), AntiAlias=True))
            canvas.drawCircle(60, 66, 29, skia.Paint(Color=color("#FFFDF4"), AntiAlias=True))
            path = skia.Path()
            path.moveTo(60, 45)
            path.lineTo(60, 66)
            path.lineTo(75, 75)
            canvas.drawPath(path, skia.Paint(
                Color=color("#D6A42A"), AntiAlias=True, Style=skia.Paint.kStroke_Style,
                StrokeWidth=5, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            ))
            canvas.drawCircle(60, 66, 3.2, skia.Paint(Color=color("#C99421"), AntiAlias=True))
        else:
            raise ValueError(f"Unknown Google toolbar icon: {kind}")
    finally:
        canvas.restore()
