"""Flat header icons in a 120-unit reference coordinate system."""
import skia

from ..drawing import color, rect


def draw_icon(canvas, bounds, kind, *, foreground="#EEEEEE"):
    x, y, right, bottom = bounds
    size = min(right - x, bottom - y)
    canvas.save()
    try:
        canvas.translate((x + right - size) / 2, (y + bottom - size) / 2)
        canvas.scale(size / 120, size / 120)
        if kind == "mine":
            cutout = skia.Path()
            cutout.addCircle(48, 48, 7)
            canvas.clipPath(cutout, skia.ClipOp.kDifference, True)
            for index in range(8):
                canvas.save()
                canvas.rotate(index * 45, 60, 60)
                rect(canvas, 54, 16, 12, 24, foreground)
                canvas.restore()
            canvas.drawCircle(60, 60, 30, skia.Paint(Color=color(foreground), AntiAlias=True))
        elif kind == "clock":
            paint = skia.Paint(Color=color(foreground), AntiAlias=True,
                               Style=skia.Paint.kStroke_Style, StrokeWidth=7,
                               StrokeCap=skia.Paint.kSquare_Cap, StrokeJoin=skia.Paint.kMiter_Join)
            canvas.drawCircle(60, 60, 38, paint)
            path = skia.Path()
            path.moveTo(60, 35)
            path.lineTo(60, 60)
            path.lineTo(80, 72)
            canvas.drawPath(path, paint)
        else:
            raise ValueError(f"Unknown Flat icon: {kind}")
    finally:
        canvas.restore()
