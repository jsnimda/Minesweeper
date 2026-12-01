"""Procedural metallic badges for the Windows 7 controls."""
import math

import skia

from ..drawing import color, line


def _paint(fill, *, stroke=0):
    return skia.Paint(Color=color(fill), AntiAlias=True,
                      Style=skia.Paint.kStroke_Style if stroke else skia.Paint.kFill_Style,
                      StrokeWidth=stroke)


def _radial(center, radius, colors, positions):
    shader = skia.GradientShader.MakeRadial(
        skia.Point(*center), radius, [color(value) for value in colors], positions,
    )
    return skia.Paint(Shader=shader, AntiAlias=True)


def _draw_badge(canvas):
    canvas.drawCircle(60, 60, 46, _paint("#72879D"))
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(16, 16), skia.Point(77.6, 104)],
        [color(value) for value in ("#FFFFFF", "#A6B7C5", "#F4F7FA", "#8297AB")],
        [0.0, .45, .75, 1.0],
    )
    canvas.drawCircle(60, 60, 44, skia.Paint(Shader=shader, AntiAlias=True))
    canvas.drawCircle(60, 60, 37, _radial(
        (45.2, 41.5), 62.9, ("#FFFFFF", "#BCCBD7"), [0.0, 1.0],
    ))
    canvas.drawCircle(60, 60, 37, _paint("#9BAAB9", stroke=1.2))


def _draw_clock(canvas):
    for index in range(12):
        angle = math.tau * index / 12
        sine, cosine = math.sin(angle), math.cos(angle)
        line(canvas, (60 + 29*sine, 60 - 29*cosine),
             (60 + 33*sine, 60 - 33*cosine), "#637787", 2.8 if index % 3 == 0 else 1.5)
    line(canvas, (60, 36), (60, 60), "#4C6275", 4.5)
    line(canvas, (60, 60), (77, 70), "#4C6275", 4.5)
    canvas.drawCircle(60, 60, 4, _paint("#697F90"))


def _draw_mine(canvas):
    spike = skia.Path()
    spike.moveTo(55, 43)
    spike.lineTo(57, 30)
    spike.lineTo(63, 30)
    spike.lineTo(65, 43)
    spike.close()
    for index in range(8):
        canvas.save()
        canvas.rotate(index * 45, 60, 60)
        canvas.drawPath(spike, _paint("#4A525A"))
        canvas.restore()
    canvas.drawCircle(60, 60, 22, _radial(
        (51.2, 49), 35.2, ("#F5F8FA", "#AAB2B9", "#303840"), [0.0, .35, 1.0],
    ))
    canvas.drawCircle(60, 60, 22, _paint("#4A525A", stroke=.8))


def _draw_flower(canvas):
    petal = skia.Rect.MakeLTRB(50, 28, 70, 56)
    for index in range(8):
        canvas.save()
        canvas.rotate(index * 45, 60, 60)
        canvas.drawOval(petal, _paint("#F6EAF5"))
        canvas.drawOval(petal, _paint("#B88BB4", stroke=1.2))
        canvas.restore()
    canvas.drawCircle(60, 60, 13, _paint("#F1BE32"))
    canvas.drawCircle(60, 60, 13, _paint("#BE8D20", stroke=1.5))
    canvas.drawCircle(56, 56, 5, _paint("#FFE58B"))


def draw_control_icon(canvas, box, kind):
    """Map a 92-unit badge into the square control container."""
    x, y, right, bottom = box
    size = min(right - x, bottom - y)
    canvas.save()
    try:
        canvas.translate((x + right - size) / 2, (y + bottom - size) / 2)
        canvas.scale(size / 92, size / 92)
        canvas.translate(-14, -14)
        _draw_badge(canvas)
        if kind == "clock":
            _draw_clock(canvas)
        elif kind == "mine":
            _draw_mine(canvas)
        elif kind == "flower":
            _draw_flower(canvas)
        elif kind != "badge":
            raise ValueError(f"Unknown Windows 7 control icon: {kind}")
    finally:
        canvas.restore()
