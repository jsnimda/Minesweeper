"""Shared flower and cartoon bomb drawing primitives."""

import math

import skia

from .defaults import CARTOON_MINE_ACCENT, CARTOON_MINE_BODY, FLOWER_MINE_BODY

from .drawing import circle, color, line, mix, rounded_rect
from .mine_colors import MINE_DECORATIVE_MIX, flower_petal_edge

_FLOWER_RADIUS = .39


def draw_flower(canvas, x, y, size, body):
    cx, cy = x + size/2, y + size/2
    petal = color(FLOWER_MINE_BODY if body is None else body)
    edge = '#c8d3db' if body is None else flower_petal_edge(body)
    for index in range(8):
        angle = index * math.tau / 8
        canvas.save()
        canvas.translate(cx, cy)
        canvas.rotate(math.degrees(angle))
        bounds = skia.Rect.MakeXYWH(-.10*size, -_FLOWER_RADIUS*size, .20*size, .31*size)
        paint = skia.Paint(Color=color(edge), AntiAlias=True)
        canvas.drawOval(bounds, paint)
        bounds = skia.Rect.MakeXYWH(-.085*size, -.38*size, .17*size, .28*size)
        canvas.drawOval(bounds, skia.Paint(Color=petal, AntiAlias=True))
        canvas.restore()
    circle(canvas, cx, cy, .15*size, '#ce9417')
    circle(canvas, cx-.015*size, cy-.025*size, .12*size, '#f6c832')


def draw_cartoon_bomb(canvas, x, y, size, body):
    canvas.save()
    try:
        canvas.translate(x, y)
        canvas.scale(size / 96, size / 96)
        circle(canvas, 43, 54, 25, body or CARTOON_MINE_BODY)
        canvas.save()
        canvas.translate(54, 30)
        canvas.rotate(25)
        canvas.translate(-54, -30)
        rounded_rect(canvas, 48, 25, 13, 9, 2, body or CARTOON_MINE_ACCENT)
        canvas.restore()
        fuse = skia.Path()
        fuse.moveTo(56, 27)
        fuse.quadTo(65, 10, 76, 22)
        paint = skia.Paint(Color=color(body or CARTOON_MINE_ACCENT), AntiAlias=True,
                           Style=skia.Paint.kStroke_Style, StrokeWidth=4,
                           StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        canvas.drawPath(fuse, paint)
        line(canvas, (76, 13), (76, 27), '#E88C11', 3)
        line(canvas, (69, 20), (83, 20), '#E88C11', 3)
        circle(canvas, 33, 44, 6, mix(body, '#ffffff', MINE_DECORATIVE_MIX)
               if body is not None else '#EEEEEE')
    finally:
        canvas.restore()
