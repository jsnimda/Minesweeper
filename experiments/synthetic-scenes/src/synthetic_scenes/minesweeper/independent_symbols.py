import math
from contextlib import contextmanager
from functools import lru_cache

import skia

from .drawing import circle, color, mix
from .flag_palettes import CLASSIC_FLAG, SWALLOWTAIL_FLAG, WAVING_FLAG, INDEPENDENT_FLAG, OUTLINE_FLAG_INK
from .mine_colors import (
    NAVAL_MINE_BODY, ROUNDED_MINE_BODY, OUTLINE_MINE_BODY,
    MINE_DECORATIVE_MIX, mine_decorative_color, flower_petal_edge,
)


_REFERENCE_PITCH = 96
_FLOWER_RADIUS = .39


def _path(points, *, close=True):
    path = skia.Path()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    if close:
        path.close()
    return path


def _fill(path, ink):
    return path, skia.Paint(Color=color(ink), AntiAlias=True)


def _stroke(path, ink, width):
    paint = skia.Paint(
        Color=color(ink), AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=width, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
    )
    return path, paint


def _circle(x, y, radius):
    path = skia.Path()
    path.addCircle(x, y, radius)
    return path


def _rect(left, top, width, height, radius=0):
    path = skia.Path()
    bounds = skia.Rect.MakeXYWH(left, top, width, height)
    if radius:
        path.addRoundRect(bounds, radius, radius)
    else:
        path.addRect(bounds)
    return path


def _bounds(parts):
    bounds = None
    for path, paint in parts:
        extent = path.computeTightBounds()
        if paint.getStyle() == skia.Paint.kStroke_Style:
            # Round strokes extend the centerline by half the stroke width.
            radius = paint.getStrokeWidth() / 2
            extent.outset(radius, radius)
        # Include the endpoints of flat centerline bounds too.
        if bounds is None:
            bounds = extent
        else:
            bounds = skia.Rect.MakeLTRB(
                min(bounds.left(), extent.left()), min(bounds.top(), extent.top()),
                max(bounds.right(), extent.right()), max(bounds.bottom(), extent.bottom()),
            )
    return bounds


@contextmanager
def _symbol_transform(canvas, bounds, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
    factor = pitch * scale / max(bounds.width(), bounds.height())
    canvas.save()
    try:
        # Skia applies these to the geometry in reverse order.
        canvas.translate(x + size / 2 + dx * pitch, y + size / 2 + dy * pitch)
        if rotation:
            canvas.rotate(rotation)
        canvas.scale(factor * sx * (-1 if flip else 1), factor * sy)
        canvas.translate(-bounds.centerX(), -bounds.centerY())
        yield
    finally:
        canvas.restore()


def _draw(canvas, geometry, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
    parts, bounds = geometry
    with _symbol_transform(canvas, bounds, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
        for path, paint in parts:
            canvas.drawPath(path, paint)


@lru_cache(maxsize=128)
def _flag_geometry(design, base, stroke_width, fill, ink):
    width = stroke_width * _REFERENCE_PITCH
    pole_x = 44
    if design == "classic":
        pole_x = .53 * _REFERENCE_PITCH
        fabric = _path([
            (pole_x, .19 * _REFERENCE_PITCH),
            (.20 * _REFERENCE_PITCH, .36 * _REFERENCE_PITCH),
            (pole_x, .48 * _REFERENCE_PITCH),
        ])
    elif design == "outline":
        pole_x = 29
        fabric = skia.Path()
        fabric.moveTo(29, 20)
        fabric.quadTo(43, 13, 52, 22)
        fabric.quadTo(61, 31, 73, 22)
        fabric.lineTo(73, 50)
        fabric.quadTo(61, 58, 51, 50)
        fabric.quadTo(41, 42, 29, 49)
        fabric.lineTo(29, 78)
    elif design == "waving":
        fabric = skia.Path()
        fabric.moveTo(44, 22)
        fabric.quadTo(59, 8, 69, 23)
        fabric.quadTo(79, 38, 94, 23)
        fabric.lineTo(94, 52)
        fabric.quadTo(80, 64, 69, 49)
        fabric.quadTo(58, 34, 44, 50)
        fabric.close()
    elif design == "triangular":
        fabric = _path([(44, 18), (86, 33), (44, 48)])
    elif design == "rectangular":
        fabric = _rect(44, 17, 41, 28)
    elif design == "swallowtail":
        fabric = _path([(44, 18), (88, 18), (73, 34), (88, 49), (44, 49)])
    else:
        raise ValueError(f"Unknown flag design: {design}")

    default_fill = {"classic": CLASSIC_FLAG[0], "swallowtail": SWALLOWTAIL_FLAG[0], "waving": WAVING_FLAG[0]}
    ink = ink or (OUTLINE_FLAG_INK if design == "outline" else INDEPENDENT_FLAG[1])
    if design == "outline":
        parts = [_stroke(fabric, ink, width)]
    else:
        fabric_top = {"classic": .19 * _REFERENCE_PITCH, "waving": 22, "rectangular": 17}.get(design, 18)
        pole_start = fabric_top + width / 2
        pole_end = 77 if design != "classic" else .79 * _REFERENCE_PITCH - width / 2
        pole = _path([(pole_x, pole_start), (pole_x, pole_end)], close=False)
        parts = [_stroke(pole, ink, width), _fill(fabric, fill or default_fill.get(design, INDEPENDENT_FLAG[0]))]

    if design == "classic":
        if base == "trapezium":
            points = [(.42, .68), (.64, .68), (.75, .79), (.30, .79)]
        elif base == "stepped":
            points = [(.42, .66), (.64, .66), (.64, .72), (.75, .72),
                      (.75, .79), (.30, .79), (.30, .72), (.42, .72)]
        else:
            raise ValueError(f"Unknown Classic flag base: {base}")
        parts.append(_fill(_path([(x * _REFERENCE_PITCH, y * _REFERENCE_PITCH) for x, y in points]), ink))
    return parts, _bounds(parts)


@lru_cache(maxsize=128)
def _mine_geometry(design, stroke_width, body):
    width = stroke_width * _REFERENCE_PITCH
    ink = body or ROUNDED_MINE_BODY
    parts = []
    if design == "naval":
        for index in range(6):
            angle = index * math.tau / 6
            cosine, sine = math.cos(angle), math.sin(angle)
            spike = _path([
                (48 + x * cosine - y * sine, 48 + x * sine + y * cosine)
                for x, y in [(-5, -17), (-3, -35), (3, -35), (5, -17)]
            ])
            parts.append(_fill(spike, body or "#333333"))
        parts.append(_fill(_circle(48, 48, 23), body or NAVAL_MINE_BODY))
        parts.append(_fill(_circle(39, 38, 5), mix(body, "#ffffff", MINE_DECORATIVE_MIX) if body is not None else "#FFFFFF"))
    elif design == "rounded_spikes":
        for index in range(8):
            angle = index * math.tau / 8
            tip = (48 + .33 * 96 * math.cos(angle), 48 + .33 * 96 * math.sin(angle))
            parts.append(_stroke(_path([(48, 48), tip], close=False), ink, .092 * 96))
        parts.append(_fill(_circle(48, 48, .24 * 96), ink))
        parts.append(_fill(_circle(.43 * 96, .42 * 96, .041 * 96), mix(body, "#ffffff", MINE_DECORATIVE_MIX) if body is not None else "#E2EDF3"))
    elif design == "cartoon_bomb":
        parts.append(_fill(_circle(43, 54, 25), body or NAVAL_MINE_BODY))
        socket = _rect(48, 25, 13, 9, 2)
        rotation = skia.Matrix()
        rotation.setRotate(25, 54, 30)
        socket.transform(rotation)
        parts.append(_fill(socket, body or "#333333"))
        fuse = skia.Path()
        fuse.moveTo(56, 27)
        fuse.quadTo(65, 10, 76, 22)
        parts.append(_stroke(fuse, body or "#333333", width))
        parts.append(_stroke(_path([(76, 13), (76, 27)], close=False), "#E88C11", 3))
        parts.append(_stroke(_path([(69, 20), (83, 20)], close=False), "#E88C11", 3))
        parts.append(_fill(_circle(33, 44, 6), mix(body, "#ffffff", MINE_DECORATIVE_MIX) if body is not None else "#EEEEEE"))
    elif design == "outline":
        ink = body or OUTLINE_MINE_BODY
        parts.append(_stroke(_circle(48, 48, 23), ink, width))
        for index in range(8):
            angle = index * math.tau / 8
            dx, dy = math.cos(angle), math.sin(angle)
            spike = _path([(48 + 23 * dx, 48 + 23 * dy), (48 + 34 * dx, 48 + 34 * dy)], close=False)
            parts.append(_stroke(spike, ink, width))
    elif design == "gear":
        points = []
        for index in range(10):
            angle = index * math.tau / 10
            for radius, offset in ((.25, -.30), (.34, -.19), (.34, .19), (.25, .30)):
                points.append((48 + radius * 96 * math.cos(angle + offset),
                               48 + radius * 96 * math.sin(angle + offset)))
        parts.append(_fill(_path(points), ink))
        parts.append(_fill(_circle(48, 48, .13 * 96), mine_decorative_color(body) if body is not None else "#7C8B96"))
    else:
        raise ValueError(f"Unknown mine design: {design}")
    return parts, _bounds(parts)


def draw_flower(canvas, x, y, size, body):
    cx, cy = x + size/2, y + size/2
    petal = skia.ColorWHITE if body is None else color(body)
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


def draw_independent_flag(canvas, x, y, size, pitch, design, *, base, stroke_width,
                          fill, ink, scale, sx, sy, flip, dx, dy, rotation):
    geometry = _flag_geometry(design, base, stroke_width, fill, ink)
    _draw(canvas, geometry, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation)


def draw_independent_mine(canvas, x, y, size, pitch, design, *, stroke_width, body,
                          scale, sx, sy, flip, dx, dy, rotation):
    if design == "flower":
        # The four cardinal petals determine the bounds of the eight-petal flower.
        radius = _FLOWER_RADIUS
        bounds = skia.Rect.MakeLTRB(-radius, -radius, radius, radius)
        with _symbol_transform(canvas, bounds, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
            draw_flower(canvas, -.5, -.5, 1, body)
        return

    if design in ("circle", "shaded"):
        from .symbols import _google_mine, _metal_mine

        # The metallic mine's furthest spike tips lie at radius .38.
        radius = .36 if design == "circle" else .38
        bounds = skia.Rect.MakeLTRB(-radius, -radius, radius, radius)
        with _symbol_transform(canvas, bounds, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
            draw = _google_mine if design == "circle" else _metal_mine
            draw(canvas, -.5, -.5, 1, body, independent=True)
        return

    geometry = _mine_geometry(design, stroke_width, body)
    _draw(canvas, geometry, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation)
