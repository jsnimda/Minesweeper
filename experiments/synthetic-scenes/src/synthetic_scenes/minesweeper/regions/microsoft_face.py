"""Microsoft sidebar face rendered from a 120-unit reference."""
import math

import skia

from ..drawing import color, line


def _paint(shade, *, stroke=0, alpha=255):
    return skia.Paint(Color=color(shade), Alpha=alpha, AntiAlias=True,
                      Style=skia.Paint.kStroke_Style if stroke else skia.Paint.kFill_Style,
                      StrokeWidth=stroke, StrokeCap=skia.Paint.kRound_Cap,
                      StrokeJoin=skia.Paint.kRound_Join)


def _ellipse(canvas, x, y, rx, ry, shade, alpha=255):
    canvas.drawOval(skia.Rect.MakeLTRB(x-rx, y-ry, x+rx, y+ry), _paint(shade, alpha=alpha))


def _path(canvas, commands, shade, stroke=0):
    path = skia.Path()
    for operation, coords in commands:
        getattr(path, operation)(*coords)
    canvas.drawPath(path, _paint(shade, stroke=stroke))


def _curve(canvas, start, control, end, shade, stroke):
    _path(canvas, [("moveTo", start), ("quadTo", (*control, *end))], shade, stroke)


def _surface(canvas):
    canvas.drawCircle(60, 63, 44, _paint("#000000", alpha=round(.22 * 255)))
    shader = skia.GradientShader.MakeRadial(
        skia.Point(17 + .32*86, 17 + .23*86), .82*86,
        [color(value) for value in ("#FFF68D", "#FFDC3E", "#FFC026", "#EF9217")],
        [0.0, .45, .80, 1.0],
    )
    canvas.drawCircle(60, 60, 43, skia.Paint(Shader=shader, AntiAlias=True))


def _eyes(canvas, sad=False):
    for x in (45, 75):
        _ellipse(canvas, x, 50 if sad else 47, 6.5, 8.5 if sad else 9, "#3E2815")
        canvas.drawCircle(x - (1.5 if sad else 2), 47 if sad else 43.5,
                          2 if sad else 2.2, _paint("#FFFFFF"))


def _open_mouth(canvas):
    interior = [(34, 65), (60, 73, 86, 65), (82, 91, 60, 91), (38, 91, 34, 65)]
    teeth = [(37, 66), (60, 73, 83, 66), (80, 74), (60, 80, 40, 74)]
    tongue = [(47, 86), (60, 74, 73, 86), (60, 95, 47, 86)]
    _path(canvas, [("moveTo", interior[0])] + [("quadTo", v) for v in interior[1:]]
          + [("close", ())], "#542819")
    _path(canvas, [("moveTo", teeth[0]), ("quadTo", teeth[1]), ("lineTo", teeth[2]),
                   ("quadTo", teeth[3]), ("close", ())], "#FFFDF4")
    _path(canvas, [("moveTo", tongue[0]), ("quadTo", tongue[1]), ("quadTo", tongue[2]),
                   ("close", ())], "#E66A50")


def _star_eyes(canvas):
    for center_x in (42, 78):
        path = skia.Path()
        for index in range(10):
            angle = index * math.pi / 5 - math.pi / 2
            radius = 15 if index % 2 == 0 else 7
            x = center_x + radius * math.cos(angle)
            y = 47 + radius * math.sin(angle)
            if index == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        path.close()
        canvas.drawPath(path, _paint("#9A4B12"))
        canvas.drawPath(path, _paint("#74360F", stroke=1.1))
        canvas.drawCircle(center_x - 3, 43, 2.6, _paint("#FFEBA2"))


def draw_face(canvas, bounds, status):
    """Draw directly into the existing square face container."""
    x, y, right, bottom = bounds
    size = min(right-x, bottom-y)
    canvas.save()
    try:
        scale = (size * 44 / 52) / 86
        canvas.translate((x + right) / 2, (y + bottom) / 2)
        canvas.scale(scale, scale)
        canvas.translate(-60, -60)
        _surface(canvas)
        if status in ("new", "active"):
            _eyes(canvas)
            if status == "new":
                _curve(canvas, (38, 68), (60, 93), (82, 68), "#63351C", 4.5)
            else:
                _open_mouth(canvas)
        elif status == "won":
            _star_eyes(canvas)
            _open_mouth(canvas)
        elif status == "lost":
            line(canvas, (35, 40), (52, 33), "#85511F", 3)
            line(canvas, (68, 33), (85, 40), "#85511F", 3)
            _eyes(canvas, True)
            _curve(canvas, (39, 83), (60, 58), (81, 83), "#63351C", 5)
            tear = [("moveTo", (82, 55)), ("quadTo", (72, 69, 76, 74)),
                    ("quadTo", (82, 80, 87, 74)), ("quadTo", (91, 69, 82, 55)), ("close", ())]
            _path(canvas, tear, "#5DBBEF")
            _path(canvas, tear, "#419AD6", 1)
            _curve(canvas, (81, 63), (77, 69), (79, 71), "#C9F3FF", 2.5)
        else:
            raise ValueError(f"Unknown game status: {status}")
    finally:
        canvas.restore()
