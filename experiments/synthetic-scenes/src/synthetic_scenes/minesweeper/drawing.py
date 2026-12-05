"""Small shared Skia drawing helpers. Colors are RGB hex strings."""

import math

import skia

from .fonts import local_font_path, typeface_for
from .defaults import FONT_DX, FONT_DY, FONT_SX, FONT_SY, NATIVE_FLAG_DEFAULTS, NATIVE_MINE_DEFAULTS


def color(value: str):
    return skia.Color(*bytes.fromhex(value.lstrip('#')))


def mix(a: str, b: str, t: float) -> str:
    """Blend encoded RGB channels directly, rounding half to even."""
    first = bytes.fromhex(a.lstrip('#'))
    second = bytes.fromhex(b.lstrip('#'))
    channels = [round(x + (y - x) * t) for x, y in zip(first, second)]
    return '#' + bytes(channels).hex()


def rect(canvas, x, y, w, h, fill):
    bounds = skia.Rect.MakeXYWH(x, y, w, h)
    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    canvas.drawRect(bounds, paint)


def rounded_rect(canvas, x, y, w, h, radius, fill):
    bounds = skia.Rect.MakeXYWH(x, y, w, h)
    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    canvas.drawRoundRect(bounds, radius, radius, paint)


def polygon(canvas, points, fill):
    path = skia.Path()
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    path.close()

    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    canvas.drawPath(path, paint)


def line(canvas, a, b, fill, width):
    paint = skia.Paint(
        Color=color(fill),
        StrokeWidth=width,
        AntiAlias=True,
        StrokeCap=skia.Paint.kRound_Cap,
    )
    canvas.drawLine(*a, *b, paint)


def circle(canvas, x, y, radius, fill):
    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    canvas.drawCircle(x, y, radius, paint)


def gradient(canvas, x, y, w, h, top, bottom):
    bounds = skia.Rect.MakeXYWH(x, y, w, h)
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(x, y), skia.Point(x, y + h)],
        [color(top), color(bottom)],
    )
    paint = skia.Paint(AntiAlias=True)
    paint.setShader(shader)
    canvas.drawRect(bounds, paint)


def font_for(family, size, bold=True):
    face = typeface_for(family, bold)
    font = skia.Font(face, size)
    if local_font_path(family) is not None:
        font.setEdging(skia.Font.Edging.kAntiAlias)
    return font


def text(canvas, value, cx, cy, font, fill):
    bounds = skia.Rect()
    font.measureText(value, bounds=bounds)

    x = cx - (bounds.left() + bounds.right()) / 2
    y = cy - (bounds.top() + bounds.bottom()) / 2
    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    canvas.drawString(value, x, y, font, paint)


def font_text(canvas, value, cx, cy, font, fill, cell_size,
              font_sx=FONT_SX, font_sy=FONT_SY, font_dx=FONT_DX, font_dy=FONT_DY):
    if font_sx == 1.0 and font_sy == 1.0 and font_dx == 0.0 and font_dy == 0.0:
        text(canvas, value, cx, cy, font, fill)
        return
    canvas.save()
    try:
        canvas.translate(cx + font_dx * cell_size, cy + font_dy * cell_size)
        canvas.scale(font_sx, font_sy)
        text(canvas, value, 0, 0, font, fill)
    finally:
        canvas.restore()


def flag(canvas, x, y, s, fill=NATIVE_FLAG_DEFAULTS["classic"]["flag_fill"], ink=NATIVE_FLAG_DEFAULTS["classic"]["flag_ink"], *, base=NATIVE_FLAG_DEFAULTS["classic"]["flag_base"]):
    pole = [(x + .53*s, y + .22*s), (x + .53*s, y + .77*s)]
    banner = [
        (x + .53*s, y + .19*s),
        (x + .20*s, y + .36*s),
        (x + .53*s, y + .48*s),
    ]
    trapezium = [
        (x + .42*s, y + .68*s),
        (x + .64*s, y + .68*s),
        (x + .75*s, y + .79*s),
        (x + .30*s, y + .79*s),
    ]
    if base == "stepped":
        base = [(x + a*s, y + b*s) for a, b in (
            (.42, .66), (.64, .66), (.64, .72), (.75, .72),
            (.75, .79), (.30, .79), (.30, .72), (.42, .72),
        )]
    elif base == "trapezium":
        base = trapezium
    else:
        raise ValueError(f"Unknown Classic flag base: {base}")
    line(canvas, *pole, ink, .055*s)
    polygon(canvas, banner, fill)
    polygon(canvas, base, ink)


def mine(canvas, x, y, s, fill=NATIVE_MINE_DEFAULTS["classic"]["mine_body"]):
    cx = x + s / 2
    cy = y + s / 2

    for i in range(4):
        angle = i * math.pi / 4
        dx = math.cos(angle) * s * .34
        dy = math.sin(angle) * s * .34
        line(canvas, (cx-dx, cy-dy), (cx+dx, cy+dy), fill, .055*s)

    circle(canvas, cx, cy, s*.24, fill)
    circle(canvas, cx-s*.08, cy-s*.08, s*.05, '#ffffff')
