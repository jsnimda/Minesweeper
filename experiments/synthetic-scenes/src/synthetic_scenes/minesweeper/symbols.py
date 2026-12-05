"""Canonical cell-relative symbol geometry for native and independent designs."""

import math
from contextlib import contextmanager

import skia

from . import defaults

from .drawing import circle, color, flag, line, mine, mix, polygon, rounded_rect
from .flag_palettes import CLASSIC_FLAG, GOOGLE_FLAG, MICROSOFT_FLAG, SWALLOWTAIL_FLAG, WAVING_FLAG, INDEPENDENT_FLAG
from .mine_colors import (
    CLASSIC_MINE_BODY, MICROSOFT_MINE_BODY, GOOGLE_MINE_BODY,
    MINE_DECORATIVE_MIX, shaded_mine_colors,
)
from .independent_symbols import draw_cartoon_bomb, draw_flower


@contextmanager
def _transform(canvas, x, y, size, pitch, scale, sx, sy, flip, dx, dy, rotation):
    canvas.save()
    try:
        canvas.translate(x + size / 2 + dx * pitch, y + size / 2 + dy * pitch)
        canvas.rotate(rotation)
        canvas.scale(scale * sx * (-1 if flip else 1), scale * sy)
        canvas.translate(-size / 2, -size / 2)
        yield
    finally:
        canvas.restore()


def draw_flag(canvas, x, y, size, style, *, fill=None, ink=None, design=None,
              base=None, scale=defaults.FLAG_SCALE, sx=defaults.FLAG_SX, sy=defaults.FLAG_SY, flip=defaults.FLAG_FLIP,
              dx=defaults.FLAG_DX, dy=defaults.FLAG_DY, rotation=defaults.FLAG_ROTATION, pitch=None):
    native = design is None
    if native:
        design = defaults.NATIVE_FLAG_DESIGNS.get(style, "triangular")
    if base is None:
        base = (defaults.CLASSIC_FLAG_BASE if design == "classic" else
                defaults.MICROSOFT_NATIVE_FLAG_BASE if native and style == "microsoft" else
                defaults.MODERN_FLAG_BASE)
    if design == 'classic':
        if base not in ('trapezium', 'stepped'):
            raise ValueError(f'Invalid Classic flag base: {base}')
        fill = fill or CLASSIC_FLAG[0]
        ink = ink or CLASSIC_FLAG[1]
    else:
        if design not in ('triangular', 'rectangular', 'swallowtail', 'waving'):
            raise ValueError(f'Unknown flag design: {design}')
        if base not in ('none', 'rounded'):
            raise ValueError(f'Invalid modern flag base: {base}')
        palette = (GOOGLE_FLAG if native and style == 'google' else MICROSOFT_FLAG if native
                   else SWALLOWTAIL_FLAG if design == 'swallowtail' else WAVING_FLAG if design == 'waving'
                   else INDEPENDENT_FLAG)
        fill, ink = fill or palette[0], ink or palette[1]
    with _transform(canvas, x, y, size, size if pitch is None else pitch,
                    scale, sx, sy, flip, dx, dy, rotation):
        if design == 'classic':
            flag(canvas, 0, 0, size, fill=fill, ink=ink, base=base)
            return
        line(canvas, (.39*size, .20*size), (.39*size, .79*size), ink, .065*size)
        if design == 'triangular':
            points = ((.39, .19), (.78, .32), (.39, .48))
        elif design == 'rectangular':
            points = ((.39, .19), (.78, .19), (.78, .48), (.39, .48))
        elif design == 'swallowtail':
            points = ((.39, .19), (.78, .19), (.65, .335), (.78, .48), (.39, .48))
        else:
            path = skia.Path()
            path.moveTo(37.44/96*size, 21.16/96*size)
            path.quadTo(47/96*size, 12.40/96*size, 56/96*size, 21.16/96*size)
            path.quadTo(65/96*size, 29.92/96*size, 74.88/96*size, 21.16/96*size)
            path.lineTo(74.88/96*size, 43.16/96*size)
            path.quadTo(65/96*size, 51.92/96*size, 56/96*size, 43.16/96*size)
            path.quadTo(47/96*size, 34.40/96*size, 37.44/96*size, 43.16/96*size)
            path.close()
            canvas.drawPath(path, skia.Paint(Color=color(fill), AntiAlias=True))
            points = None
        if points is not None:
            polygon(canvas, [(a*size, b*size) for a, b in points], fill)
        if base == 'rounded':
            rounded_rect(canvas, .23*size, .73*size, .36*size, .08*size, .025*size, ink)


def _metal_mine(canvas, x, y, size, body):
    """Draw the shared glossy sphere and eight spikes in cell-relative units."""
    cx, cy = x + size/2, y + size/2
    unit = size / 96
    spike_color, tones = shaded_mine_colors(body)
    for index in range(8):
        angle = index * math.tau / 8
        cosine, sine = math.cos(angle), math.sin(angle)
        points = [
            (cx + (px*cosine - py*sine)*unit, cy + (px*sine + py*cosine)*unit)
            for px, py in ((-5, -19), (0, -37), (5, -19))
        ]
        polygon(canvas, points, spike_color)

    radius = 25 * unit
    body_paint = skia.Paint(AntiAlias=True)
    body_paint.setShader(skia.GradientShader.MakeRadial(
        skia.Point(cx - 6*unit, cy - 12.5*unit), 40*unit,
        [color(tone) for tone in tones], [0., .40, .75, 1.],
    ))
    canvas.drawCircle(cx, cy, radius, body_paint)

    # Clip before rotating so the white highlight cannot extend outside the sphere.
    canvas.save()
    try:
        clip = skia.Path()
        clip.addCircle(cx, cy, radius)
        canvas.clipPath(clip, doAntiAlias=True)
        canvas.translate(cx - 3*unit, cy - 13*unit)
        canvas.rotate(-15)
        highlight = skia.Paint(AntiAlias=True)
        highlight.setShader(skia.GradientShader.MakeLinear(
            [skia.Point(0, -8*unit), skia.Point(0, 8*unit)],
            [skia.ColorSetARGB(round(.95*255), 255, 255, 255),
             skia.ColorSetARGB(round(.15*255), 255, 255, 255)],
            [0., 1.],
        ))
        canvas.drawOval(skia.Rect.MakeLTRB(-17*unit, -8*unit, 17*unit, 8*unit), highlight)
    finally:
        canvas.restore()


def _google_mine(canvas, x, y, size, body, *, independent=False):
    circle(canvas, x + size/2, y + size/2, .25*size, body or GOOGLE_MINE_BODY)
    glint = '#777777' if body is None else (mix(body, '#ffffff', MINE_DECORATIVE_MIX) if independent else mix(body, '#ffffff', .25))
    circle(canvas, x + .43*size, y + .42*size, .07*size, glint)


def draw_mine(canvas, x, y, size, style, variant=defaults.MINE_VARIANT, *, body=None, design=None,
              scale=defaults.MINE_SCALE, sx=defaults.MINE_SX, sy=defaults.MINE_SY, flip=defaults.MINE_FLIP, dx=defaults.MINE_DX, dy=defaults.MINE_DY,
              rotation=defaults.MINE_ROTATION, pitch=None):
    native = design is None
    if native:
        design = "flower" if style == "windows7" and variant == "flower" else defaults.NATIVE_MINE_DESIGNS.get(style, "classic")
    if design not in ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb'):
        raise ValueError(f'Unknown mine design: {design}')
    with _transform(canvas, x, y, size, size if pitch is None else pitch,
                    scale, sx, sy, flip, dx, dy, rotation):
        if design == 'classic':
            default = MICROSOFT_MINE_BODY if native and style == 'microsoft' else CLASSIC_MINE_BODY
            mine(canvas, 0, 0, size, fill=body or default)
        elif design == 'circle':
            _google_mine(canvas, 0, 0, size, body, independent=not native)
        elif design == 'shaded':
            _metal_mine(canvas, 0, 0, size, body)
        elif design == 'flower':
            draw_flower(canvas, 0, 0, size, body)
        else:
            draw_cartoon_bomb(canvas, 0, 0, size, body)
