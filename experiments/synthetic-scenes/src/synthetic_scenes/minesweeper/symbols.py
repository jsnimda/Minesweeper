"""Procedural symbols; no original sprite assets are embedded."""

import math

import skia

from .drawing import circle, color, flag, line, mine, mix, polygon, rounded_rect
from .flag_palettes import CLASSIC_FLAG, WINDOWS7_FLAG, GOOGLE_FLAG, MICROSOFT_FLAG
from .mine_colors import (
    CLASSIC_MINE_BODY, MICROSOFT_MINE_BODY, GOOGLE_MINE_BODY, METAL_MINE_BODY,
    MINE_DECORATIVE_MIX, shaded_mine_colors, legacy_metal_colors,
)
from .independent_symbols import draw_flower, draw_independent_flag, draw_independent_mine


def draw_flag(canvas, x, y, size, style, *, fill=None, ink=None, design=None,
              base="trapezium", stroke_width=5 / 96, scale=.62, sx=1.0, sy=1.0,
              flip=False, dx=0.0, dy=0.0, rotation=0.0, pitch=None):
    if design is not None:
        draw_independent_flag(
            canvas, x, y, size, size if pitch is None else pitch, design,
            base=base, stroke_width=stroke_width, fill=fill, ink=ink,
            scale=scale, sx=sx, sy=sy, flip=flip, dx=dx, dy=dy, rotation=rotation,
        )
        return

    if style == 'classic':
        flag(canvas, x, y, size, fill=fill or CLASSIC_FLAG[0], ink=ink or CLASSIC_FLAG[1])
        return

    if style == 'windows7':
        flag(canvas, x, y, size, fill='#ffffff', ink='#d9f1ff')
        flag(canvas, x + .055*size, y + .035*size, .89*size,
             fill=fill or WINDOWS7_FLAG[0], ink=ink or WINDOWS7_FLAG[1])
        return

    # Modern and Google use flat silhouettes, without a Classic bevel/base.
    pole_color = ink or (GOOGLE_FLAG[1] if style == 'google' else MICROSOFT_FLAG[1])
    line(canvas, (x+.39*size, y+.20*size),
         (x+.39*size, y+.79*size), pole_color, .065*size)
    banner = [(x+.39*size, y+.19*size), (x+.78*size, y+.32*size),
              (x+.39*size, y+.48*size)]
    polygon(canvas, banner, fill or (GOOGLE_FLAG[0] if style == 'google' else MICROSOFT_FLAG[0]))
    if style == 'microsoft':
        rounded_rect(canvas, x+.23*size, y+.73*size, .36*size,
                     .08*size, .025*size, pole_color)


def _metal_mine(canvas, x, y, size, body, *, independent=False):
    cx, cy = x + size/2, y + size/2
    if body is None:
        spikes = '#68737d'
        tones = ('#f6f7f8', METAL_MINE_BODY, '#333c44')
    else:
        if independent:
            spikes, tones = body, shaded_mine_colors(body)
        else:
            spikes, tones = legacy_metal_colors(body)
    for index in range(10):
        angle = index * math.tau / 10
        points = []
        for radius, offset in ((.19, -.17), (.38, 0), (.19, .17)):
            points.append((cx + radius*size*math.cos(angle+offset),
                           cy + radius*size*math.sin(angle+offset)))
        polygon(canvas, points, spikes)
    paint = skia.Paint(AntiAlias=True)
    paint.setShader(skia.GradientShader.MakeRadial(
        skia.Point(cx-.09*size, cy-.10*size), .37*size,
        [color(tone) for tone in tones],
        [0., .48, 1.],
    ))
    canvas.drawCircle(cx, cy, .245*size, paint)
    circle(canvas, cx-.09*size, cy-.10*size, .045*size,
           mix(body, '#ffffff', MINE_DECORATIVE_MIX) if independent and body is not None else '#ffffff')


def _google_mine(canvas, x, y, size, body, *, independent=False):
    circle(canvas, x + size/2, y + size/2, .25*size, body or GOOGLE_MINE_BODY)
    glint = '#777777' if body is None else (mix(body, '#ffffff', MINE_DECORATIVE_MIX) if independent else mix(body, '#ffffff', .25))
    circle(canvas, x + .43*size, y + .42*size, .07*size, glint)


def draw_mine(canvas, x, y, size, style, variant="classic", *, body=None, design=None,
              stroke_width=4 / 96, scale=.72, sx=1.0, sy=1.0, flip=False,
              dx=0.0, dy=0.0, rotation=0.0, pitch=None):
    if design is not None:
        draw_independent_mine(
            canvas, x, y, size, size if pitch is None else pitch, design,
            stroke_width=stroke_width, body=body, scale=scale, sx=sx, sy=sy,
            flip=flip, dx=dx, dy=dy, rotation=rotation,
        )
        return

    if style == 'windows7':
        if variant == 'flower':
            draw_flower(canvas, x, y, size, body)
        else:
            _metal_mine(canvas, x, y, size, body)
    elif style == 'google':
        _google_mine(canvas, x, y, size, body)
    elif style == 'microsoft':
        mine(canvas, x, y, size, fill=body or MICROSOFT_MINE_BODY)
    else:
        mine(canvas, x, y, size, fill=body or CLASSIC_MINE_BODY)
