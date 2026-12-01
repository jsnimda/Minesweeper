"""Procedural glass tiles inspired by the Win7 blue and green atlases.

No sprite pixels are used at rendering time. The lighting field is an
approximation, not a reconstruction of the original atlas.
"""

import math

import skia

from ..color_sampling import relative_luminance
from ..drawing import color, gradient, mix, rect, rounded_rect
from ..windows7_color import (
    COVERED_DARK_MIX, COVERED_LIGHT_MIX, REVEALED_DARK_MIX, REVEALED_LIGHT_MIX,
)


THEMES = {
    'default': {
        'dark': '#263c9e',
        'light': '#a8e0ff',
        'edge': '#192c66',
        'opened_dark': '#a8b1ce',
        'opened_light': '#e6f5fa',
    },
    'green': {
        'dark': '#31732e',
        'light': '#a4ef94',
        'edge': '#244822',
        'opened_dark': '#a1cda0',
        'opened_light': '#edffeb',
    },
}
THEMES['blue'] = THEMES['default']


def lighting(row, col):
    """Broad diagonal light bands over a gradually darker board."""
    band = .5 + .5 * math.cos((row - col * .20) * 1.0)
    falloff = math.exp(-row / 22 - col / 65)
    return min(1., .15 + .65 * band * falloff + .18 * falloff)


def board_lighting(row, col, rows, columns, style):
    """Sample a fixed board-relative lighting field at a cell position."""
    if style == 'banded':
        return lighting(row, col)
    if style == 'uniform':
        return .55
    x = col / (columns - 1) if columns > 1 else .5
    y = row / (rows - 1) if rows > 1 else .5
    if style == 'linear':
        intensity = 1 - (x + y) / 2
    elif style == 'single_band':
        intensity = math.exp(-((x + y - 1) / .45) ** 2)
    elif style == 'radial':
        intensity = max(0., 1 - math.hypot(x - .5, y - .5) / math.sqrt(.5))
    else:
        raise ValueError(f'Unknown Windows 7 lighting style: {style}')
    return .15 + .83 * intensity


def resolve_palette(override):
    return {
        'dark': override.covered_dark or mix(override.covered, '#000000', COVERED_DARK_MIX),
        'light': override.covered_light or mix(override.covered, '#ffffff', COVERED_LIGHT_MIX),
        'edge': override.covered_edge or mix(override.covered, '#000000', .40),
        'opened_dark': override.revealed_dark or mix(override.revealed, '#000000', REVEALED_DARK_MIX),
        'opened_light': override.revealed_light or mix(override.revealed, '#ffffff', REVEALED_LIGHT_MIX),
        'opened_edge': override.revealed_edge or mix(override.revealed, '#000000', .25),
        'glass_shadow': '#000000',
    }


def highlight_multiplier(primary: str) -> float:
    """Attenuate white glass highlights according to primary luminance."""
    return min(1.0, 0.25 + 2.5 * relative_luminance(primary))


def covered_glass_colors(tone, shadow='#141c37', highlight=1.0):
    """Colors of the covered glass face gradient, before its reflection."""
    return mix(tone, '#ffffff', .33 * highlight), tone, mix(tone, shadow, .23)


def covered_reflection_alpha(highlight=1.0):
    return round(35 * highlight)


def covered_specular_color(tone, highlight=1.0):
    return mix(tone, '#ffffff', .55 * highlight)


def _glass_body(canvas, x, y, s, tone, shadow='#141c37', highlight=1.0):
    inset = .10 * s
    bounds = skia.Rect.MakeXYWH(x + inset, y + inset, s - 2*inset, s - 2*inset)
    radius = .075 * s
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(x, y), skia.Point(x + s, y + s)],
        [color(stop) for stop in covered_glass_colors(tone, shadow, highlight)],
        [0., .43, 1.],
    )
    paint = skia.Paint(AntiAlias=True)
    paint.setShader(shader)
    canvas.drawRoundRect(bounds, radius, radius, paint)

    # A broad curved reflection, clipped to the inner glass face.
    canvas.save()
    canvas.clipRRect(skia.RRect.MakeRectXY(bounds, radius, radius), doAntiAlias=True)
    reflection = skia.Path()
    reflection.moveTo(x, y)
    reflection.lineTo(x + s, y)
    reflection.cubicTo(x + .86*s, y + .50*s, x + .49*s, y + .67*s, x, y + .62*s)
    reflection.close()
    canvas.drawPath(reflection, skia.Paint(Color=skia.ColorWHITE, Alpha=covered_reflection_alpha(highlight), AntiAlias=True))
    canvas.restore()


def _hidden(canvas, x, y, s, palette, light, *, highlight=1.0):
    tone = mix(palette['dark'], palette['light'], light)
    rect(canvas, x, y, s, s, palette['edge'])
    rounded_rect(canvas, x+.025*s, y+.025*s, .95*s, .95*s, .085*s,
                 mix(tone, '#ffffff', .35 * highlight))
    rounded_rect(canvas, x+.055*s, y+.055*s, .89*s, .89*s, .08*s,
                 mix(tone, palette['edge'], .36))
    _glass_body(canvas, x, y, s, tone, palette.get('glass_shadow', '#141c37'), highlight)
    rounded_rect(canvas, x+.14*s, y+.13*s, .68*s, .027*s, .013*s,
                 covered_specular_color(tone, highlight))


def revealed_gradient_colors(tone, highlight=1.0):
    """Return the revealed face's light and base gradient colors."""
    return mix(tone, '#ffffff', .23 * highlight), tone


def _opened(canvas, x, y, s, palette, light, neighbors, *, covered_shadow=True, highlight=1.0):
    tone = mix(palette['opened_dark'], palette['opened_light'], light)
    opened_edge = palette.get('opened_edge')
    edge = palette['edge'] if opened_edge is None else opened_edge
    rect(canvas, x, y, s, s, mix(edge, tone, .62) if opened_edge is None else opened_edge)
    rect(canvas, x+.026*s, y+.026*s, .948*s, .948*s, mix(tone, '#ffffff', .65 * highlight))
    gradient(canvas, x+.075*s, y+.075*s, .85*s, .85*s,
             *revealed_gradient_colors(tone, highlight))
    # Only covered neighbors cast a shadow; not the outer board edge.
    if covered_shadow:
        shadow = mix(tone, edge, .30)
        if neighbors.get('top_covered', False):
            rect(canvas, x, y, s, .07*s, shadow)
        if neighbors.get('left_covered', False):
            rect(canvas, x, y, .055*s, s, shadow)


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None,
                 rows=1, columns=1, covered_shadow=True, lighting_style='banded',
                 highlight_multipliers=(1.0, 1.0)):
    if palette is None:
        palette = THEMES[theme]
    light = board_lighting(row, col, rows, columns, lighting_style)
    if opened:
        _opened(canvas, x, y, s, palette, light, neighbors,
                covered_shadow=covered_shadow, highlight=highlight_multipliers[1])
    else:
        _hidden(canvas, x, y, s, palette, light, highlight=highlight_multipliers[0])
