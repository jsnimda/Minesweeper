"""Canonical cell-relative symbol geometry for style-default and independent designs."""

import math
from contextlib import contextmanager

import skia

from . import defaults
from .drawing import circle, color, flag, font_for, font_text, line, mine, mix, polygon, rounded_rect
from .font_defaults import resolve_font_defaults
from .mine_colors import MINE_DECORATIVE_MIX, shaded_mine_colors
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


def resolve_flag(style, *, fill=None, ink=None, design=None, base=None):
    uses_default_design = design is None
    style_defaults = defaults.FLAG_DEFAULTS.get(style, defaults.FLAG_DEFAULTS["flat"])
    if uses_default_design:
        design = style_defaults["flag_design"]
    if base is None:
        base = style_defaults["flag_base"] if uses_default_design else ("trapezium" if design == "classic" else "none")
    if design == "classic":
        if base not in ("trapezium", "stepped"):
            raise ValueError(f"Invalid Classic flag base: {base}")
        palette = style_defaults if uses_default_design else {
            "flag_fill": "#e02020",
            "flag_ink": "#202020",
        }
    elif design == "google":
        if base != "none":
            raise ValueError("Google flag has an integrated pedestal")
        palette = {"flag_fill": "#f4511e", "flag_ink": "#f4511e"}
    else:
        if design not in ("triangular", "rectangular", "swallowtail", "waving", "google"):
            raise ValueError(f"Unknown flag design: {design}")
        if base not in ("none", "rounded"):
            raise ValueError(f"Invalid modern flag base: {base}")
        palette = style_defaults if uses_default_design else {
            "flag_fill": "#CC2020" if design == "swallowtail" else "#D92525" if design == "waving" else "#C92E36",
            "flag_ink": "#202020",
        }
    fill = fill or palette["flag_fill"]
    ink = fill if design == "google" else ink or palette["flag_ink"]
    return {"design": design, "base": base, "fill": fill, "ink": ink}


def draw_flag(canvas, x, y, size, style, *, fill=None, ink=None, design=None,
              base=None, scale=defaults.FLAG_SCALE, sx=defaults.FLAG_SX, sy=defaults.FLAG_SY, flip=defaults.FLAG_FLIP,
              dx=defaults.FLAG_DX, dy=defaults.FLAG_DY, rotation=defaults.FLAG_ROTATION, pitch=None):
    resolved = resolve_flag(style, fill=fill, ink=ink, design=design, base=base)
    _draw_resolved_flag(canvas, x, y, size, **resolved, scale=scale, sx=sx, sy=sy,
                        flip=flip, dx=dx, dy=dy, rotation=rotation, pitch=pitch)


def _draw_resolved_flag(canvas, x, y, size, *, design, base, fill, ink,
                        scale=defaults.FLAG_SCALE, sx=defaults.FLAG_SX, sy=defaults.FLAG_SY,
                        flip=defaults.FLAG_FLIP, dx=defaults.FLAG_DX, dy=defaults.FLAG_DY,
                        rotation=defaults.FLAG_ROTATION, pitch=None):
    with _transform(canvas, x, y, size, size if pitch is None else pitch,
                    scale, sx, sy, flip, dx, dy, rotation):
        if design == 'classic':
            flag(canvas, 0, 0, size, fill=fill, ink=ink, base=base)
            return
        if design == "google":
            points = ((.32, .13), (.81, .32), (.40, .49), (.40, .72),
                      (.54, .81), (.54, .86), (.18, .86), (.18, .81),
                      (.32, .72))
            polygon(canvas, [(a*size, b*size) for a, b in points], fill)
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
    circle(canvas, x + size/2, y + size/2, .25*size, body or ("#414141" if independent else defaults.MINE_DEFAULTS["google"]["mine_body"]))
    glint = '#777777' if body is None else (mix(body, '#ffffff', MINE_DECORATIVE_MIX) if independent else mix(body, '#ffffff', .25))
    circle(canvas, x + .43*size, y + .42*size, .07*size, glint)


def resolve_mine(style, variant=defaults.MINE_VARIANT, *, body=None, design=None):
    uses_default_design = design is None
    if uses_default_design:
        style_defaults = (defaults.WINDOWS7_FLOWER_MINE_DEFAULTS if style == "windows7" and variant == "flower"
                           else defaults.MINE_DEFAULTS.get(style, defaults.MINE_DEFAULTS["classic"]))
        design = style_defaults["mine_design"]
    if design not in ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb', 'asterisk'):
        raise ValueError(f'Unknown mine design: {design}')
    return {
        "design": design,
        "body": body,
        "uses_default_design": uses_default_design,
        "classic_body": style_defaults["mine_body"] if uses_default_design and design == "classic" else "#202020",
    }


def draw_mine(canvas, x, y, size, style, variant=defaults.MINE_VARIANT, *, body=None, design=None,
              font_family=None, bold=None, font_scale=None,
              font_sx=defaults.FONT_SX, font_sy=defaults.FONT_SY,
              font_dx=defaults.FONT_DX, font_dy=defaults.FONT_DY,
              scale=defaults.MINE_SCALE, sx=defaults.MINE_SX, sy=defaults.MINE_SY, flip=defaults.MINE_FLIP, dx=defaults.MINE_DX, dy=defaults.MINE_DY,
              rotation=defaults.MINE_ROTATION, pitch=None):
    resolved = resolve_mine(style, variant, body=body, design=design)
    if resolved["design"] == "asterisk":
        face = resolve_font_defaults(style, font_family=font_family, bold=bold, font_scale=font_scale)
        resolved["font"] = font_for(face["font_family"], size*face["font_scale"], face["bold"])
        resolved["font_transform"] = (font_sx, font_sy, font_dx, font_dy)
    _draw_resolved_mine(canvas, x, y, size, **resolved, scale=scale, sx=sx, sy=sy,
                        flip=flip, dx=dx, dy=dy, rotation=rotation, pitch=pitch)


def _draw_resolved_mine(canvas, x, y, size, *, design, body, uses_default_design, classic_body,
                        font=None, font_transform=(),
                        scale=defaults.MINE_SCALE, sx=defaults.MINE_SX, sy=defaults.MINE_SY,
                        flip=defaults.MINE_FLIP, dx=defaults.MINE_DX, dy=defaults.MINE_DY,
                        rotation=defaults.MINE_ROTATION, pitch=None):
    if design == "asterisk":
        if not font.unicharToGlyph(ord("*")):
            raise ValueError("Board font lacks an asterisk glyph")
        font_text(canvas, "*", x + size/2, y + size/2, font, body or classic_body, size, *font_transform)
        return
    with _transform(canvas, x, y, size, size if pitch is None else pitch,
                    scale, sx, sy, flip, dx, dy, rotation):
        if design == 'classic':
            mine(canvas, 0, 0, size, fill=body or classic_body)
        elif design == 'circle':
            _google_mine(canvas, 0, 0, size, body, independent=not uses_default_design)
        elif design == 'shaded':
            _metal_mine(canvas, 0, 0, size, body)
        elif design == 'flower':
            draw_flower(canvas, 0, 0, size, body)
        else:
            draw_cartoon_bomb(canvas, 0, 0, size, body)
