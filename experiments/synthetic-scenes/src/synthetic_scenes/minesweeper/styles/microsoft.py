"""Procedural approximation of Microsoft Minesweeper Modern theme."""
import skia

from ..defaults import (
    MICROSOFT_BOARD_BACKGROUND, MICROSOFT_FLAG_DEFAULT, MICROSOFT_REVEALED_DEFAULT,
    MICROSOFT_THEMES, MICROSOFT_TILE_OUTLINE,
)
from ..drawing import color, mix
from ..microsoft_color import (
    COVERED_RIM_MIX, REVEALED_RIM_MIX, COVERED_EDGE_MIX, REVEALED_EDGE_MIX,
    GAP_MIX, FLAG_TINT_COLOR, FLAG_TINT_MIX, SIDEWALL_MIX,
)

REVEALED_DEFAULT = MICROSOFT_REVEALED_DEFAULT
FLAG_DEFAULT = MICROSOFT_FLAG_DEFAULT

THEMES = MICROSOFT_THEMES


def resolve_palette(override):
    flag = mix(override.covered, FLAG_TINT_COLOR, FLAG_TINT_MIX)
    midpoint = mix(override.covered, override.revealed, .5)
    return {
        'covered_center': override.covered,
        'covered_rim': mix(override.covered, '#000000', COVERED_RIM_MIX),
        'covered_outline': mix(override.covered, '#000000', COVERED_EDGE_MIX),
        'revealed_center': override.revealed,
        'revealed_rim': mix(override.revealed, '#000000', REVEALED_RIM_MIX),
        'revealed_outline': mix(override.revealed, '#000000', REVEALED_EDGE_MIX),
        'flag_center': flag,
        'flag_rim': mix(flag, '#000000', COVERED_RIM_MIX),
        'flag_outline': mix(flag, '#000000', COVERED_EDGE_MIX),
        'gap_background': mix(midpoint, '#000000', GAP_MIX),
    }


def background_color(*, palette=None):
    return color(MICROSOFT_BOARD_BACKGROUND if palette is None else palette['gap_background'])


def _tile(canvas, x, y, s, center, edge, outline, *, draw_outline=True):
    radius = s * .08
    outer = skia.Rect.MakeXYWH(x, y, s, s)
    if draw_outline:
        canvas.drawRoundRect(outer, radius, radius,
                             skia.Paint(Color=color(outline), AntiAlias=True))
    inset = max(.65, s * .035)
    inner = skia.Rect.MakeXYWH(x+inset, y+inset, s-2*inset, s-2*inset)
    paint = skia.Paint(AntiAlias=True)
    paint.setShader(skia.GradientShader.MakeRadial(
        skia.Point(x+s/2, y+s/2), s*.65,
        [color(center), color(center), color(edge)], [0., .42, 1.]))
    canvas.drawRoundRect(inner, max(0.,radius-inset), max(0.,radius-inset), paint)


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None,
                 draw_outline=True):
    if palette is None:
        center, edge = REVEALED_DEFAULT if opened else THEMES[theme]
        outline = MICROSOFT_TILE_OUTLINE
    else:
        role = 'revealed' if opened else 'covered'
        center, edge, outline = (palette[f'{role}_{part}'] for part in ('center', 'rim', 'outline'))
    _tile(canvas,x,y,s,center,edge,outline, draw_outline=draw_outline)


def draw_flag_surface(canvas, x, y, s, *, palette=None, draw_outline=True):
    if palette is None:
        _tile(canvas,x,y,s,*FLAG_DEFAULT, draw_outline=draw_outline)
    else:
        _tile(canvas,x,y,s,palette['flag_center'],palette['flag_rim'],palette['flag_outline'],
              draw_outline=draw_outline)


def draw_elevation_sidewall(canvas, x, y, s, theme, flagged, elevation_ratio, *, palette=None):
    """Paint the exposed lower strip using the tile's darkened rim."""
    if palette is None:
        edge = '#dca82c' if flagged else THEMES[theme][1]
    else:
        role = 'flag' if flagged else 'covered'
        edge = palette[f'{role}_rim']
    radius = s * .08
    inset = max(.65, s * .035)
    # Extend beneath the face so antialiasing cannot expose the board background.
    sidewall_top = y + (s - 2*inset) * (1 - elevation_ratio)
    canvas.save()
    try:
        canvas.clipRect(skia.Rect.MakeXYWH(x, sidewall_top, s, y+s-sidewall_top))
        canvas.drawRoundRect(skia.Rect.MakeXYWH(x, y, s, s), radius, radius,
                             skia.Paint(Color=color(mix(edge, '#000000', SIDEWALL_MIX)), AntiAlias=True))
    finally:
        canvas.restore()


def draw_elevation_outline(canvas, x, y, s, opened, flagged, elevation_ratio, *, palette=None):
    """Outline the visible tile in unscaled coordinates, after surface and content."""
    if palette is None:
        outline = '#59461b' if flagged else MICROSOFT_TILE_OUTLINE
    else:
        role = 'flag' if flagged else 'revealed' if opened else 'covered'
        outline = palette[f'{role}_outline']
    thickness = max(.65, s * .035)
    top = y + (s * elevation_ratio if opened else 0)
    height = s * (1 - elevation_ratio) if opened else s
    half = thickness / 2
    bounds = skia.Rect.MakeXYWH(x+half, top+half, s-thickness, height-thickness)
    radius = max(0., s*.08-half)
    paint = skia.Paint(Color=color(outline), AntiAlias=True,
                       Style=skia.Paint.kStroke_Style, StrokeWidth=thickness)
    canvas.drawRoundRect(bounds, radius, radius, paint)
