from ...color.hex import adjust_lightness
from ..defaults import CLASSIC_BEVEL_RATIO, CLASSIC_BORDER_ORIENTATION, CLASSIC_BORDER_RATIO
from ..drawing import rect, polygon

BEVEL_RATIO = CLASSIC_BEVEL_RATIO
BORDER_RATIO = CLASSIC_BORDER_RATIO
THEMES = {
    "default": ("#c6c6c6", "#ffffff", "#808080"),
    "blue": ("#b8c9dc", "#eaf3ff", "#6c829e"),
    "green": ("#b9cdb9", "#edf9ed", "#728b72"),
    "warm": ("#d5c8b2", "#fff5e3", "#95836b"),
}


def resolve_palette(override):
    return {
        "covered_face": override.covered,
        "covered_highlight": adjust_lightness(override.covered, 0.15),
        "covered_edge": adjust_lightness(override.covered, -0.15),
        "revealed_face": override.revealed,
        "revealed_edge": adjust_lightness(override.revealed, -0.06),
    }


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None,
                 bevel_ratio=BEVEL_RATIO, border_ratio=BORDER_RATIO,
                 border_orientation=CLASSIC_BORDER_ORIENTATION):
    if palette is None:
        face, highlight, shadow = THEMES[theme]
    elif opened:
        face, shadow = palette['revealed_face'], palette['revealed_edge']
    else:
        face = palette['covered_face']
        highlight, shadow = palette['covered_highlight'], palette['covered_edge']
    if opened:
        rect(canvas,x,y,s,s,shadow)
        t=s*border_ratio
        if border_orientation == 'top_left':
            rect(canvas,x+t,y+t,s-t,s-t,face)
        else:
            rect(canvas,x,y,s-t,s-t,face)
    else:
        t=s*bevel_ratio
        rect(canvas,x,y,s,s,shadow)
        polygon(canvas,[(x,y),(x+s,y),(x,y+s)],highlight)
        rect(canvas,x+t,y+t,s-2*t,s-2*t,face)
