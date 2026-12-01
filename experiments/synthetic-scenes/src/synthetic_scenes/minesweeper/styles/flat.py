"""Minimal square cells with a thin shared grid."""

from ..drawing import mix, rect
from ..color_sampling import relative_luminance

BORDER_RATIO = 0.025
THEMES = {"default": ("#969696", "#E2E2E2", "#777777")}


def resolve_palette(override):
    darker = min((override.covered, override.revealed), key=relative_luminance)
    edge = mix(darker, "#000000", .25)
    return {
        "covered": override.covered,
        "revealed": override.revealed,
        "covered_edge": edge,
        "revealed_edge": edge,
    }


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None,
                 border_ratio=BORDER_RATIO):
    if palette is None:
        covered, revealed, edge = THEMES[theme]
        face = revealed if opened else covered
    else:
        role = "revealed" if opened else "covered"
        face = palette[role]
        edge = palette[f"{role}_edge"]
    # Each tile contributes half a line at each edge, including outer edges.
    half_border = s * border_ratio / 2
    rect(canvas, x, y, s, s, edge)
    rect(canvas, x + half_border, y + half_border,
         s - 2 * half_border, s - 2 * half_border, face)
