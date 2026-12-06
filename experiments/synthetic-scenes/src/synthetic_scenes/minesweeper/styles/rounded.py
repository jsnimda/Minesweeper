"""Solid rounded tiles separated by a physical board-background gap."""

from ..defaults import ROUNDED_RADIUS_RATIO
from ..drawing import color, mix, rounded_rect
from ...color.hex import hex_relative_luminance

CORNER_RADIUS_RATIO = ROUNDED_RADIUS_RATIO
THEMES = {
    "default": ("#8FA5BA", "#F9FAFB", "#DCE2E8"),
}


def resolve_palette(override):
    darker = min((override.covered, override.revealed), key=hex_relative_luminance)
    return {
        "covered": override.covered,
        "revealed": override.revealed,
        "gap_background": mix(darker, "#000000", .25),
    }


def background_color(*, palette=None):
    return color(THEMES["default"][2] if palette is None else palette["gap_background"])


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None,
                 radius_ratio=CORNER_RADIUS_RATIO):
    if palette is None:
        covered, revealed, _ = THEMES[theme]
        face = revealed if opened else covered
    else:
        face = palette["revealed" if opened else "covered"]
    rounded_rect(canvas, x, y, s, s, s * radius_ratio, face)
