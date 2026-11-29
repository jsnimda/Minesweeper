"""Flat checkerboard with an optional covered-side boundary."""

from ..drawing import rect, mix


THEMES = {
    'default': (('#aad751', '#a2d149'), ('#e5c29f', '#d7b899')),
    'blue': (('#80b8de', '#76afd5'), ('#e8e0cf', '#ddd4c2')),
    'warm': (('#d6a65d', '#cda055'), ('#ece0c5', '#e2d5b9')),
}


def _alternate(base):
    darker = mix(base, '#000000', .12)
    return darker if darker != base else mix(base, '#ffffff', .12)


def resolve_palette(override):
    covered_alt = override.covered_alt or _alternate(override.covered)
    revealed_alt = override.revealed_alt or _alternate(override.revealed)
    return {
        'covered': [override.covered, covered_alt],
        'revealed': [override.revealed, revealed_alt],
        'boundary': override.boundary or mix(covered_alt, '#000000', .17),
    }


def draw_surface(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None):
    if palette is None:
        hidden, revealed = THEMES[theme]
        colors = revealed if opened else hidden
    else:
        colors = palette['revealed' if opened else 'covered']
    rect(canvas, x, y, s, s, colors[(row + col) % 2])


def draw_boundary(canvas, x, y, s, theme, neighbors, ratio, *, palette=None):
    """Draw a thin strip inside a covered cell beside each opened neighbor."""
    if ratio == 0:
        return
    if palette is None:
        hidden, _ = THEMES[theme]
        shade = mix(hidden[1], '#000000', .17)
    else:
        shade = palette['boundary']
    t = s * ratio
    if neighbors['top']:
        rect(canvas, x, y, s, t, shade)
    if neighbors['bottom']:
        rect(canvas, x, y+s-t, s, t, shade)
    if neighbors['left']:
        rect(canvas, x, y, t, s, shade)
    if neighbors['right']:
        rect(canvas, x+s-t, y, t, s, shade)
