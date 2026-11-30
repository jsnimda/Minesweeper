"""Flat checkerboard with joined covered/revealed boundaries."""

import skia

from ..drawing import color, rect, mix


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


def boundary_rectangles(opened, row, col, size, ratio):
    """Return local strips and concave join squares inside the selected cell."""
    rows, columns = opened.shape
    selected = bool(opened[row, col])
    width = size * ratio
    if width == 0:
        return []
    def opposite(r, c):
        return 0 <= r < rows and 0 <= c < columns and bool(opened[r, c]) != selected
    pieces = []
    if opposite(row-1, col):
        pieces.append((0, 0, size, width))
    if opposite(row+1, col):
        pieces.append((0, size-width, size, width))
    if opposite(row, col-1):
        pieces.append((0, 0, width, size))
    if opposite(row, col+1):
        pieces.append((size-width, 0, width, size))
    for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        if (opposite(row+dr, col+dc) and
                0 <= row+dr < rows and 0 <= col+dc < columns and
                not opposite(row+dr, col) and not opposite(row, col+dc)):
            x = 0 if dc < 0 else size-width
            y = 0 if dr < 0 else size-width
            pieces.append((x, y, width, width))
    return pieces


def draw_boundary(canvas, x, y, s, theme, opened, row, col, ratio, *, palette=None):
    """Fill the union of boundary pieces, clipped to this cell."""
    pieces = boundary_rectangles(opened, row, col, s, ratio)
    if not pieces:
        return
    if palette is None:
        hidden, _ = THEMES[theme]
        shade = mix(hidden[1], '#000000', .17)
    else:
        shade = palette['boundary']
    path = skia.Path()
    for px, py, width, height in pieces:
        path.addRect(skia.Rect.MakeXYWH(x+px, y+py, width, height))
    canvas.save()
    try:
        canvas.clipRect(skia.Rect.MakeXYWH(x, y, s, s))
        canvas.drawPath(path, skia.Paint(Color=color(shade), AntiAlias=True))
    finally:
        canvas.restore()
