"""Extend a physical grid to its full regular lattice before capture resizing."""
from PIL import Image

from synthetic_scenes.coordinates import transform_board
from .pitch import padded_size, lattice_edges


def pad_grid(image, annotations, *, background):
    """Add at most ceil(gap/2) pixels per side, without resizing cell pixels.

    A one-pixel odd-gap surplus leaves a half-pixel lattice inset on each side.
    The renderer's physical grid box stays distinct from the extraction lattice.
    """
    board, = annotations['boards']
    params = board['style_parameters']
    gap = params['gap']
    pad = (gap + 1) // 2
    size = padded_size(image.size, gap)
    if pad:
        padded = Image.new('RGB', size, background)
        padded.paste(image, (pad, pad))
        image = padded
    full = transform_board(board, dx=pad, dy=pad)
    full['x_edges'] = lattice_edges(board['columns'], params['pitch_x'], gap, 1.)
    full['y_edges'] = lattice_edges(board['rows'], params['pitch_y'], gap, 1.)
    full['grid_origin'] = (full['x_edges'][0], full['y_edges'][0])
    return image, dict(annotations, size=size, boards=[full])
