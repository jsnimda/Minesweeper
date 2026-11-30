"""Reuse the modern panel with rounded-style grid measurements."""

from ..geometry import cell_gap
from .microsoft import draw, layout as microsoft_layout


def layout(grid_size, cell_size, zoom=1.0):
    return microsoft_layout(
        grid_size, cell_size, zoom, tile_gap=cell_gap("rounded", cell_size),
    )
