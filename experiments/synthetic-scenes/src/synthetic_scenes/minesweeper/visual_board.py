"""Reproducible, independently sampled visual states without an underlying minefield."""

import random
from typing import NamedTuple

import numpy as np

from .board import CellState


class VisualBoard(NamedTuple):
    cells: np.ndarray
    starting_markers: np.ndarray


def generate_visual_board(rows: int, columns: int, *, style: str, seed: int) -> VisualBoard:
    """Sample each canonical visible state independently and uniformly."""
    if type(rows) is not int or type(columns) is not int or rows <= 0 or columns <= 0:
        raise ValueError("Board dimensions must be positive integers")
    if style not in ("classic", "windows7", "microsoft", "google", "flat", "rounded"):
        raise ValueError("Unknown board style")
    rng = random.Random(seed)
    classes = list(CellState) if style == "windows7" else list(CellState)[:-1]
    # A separate draw outcome, represented as a hidden cell plus an annotation.
    marker = len(classes)
    classes.append(marker)
    cells = np.asarray([rng.choice(classes) for _ in range(rows * columns)], dtype=np.int8)
    cells = cells.reshape(rows, columns)
    markers = cells == marker
    cells[markers] = CellState.HIDDEN
    return VisualBoard(cells, markers)
