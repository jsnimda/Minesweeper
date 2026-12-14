"""Reproducible, independently sampled visual states without an underlying minefield."""

import random

import numpy as np

from .board import CellState


def generate_visual_board(rows: int, columns: int, *, style: str, seed: int) -> np.ndarray:
    """Sample each canonical visible state independently and uniformly."""
    if type(rows) is not int or type(columns) is not int or rows <= 0 or columns <= 0:
        raise ValueError("Board dimensions must be positive integers")
    if style not in ("classic", "windows7", "microsoft", "google", "flat", "rounded"):
        raise ValueError("Unknown board style")
    rng = random.Random(seed)
    classes = list(CellState) if style == "windows7" else list(CellState)[:-1]
    values = [rng.choice(classes) for _ in range(rows * columns)]
    return np.asarray(values, dtype=np.int8).reshape(rows, columns)
