"""Recognized rectangular lattice geometry in source coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GlobalGeometry:
    x_edges: np.ndarray
    y_edges: np.ndarray
    x_indices: tuple[int, int]
    y_indices: tuple[int, int]

    @property
    def columns(self): return len(self.x_edges) - 1

    @property
    def rows(self): return len(self.y_edges) - 1
