"""Minesweeper cell state recognition."""

from .extraction import CellExtraction, extract_cells
from .torch_extraction import TensorCellExtraction, extract_cells_torch
from .labels import (
    CONTENT_CLASSES,
    SURFACE_CLASSES,
    SURFACE_IGNORE_INDEX,
    VISIBLE_CLASSES,
    CellTargets,
    encode_cell_targets,
)

__all__ = [
    "CONTENT_CLASSES",
    "SURFACE_CLASSES",
    "SURFACE_IGNORE_INDEX",
    "VISIBLE_CLASSES",
    "CellExtraction",
    "TensorCellExtraction",
    "CellTargets",
    "encode_cell_targets",
    "extract_cells",
    "extract_cells_torch",
]
