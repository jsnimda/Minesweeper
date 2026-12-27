"""PyTorch data interfaces for complete boards."""

from .batch import PackedBoardBatch, collate_boards
from .board import TorchBoardDataset, TorchBoardSample, rgb_cells_to_tensor
from .comparison import (
    ComparisonSample, PairCategory, SamplingDiagnostics, SurfaceComparisonDataset, SurfacePairSampler,
)
from .native import NativeBoardBatch, NativeBoardDataset, collate_native_boards, prepare_native_batch
from .sampler import CellBudgetBatchSampler, make_board_loader

__all__ = [
    "CellBudgetBatchSampler",
    "ComparisonSample",
    "PairCategory",
    "SamplingDiagnostics",
    "SurfaceComparisonDataset",
    "SurfacePairSampler",
    "NativeBoardBatch",
    "NativeBoardDataset",
    "collate_native_boards",
    "prepare_native_batch",
    "PackedBoardBatch",
    "TorchBoardDataset",
    "TorchBoardSample",
    "collate_boards",
    "make_board_loader",
    "rgb_cells_to_tensor",
]
