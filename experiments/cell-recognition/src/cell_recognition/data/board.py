"""Convert lazily loaded board observations to CPU tensors."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..dataset.loader import BoardDataset, BoardMetadata


def rgb_cells_to_tensor(images: NDArray[np.uint8]) -> Tensor:
    """Convert uint8 NHWC RGB cells to contiguous CPU float32 NCHW in [0, 1]."""
    if (images.ndim != 4 or images.shape[-1] != 3
            or not all(images.shape[1:3]) or images.dtype != np.uint8):
        raise ValueError("Expected uint8 RGB cell images with shape (N, H, W, 3) and positive H and W")
    # Convert dtype and memory layout into one allocation.
    nchw = np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32)
    return torch.from_numpy(nchw).div_(255)


@dataclass(frozen=True)
class TorchBoardSample:
    """One row-major board with CPU tensors and its original metadata.

    Board dimensions and sample, split, board, and game-state identifiers are
    available through metadata.

    `surface_valid` selects cells with a supervised surface class.
    `extraction_valid` identifies cells with sampled image evidence.
    """

    images: Tensor
    visible: Tensor
    surface: Tensor
    content: Tensor
    surface_valid: Tensor
    extraction_valid: Tensor
    row_indices: Tensor
    column_indices: Tensor
    metadata: BoardMetadata

    @property
    def rows(self) -> int:
        return self.metadata.rows

    @property
    def columns(self) -> int:
        return self.metadata.columns


class TorchBoardDataset(Dataset[TorchBoardSample]):
    """Adapt an existing BoardDataset with one complete board per index.

    Extraction defaults to 32 × 32. The C3.1 models require that resolution.
    """

    def __init__(
        self, dataset: BoardDataset, *, output_height: int = 32, output_width: int = 32,
    ) -> None:
        self.dataset = dataset
        self.output_height = output_height
        self.output_width = output_width

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> TorchBoardSample:
        flat = self.dataset[index].extract(
            output_height=self.output_height, output_width=self.output_width,
        ).flatten()
        return TorchBoardSample(
            images=rgb_cells_to_tensor(flat.images),
            visible=torch.from_numpy(flat.visible).to(torch.int64),
            surface=torch.from_numpy(flat.surface).to(torch.int64),
            content=torch.from_numpy(flat.content).to(torch.int64),
            surface_valid=torch.from_numpy(flat.surface_valid),
            extraction_valid=torch.from_numpy(flat.extraction_valid),
            row_indices=torch.from_numpy(flat.row_indices).to(torch.int64),
            column_indices=torch.from_numpy(flat.column_indices).to(torch.int64),
            metadata=flat.metadata,
        )
