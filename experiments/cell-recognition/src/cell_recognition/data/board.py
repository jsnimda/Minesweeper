"""Convert lazily loaded board observations to CPU tensors."""

from dataclasses import dataclass
from numbers import Integral
from typing import Literal

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..dataset.loader import BoardDataset, BoardMetadata
from ..dataset.schema import source_input_size
from ..extraction import ExtractionMethod, _check_method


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

    Fixed extraction defaults to 32 × 32 for the original models. Adaptive
    extraction uses the rounded, clamped mean repeat pitch of each board.
    Adaptive defaults to hybrid centered crops, fixed to fractional filtering.
    Both modes retain the original continuous lattice and all board slots.
    """

    def __init__(
        self, dataset: BoardDataset, *, output_height: int | None = None,
        output_width: int | None = None,
        extraction_mode: Literal["fixed", "adaptive"] = "fixed",
        extraction_method: ExtractionMethod | None = None,
        allow_invalid: bool = False,
    ) -> None:
        if extraction_mode not in ("fixed", "adaptive"):
            raise ValueError("extraction_mode must be 'fixed' or 'adaptive'")
        if extraction_mode == "adaptive":
            if output_height is not None or output_width is not None:
                raise ValueError("Adaptive extraction does not accept fixed output dimensions")
        else:
            output_height = 32 if output_height is None else output_height
            output_width = 32 if output_width is None else output_width
            for name, value in (("output_height", output_height), ("output_width", output_width)):
                if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            output_height, output_width = int(output_height), int(output_width)
        if extraction_method is None:
            extraction_method = "hybrid" if extraction_mode == "adaptive" else "fractional"
        _check_method(extraction_method)
        self.allow_invalid = allow_invalid
        self.extraction_method = extraction_method
        self.dataset = dataset
        self.extraction_mode = extraction_mode
        self.output_height = output_height
        self.output_width = output_width

    def __len__(self) -> int:
        return len(self.dataset)

    def resolution_for_metadata(self, metadata: BoardMetadata) -> tuple[int, int]:
        """Return (height, width) from already validated metadata, without image I/O."""
        if self.extraction_mode == "adaptive":
            return source_input_size(metadata.annotation["source"])
        return self.output_height, self.output_width

    def resolution_at(self, index: int) -> tuple[int, int]:
        """Plan extraction for one index without decoding its PNG or extracting cells."""
        return self.resolution_for_metadata(self.dataset.load_metadata(index))

    def __getitem__(self, index: int) -> TorchBoardSample:
        board = self.dataset[index]
        height, width = self.resolution_for_metadata(board.metadata)
        flat = board.extract(output_height=height, output_width=width,
                             extraction_method=self.extraction_method, allow_invalid=self.allow_invalid).flatten()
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
