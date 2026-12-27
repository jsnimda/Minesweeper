"""CPU native-board batches and device-side cell preparation."""

from dataclasses import dataclass, replace
from itertools import accumulate
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

from ..dataset.loader import BoardSample, InvalidBoardExtraction
from ..extraction import ExtractionMethod
from ..torch_extraction import extract_cells_torch
from .batch import PackedBoardBatch
from .board import TorchBoardDataset, TorchBoardSample


@dataclass(frozen=True)
class NativeBoardSample:
    board: BoardSample
    output_height: int
    output_width: int
    extraction_method: ExtractionMethod = "fractional"
    allow_invalid: bool = False

    @property
    def metadata(self):
        return self.board.metadata


class NativeBoardDataset(TorchBoardDataset):
    """Load validated annotations and original RGB boards on CPU, without extraction."""

    def __getitem__(self, index: int) -> NativeBoardSample:
        board = self.dataset[index]
        height, width = self.resolution_for_metadata(board.metadata)
        return NativeBoardSample(board, height, width, self.extraction_method, self.allow_invalid)


@dataclass(frozen=True)
class NativeBoardBatch:
    """Unpadded original boards plus CPU labels and board metadata."""

    boards: tuple[NativeBoardSample, ...]
    labels: PackedBoardBatch

    @property
    def num_cells(self):
        return self.labels.num_cells

    @property
    def num_boards(self):
        return self.labels.num_boards

    @property
    def metadata(self):
        return self.labels.metadata


def collate_native_boards(boards: Sequence[NativeBoardSample]) -> NativeBoardBatch:
    """Collate CPU metadata and unpadded images; no accelerator operations."""
    if not boards:
        raise ValueError("Cannot collate an empty sequence of boards")
    resolution = (boards[0].output_height, boards[0].output_width)
    if any((b.output_height, b.output_width) != resolution for b in boards):
        raise ValueError("All boards must have the same extraction resolution")
    labels = {name: [] for name in ('visible', 'surface', 'content', 'surface_valid',
                                    'extraction_valid', 'row_indices', 'column_indices')}
    shapes, counts = [], []
    for sample in boards:
        board, m = sample.board, sample.metadata
        rows, columns = m.rows, m.columns
        height, width = board.image.shape[:2]
        vx = (m.x_edges[:-1] >= 0) & (m.x_edges[1:] <= width)
        vy = (m.y_edges[:-1] >= 0) & (m.y_edges[1:] <= height)
        valid = vy[:, None] & vx
        if not sample.allow_invalid and not valid.all():
            raise InvalidBoardExtraction(m, valid.size, int(valid.size - np.count_nonzero(valid)))
        counts.append(rows * columns)
        shapes.append((rows, columns))
        for name in ('visible', 'surface', 'content'):
            labels[name].append(torch.from_numpy(getattr(m, name).reshape(-1)).to(torch.int64))
        labels['surface_valid'].append(torch.from_numpy(m.surface_valid.reshape(-1)))
        labels['extraction_valid'].append(torch.from_numpy(valid.reshape(-1)))
        labels['row_indices'].append(torch.arange(rows, dtype=torch.int64).repeat_interleave(columns))
        labels['column_indices'].append(torch.arange(columns, dtype=torch.int64).repeat(rows))
    packed = {name: torch.cat(parts) for name, parts in labels.items()}
    # Zero-size placeholder carries the cell count; actual images are created on device.
    packed['images'] = torch.empty((sum(counts), 0, 0, 0), dtype=torch.float32)
    packed['board_indices'] = torch.repeat_interleave(torch.arange(len(boards)), torch.tensor(counts), output_size=sum(counts))
    packed['board_offsets'] = torch.tensor(list(accumulate(counts, initial=0)), dtype=torch.int64)
    packed['board_shapes'] = torch.tensor(shapes, dtype=torch.int64)
    packed['metadata'] = tuple(b.metadata for b in boards)
    return NativeBoardBatch(tuple(boards), PackedBoardBatch(**packed))


def single_board_cells(batch: NativeBoardBatch, device=None) -> TorchBoardSample:
    """Expose CPU labels for sampling, or materialize one board for diagnostics."""
    board, = batch.boards
    cells = batch.labels if device is None else prepare_native_batch(batch, device)
    return TorchBoardSample(
        cells.images, cells.visible, cells.surface, cells.content, cells.surface_valid,
        cells.extraction_valid, cells.row_indices, cells.column_indices, board.metadata,
    )


def transfer_native_images(batch: NativeBoardBatch, device: torch.device | str) -> tuple[Tensor, ...]:
    """Copy differently-sized native RGB boards to the target device without padding."""
    return tuple(torch.from_numpy(np.array(b.board.image, copy=True)).to(device) for b in batch.boards)


def extract_native_images(batch: NativeBoardBatch, images: Sequence[Tensor]):
    """Extract every board on its image device; float64 metadata remains on CPU."""
    if len(images) != len(batch.boards):
        raise ValueError("Native image count differs from board count")
    return tuple(extract_cells_torch(image, b.metadata.x_edges, b.metadata.y_edges,
                                     output_height=b.output_height, output_width=b.output_width,
                                     extraction_method=b.extraction_method)
                 for b, image in zip(batch.boards, images, strict=True))


def pack_native_cells(batch: NativeBoardBatch, extractions) -> PackedBoardBatch:
    """Normalize uint8 RGB cells on-device and retain CPU labels and board offsets."""
    if len(extractions) != len(batch.boards):
        raise ValueError("Extraction count differs from board count")
    images = []
    for extracted, board in zip(extractions, batch.boards, strict=True):
        rgb = extracted.images.reshape(-1, board.output_height, board.output_width, 3)
        images.append(rgb.permute(0, 3, 1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format).div_(255))
    return replace(batch.labels, images=torch.cat(images, dim=0))


def prepare_native_batch(batch: NativeBoardBatch, device: torch.device | str) -> PackedBoardBatch:
    """Transfer, extract and pack after DataLoader delivery, on the model device."""
    return pack_native_cells(batch, extract_native_images(batch, transfer_native_images(batch, device)))
