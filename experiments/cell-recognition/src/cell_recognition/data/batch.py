"""Pack variable-size boards into contiguous cell intervals."""

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from itertools import accumulate

import torch
from torch import Tensor

from ..dataset.loader import BoardMetadata
from .board import TorchBoardSample


_CELL_VECTOR_DTYPES = {
    "visible": torch.int64,
    "surface": torch.int64,
    "content": torch.int64,
    "surface_valid": torch.bool,
    "extraction_valid": torch.bool,
    "row_indices": torch.int64,
    "column_indices": torch.int64,
}


@dataclass(frozen=True)
class PackedBoardBatch:
    """Row-major cell tensors, board boundaries, and ordered original metadata."""

    images: Tensor
    visible: Tensor
    surface: Tensor
    content: Tensor
    surface_valid: Tensor
    extraction_valid: Tensor
    board_indices: Tensor
    row_indices: Tensor
    column_indices: Tensor
    board_offsets: Tensor
    board_shapes: Tensor
    metadata: tuple[BoardMetadata, ...]

    @property
    def num_boards(self) -> int:
        return len(self.metadata)

    @property
    def num_cells(self) -> int:
        return self.images.shape[0]

    def board_slice(self, board_index: int) -> slice:
        """Return the packed interval for a zero-based local board index."""
        if not 0 <= board_index < self.num_boards:
            raise IndexError(f"Board index {board_index} out of range for {self.num_boards} boards")
        start, end = self.board_offsets[board_index:board_index + 2].tolist()
        return slice(start, end)

    def reconstruct_board(self, values: Tensor, board_index: int) -> Tensor:
        """Reshape packed per-cell values to (rows, columns, *values.shape[1:])."""
        if values.ndim == 0 or values.shape[0] != self.num_cells:
            raise ValueError(f"Expected values with {self.num_cells} packed cells on the first axis")
        interval = self.board_slice(board_index)
        board = self.metadata[board_index]
        return values[interval].reshape(board.rows, board.columns, *values.shape[1:])

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> "PackedBoardBatch":
        """Move tensor fields to a device while retaining their dtypes and Python metadata."""
        tensors = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                tensors[field.name] = value.to(device=device, non_blocking=non_blocking)
        return replace(self, **tensors)


def _validate_board(board: TorchBoardSample) -> None:
    name = f"{board.metadata.split}/{board.metadata.sample_id}"
    images = board.images
    if images.ndim != 4 or images.shape[1] != 3 or not all(images.shape[2:]):
        raise ValueError(f"{name}: expected images with shape (N, 3, H, W) and positive H and W")
    if images.device.type != "cpu" or images.dtype != torch.float32:
        raise ValueError(f"{name}: images must be CPU float32 tensors")

    rows, columns = board.rows, board.columns
    count = images.shape[0]
    if rows <= 0 or columns <= 0 or count != rows * columns:
        raise ValueError(f"{name}: board dimensions {rows} × {columns} disagree with {count} cell slots")
    for field, dtype in _CELL_VECTOR_DTYPES.items():
        vector = getattr(board, field)
        if vector.shape != (count,):
            raise ValueError(f"{name}: {field} must have shape ({count},), got {tuple(vector.shape)}")
        if vector.device.type != "cpu" or vector.dtype != dtype:
            raise ValueError(f"{name}: {field} must be a CPU {dtype} tensor")

    positions = torch.arange(count, dtype=torch.int64, device="cpu")
    if (not torch.equal(board.row_indices, positions // columns)
            or not torch.equal(board.column_indices, positions % columns)):
        raise ValueError(f"{name}: row_indices and column_indices must enumerate the board in row-major order")


def collate_boards(boards: Sequence[TorchBoardSample]) -> PackedBoardBatch:
    """Collate complete CPU boards in input order with every cell slot retained.

    DataLoader batch size counts boards. The number of packed cells depends
    on their dimensions, including up to 3,600 cells for a single 60 × 60 board.
    """
    if not boards:
        raise ValueError("Cannot collate an empty sequence of boards")
    resolution = boards[0].images.shape[2:]
    for board in boards:
        _validate_board(board)
        if board.images.shape[2:] != resolution:
            raise ValueError("All boards in a packed batch must have the same extraction resolution")

    shapes = [(board.rows, board.columns) for board in boards]
    counts = [rows * columns for rows, columns in shapes]
    packed = {
        field: torch.cat([getattr(board, field) for board in boards], dim=0)
        for field in ("images", *_CELL_VECTOR_DTYPES)
    }
    board_indices = torch.repeat_interleave(
        torch.arange(len(boards), dtype=torch.int64, device="cpu"),
        torch.tensor(counts, dtype=torch.int64, device="cpu"),
        output_size=sum(counts),
    )
    return PackedBoardBatch(
        **packed,
        board_indices=board_indices,
        board_offsets=torch.tensor(list(accumulate(counts, initial=0)), dtype=torch.int64, device="cpu"),
        board_shapes=torch.tensor(shapes, dtype=torch.int64, device="cpu"),
        metadata=tuple(board.metadata for board in boards),
    )
