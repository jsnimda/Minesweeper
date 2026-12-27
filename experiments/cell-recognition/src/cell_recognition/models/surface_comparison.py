"""Ordered same-board comparisons returning one semantic surface equality logit per pair."""

import torch
from torch import Tensor, nn

from .adaptive_encoder import AdaptiveCellEncoder, _MPSCompatibleAdaptiveAvgPool2d


def _validate_cells(cells: Tensor, channels: int = 3) -> None:
    if (cells.ndim != 4 or cells.shape[1] != channels or
            not all(AdaptiveCellEncoder.min_input_size <= size <= AdaptiveCellEncoder.max_input_size
                    for size in cells.shape[2:])):
        raise ValueError(f"Expected NCHW with {channels} channels and H and W in [8, 32]")
    if not cells.is_floating_point():
        raise TypeError("Expected floating-point cells or features")


def _pair_encoder() -> nn.Sequential:
    return nn.Sequential(
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    )


def _classifier(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))


class DirectRGBComparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1), nn.ReLU(), _pair_encoder()
        )
        self.classifier = _classifier(64)

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        _validate_cells(first)
        if first.shape != second.shape:
            raise ValueError("Pair batches must have matching shapes")
        _validate_cells(second)
        return self.classifier(self.encoder(torch.cat((first, second), dim=1))).squeeze(1)


class SharedSpatialComparison(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell_encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.pair_encoder = _pair_encoder()
        self.classifier = _classifier(64)

    def encode_cells(self, cells: Tensor) -> Tensor:
        _validate_cells(cells)
        return self.cell_encoder(cells)

    def encode_pairs(self, first: Tensor, second: Tensor) -> Tensor:
        """Fuse two batches of encoded spatial maps into (N, 64) features."""
        _validate_cells(first, 8)
        _validate_cells(second, 8)
        if first.shape != second.shape:
            raise ValueError("Pair batches must have matching shapes")
        return self.pair_encoder(torch.cat((first, second), dim=1))

    def compare_encoded(self, first: Tensor, second: Tensor) -> Tensor:
        return self.classifier(self.encode_pairs(first, second)).squeeze(1)

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        return self.compare_encoded(self.encode_cells(first), self.encode_cells(second))


class BoardConditionedComparison(SharedSpatialComparison):
    def __init__(self):
        super().__init__()
        self.cell_pool = _MPSCompatibleAdaptiveAvgPool2d((2, 2))
        self.board_encoder = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        )
        self.board_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = _classifier(97)

    def encode_board(self, cells: Tensor, rows: int, columns: int,
                     extraction_valid: Tensor) -> Tensor:
        """Encode one row-major board of RGB cells to (1, 32)."""
        _validate_cells(cells)
        if rows <= 0 or columns <= 0 or cells.shape[0] != rows * columns:
            raise ValueError("Expected one cell per position in a positive board shape")
        if extraction_valid.shape != (rows * columns,) or extraction_valid.dtype != torch.bool:
            raise ValueError("Expected a flat boolean extraction_valid mask")
        valid = extraction_valid.to(cells.device)
        if not valid.any():
            raise ValueError("Board has no extraction-valid cells")
        # Exclude invalid pixels even when the placeholder contains NaNs.
        features = self.cell_pool(self.encode_cells(cells[valid])).flatten(1)
        grid = features.new_zeros(rows * columns, 32)
        grid[valid] = features
        grid = grid.T.reshape(1, 32, rows, columns)
        mask = valid.reshape(1, 1, rows, columns)
        # Prevent activations at missing positions from feeding the next convolution.
        for layer in self.board_encoder:
            grid = layer(grid).masked_fill(~mask, 0)
        if valid.all():
            return self.board_pool(grid).flatten(1)
        return grid.sum(dim=(2, 3)) / valid.sum()

    def compare_encoded(self, first: Tensor, second: Tensor,
                        board_features: Tensor | None = None) -> Tensor:
        """Use one shared board vector or one aligned vector per pair."""
        return self.classify_pairs(self.encode_pairs(first, second), board_features)

    def classify_pairs(self, pairs: Tensor, board_features: Tensor | None = None) -> Tensor:
        """Apply the existing head to pooled pair features with optional context."""
        count = pairs.shape[0]
        if board_features is None:
            context = pairs.new_zeros(count, 33)
        else:
            if board_features.shape not in ((1, 32), (count, 32)):
                raise ValueError("Expected board features of shape (1, 32) or (N, 32)")
            context = torch.cat((board_features.expand(count, 32), pairs.new_ones(count, 1)), dim=1)
        return self.classifier(torch.cat((pairs, context), dim=1)).squeeze(1)

    def forward(self, first: Tensor, second: Tensor,
                board_features: Tensor | None = None, *,
                board: tuple[Tensor, int, int, Tensor] | None = None) -> Tensor:
        """Pass encode_board arguments as board, cached features, or neither."""
        if board is not None:
            if board_features is not None:
                raise ValueError("Specify either board or board_features")
            board_features = self.encode_board(*board)
        return self.compare_encoded(self.encode_cells(first), self.encode_cells(second), board_features)
