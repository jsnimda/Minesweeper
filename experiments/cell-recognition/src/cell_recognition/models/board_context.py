"""Local cell recognition with masked, per-board global context.

Complete packed boards are encoded together. Large-board encoder chunking may
be useful later, but is not part of this model's current execution contract.
"""

import torch
from torch import Tensor, nn

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES
from .dual_head import DualHeadOutput
from .encoder import CellEncoder


def _validate_offsets(board_offsets: Tensor, num_cells: int) -> list[int]:
    if board_offsets.ndim != 1 or board_offsets.dtype != torch.int64 or board_offsets.numel() < 2:
        raise ValueError("Expected int64 board offsets with shape (number of boards + 1,)")
    # Only the small grouping metadata is copied to CPU when supplied on an accelerator.
    offsets = board_offsets.tolist()
    if (offsets[0] != 0 or offsets[-1] != num_cells
            or any(start >= end for start, end in zip(offsets, offsets[1:]))):
        raise ValueError("Board offsets must start at zero, strictly increase, and end at N")
    return offsets


def _validate_grouping(embeddings: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> list[int]:
    if embeddings.ndim != 2 or not embeddings.is_floating_point() or embeddings.shape[1] == 0:
        raise ValueError("Expected floating-point embeddings with shape (N, D), D > 0")
    if extraction_valid.shape != (embeddings.shape[0],) or extraction_valid.dtype != torch.bool:
        raise ValueError("Expected bool extraction-valid mask with shape (N,)")
    return _validate_offsets(board_offsets, embeddings.shape[0])


def _board_statistics(embeddings: Tensor, offsets: list[int], extraction_valid: Tensor) -> Tensor:
    mask = extraction_valid.to(embeddings.device)
    descriptors = []
    for board, (start, end) in enumerate(zip(offsets, offsets[1:])):
        valid = mask[start:end]
        if not valid.any().item():
            raise ValueError(f"Board {board} (packed cells {start}:{end}) has no extraction-valid cells")
        cells = embeddings[start:end][valid]
        mean = cells.mean(dim=0)
        variance = (cells - mean).square().mean(dim=0)
        # Never feed zero into sqrt's backward: select a positive input first,
        # then select an exact zero output. The chosen zero-variance gradient is 0.
        positive = variance > 0
        safe_variance = torch.where(positive, variance, torch.ones_like(variance))
        std = torch.where(positive, safe_variance.sqrt(), torch.zeros_like(variance))
        descriptors.append(torch.cat((mean, std)))
    return torch.stack(descriptors)


def board_statistics(embeddings: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> Tensor:
    """Return (boards, 2*D) masked mean and population std, differentiably.

    Offsets partition contiguous nonempty packed intervals; masks select image
    evidence, not label supervision. Empty-valid boards raise with their index
    and interval. Zero variance has exact zero standard deviation and a finite
    zero derivative. Statistics and gradients stay on the embeddings' device.
    """
    offsets = _validate_grouping(embeddings, board_offsets, extraction_valid)
    return _board_statistics(embeddings, offsets, extraction_valid)


class BoardContextNet(nn.Module):
    """Encode packed RGB cells and fuse each with its own board's context.

    Forward takes float RGB ``images`` shaped (N, 3, 32, 32), the existing
    ``PackedBoardBatch.board_offsets``, and ``extraction_valid``. The latter two
    tensors may remain on CPU while images and model are on an accelerator.
    Invalid slots stay aligned in the output but never contribute to context.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CellEncoder()
        dim = self.encoder.embedding_dim
        self.context_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.surface_head = nn.Linear(2 * dim, len(SURFACE_CLASSES))
        self.content_head = nn.Linear(2 * dim, len(CONTENT_CLASSES))

    def forward(self, images: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> DualHeadOutput:
        return self.classify_embeddings(self.encoder(images), board_offsets, extraction_valid)

    def classify_embeddings(self, local: Tensor, board_offsets: Tensor,
                            extraction_valid: Tensor) -> DualHeadOutput:
        """Classify cached local embeddings using the complete current board."""
        offsets = _validate_grouping(local, board_offsets, extraction_valid)
        context = self.context_projection(_board_statistics(local, offsets, extraction_valid))
        expanded = torch.cat([context[i].expand(end - start, -1)
                              for i, (start, end) in enumerate(zip(offsets, offsets[1:]))], dim=0)
        fused = torch.cat((local, expanded), dim=1)
        return DualHeadOutput(self.surface_head(fused), self.content_head(fused))
