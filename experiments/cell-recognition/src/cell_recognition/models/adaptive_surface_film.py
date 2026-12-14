"""Variable-resolution dual-head recognition with surface-only board FiLM."""

import torch
from torch import Tensor, nn

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES
from .adaptive_encoder import AdaptiveCellEncoder
from .board_context import _validate_grouping, _validate_offsets, board_statistics
from .dual_head import DualHeadOutput


class AdaptiveSurfaceFiLMNet(nn.Module):
    """Condition surface features on each complete board's visual statistics.

    Packed cell images share a spatial size per tensor, but board sizes may vary.
    Context uses only extraction-valid evidence; all output slots stay aligned.
    Encoding, context aggregation, and classification are separable for future
    chunked and incremental inference. The network holds no session state.
    """

    def __init__(self, context_aggregation: str = "mean_std") -> None:
        super().__init__()
        if context_aggregation not in ("mean_std", "min_max"):
            raise ValueError("Unknown context aggregation")
        self.context_aggregation = context_aggregation
        self.encoder = AdaptiveCellEncoder()
        dim = self.encoder.embedding_dim
        self.context_projection = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.surface_projection = nn.Sequential(nn.Linear(dim, 64), nn.ReLU())
        self.film = nn.Linear(dim, 2 * 64)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.surface_head = nn.Linear(64, len(SURFACE_CLASSES))
        self.content_projection = nn.Sequential(nn.Linear(dim, 128), nn.ReLU())
        self.content_head = nn.Linear(128, len(CONTENT_CLASSES))

    def encode_cells(self, images: Tensor) -> Tensor:
        """Return independent per-cell embeddings, with no board conditioning."""
        return self.encoder(images)

    def _validate_embeddings(self, embeddings: Tensor) -> None:
        if (embeddings.ndim != 2 or embeddings.shape[1] != self.encoder.embedding_dim
                or not embeddings.is_floating_point()):
            raise ValueError("Expected floating-point cell embeddings with shape (N, 128)")

    def aggregate_context(self, embeddings: Tensor, board_offsets: Tensor,
                          extraction_valid: Tensor) -> Tensor:
        """Return one 128-dimensional context per packed board."""
        self._validate_embeddings(embeddings)
        if self.context_aggregation == "mean_std":
            statistics = board_statistics(embeddings, board_offsets, extraction_valid)
        else:
            offsets = _validate_grouping(embeddings, board_offsets, extraction_valid)
            mask = extraction_valid.to(embeddings.device)
            descriptors = []
            for board, (start, end) in enumerate(zip(offsets, offsets[1:])):
                valid = mask[start:end]
                if not valid.any().item():
                    raise ValueError(f"Board {board} (packed cells {start}:{end}) has no extraction-valid cells")
                cells = embeddings[start:end][valid]
                descriptors.append(torch.cat((cells.amin(dim=0), cells.amax(dim=0))))
            statistics = torch.stack(descriptors)
        return self.context_projection(statistics)

    def encode_content(self, embeddings: Tensor) -> Tensor:
        """Return local 128-dimensional content features before the classifier."""
        self._validate_embeddings(embeddings)
        return self.content_projection(embeddings)

    def classify_content(self, embeddings: Tensor) -> Tensor:
        """Return raw content logits without using board context."""
        return self.content_head(self.encode_content(embeddings))

    def classify_surface(self, embeddings: Tensor, context: Tensor, board_offsets: Tensor) -> Tensor:
        """Apply per-board FiLM to local surface features and return raw logits."""
        self._validate_embeddings(embeddings)
        offsets = _validate_offsets(board_offsets, embeddings.shape[0])
        if context.shape != (len(offsets) - 1, self.encoder.embedding_dim) or not context.is_floating_point():
            raise ValueError("Expected floating-point board context with shape (number of boards, 128)")
        local = self.surface_projection(embeddings)
        delta_gamma, beta = self.film(context).chunk(2, dim=1)
        gamma = 1 + delta_gamma
        modulated = torch.cat([gamma[i] * local[start:end] + beta[i]
                               for i, (start, end) in enumerate(zip(offsets, offsets[1:]))], dim=0)
        return self.surface_head(modulated)

    def classify_surface_local(self, embeddings: Tensor) -> Tensor:
        """Classify surface features directly, without board context or FiLM."""
        self._validate_embeddings(embeddings)
        return self.surface_head(self.surface_projection(embeddings))

    def forward(self, images: Tensor, board_offsets: Tensor, extraction_valid: Tensor) -> DualHeadOutput:
        embeddings = self.encode_cells(images)
        context = self.aggregate_context(embeddings, board_offsets, extraction_valid)
        return DualHeadOutput(self.classify_surface(embeddings, context, board_offsets),
                              self.classify_content(embeddings))
