"""Independent local surface and content classification."""

from typing import NamedTuple

from torch import Tensor, nn

from ..labels import CONTENT_CLASSES, SURFACE_CLASSES
from .encoder import CellEncoder


class DualHeadOutput(NamedTuple):
    """Raw per-cell logits, suitable for local or future contextual models."""

    surface_logits: Tensor
    content_logits: Tensor


class DualHeadCellCNN(nn.Module):
    """Apply the shared RGB 32×32 encoder and two linear heads per cell."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CellEncoder()
        self.surface_head = nn.Linear(self.encoder.embedding_dim, len(SURFACE_CLASSES))
        self.content_head = nn.Linear(self.encoder.embedding_dim, len(CONTENT_CLASSES))

    def forward(self, x: Tensor) -> DualHeadOutput:
        embedding = self.encoder(x)
        return DualHeadOutput(self.surface_head(embedding), self.content_head(embedding))
