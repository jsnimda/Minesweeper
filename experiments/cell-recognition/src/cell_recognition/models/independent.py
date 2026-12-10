"""Independent visible-state classification for individual cells."""

from torch import Tensor, nn

from ..labels import VISIBLE_CLASSES
from .encoder import CellEncoder


class IndependentCellCNN(nn.Module):
    """Map float RGB cells in [0, 1] from (N, 3, 32, 32) to raw (N, 16) logits.

    Each row of the output corresponds to one input cell. Logit columns
    follow the canonical order in ``VISIBLE_CLASSES``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.encoder = CellEncoder()
        self.head = nn.Linear(self.encoder.embedding_dim, len(VISIBLE_CLASSES))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.encoder(x))
