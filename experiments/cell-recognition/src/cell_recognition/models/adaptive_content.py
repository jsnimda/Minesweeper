"""Independent content recognition for variable-size RGB cells."""

from torch import Tensor, nn

from ..labels import CONTENT_CLASSES
from .adaptive_encoder import AdaptiveCellEncoder


class AdaptiveContentNet(nn.Module):
    """Return raw content logits in CONTENT_CLASSES order for each cell."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = AdaptiveCellEncoder()
        self.content_projection = nn.Sequential(nn.Linear(self.encoder.embedding_dim, 128), nn.ReLU())
        self.content_head = nn.Linear(128, len(CONTENT_CLASSES))

    def forward(self, images: Tensor) -> Tensor:
        return self.content_head(self.content_projection(self.encoder(images)))
