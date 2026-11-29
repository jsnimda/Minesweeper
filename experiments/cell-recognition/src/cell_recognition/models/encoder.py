"""Shared local encoder for preprocessed RGB cells."""

from torch import Tensor, nn


class CellEncoder(nn.Module):
    """Map float RGB cells in [0, 1] from (N, 3, 32, 32) to (N, 64).

    Inputs use NCHW layout and retain their original RGB channel order.
    """

    embedding_dim = 64

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.flatten = nn.Flatten(start_dim=1)
        self.projection = nn.Sequential(
            nn.Linear(64 * 4 * 4, self.embedding_dim),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError(f"Expected NCHW RGB input of shape (N, 3, 32, 32), got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError(f"Expected floating-point RGB input, got {x.dtype}")

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.projection(self.flatten(x))
