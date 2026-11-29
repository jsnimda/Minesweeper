"""Experimental phase U-Net with shared axial context at the bottleneck."""
import torch
from torch import nn

from .model import PhaseGridUNet


class AxialAttention(nn.Module):
    """Attention across width or height of a channels-last feature map.

    Bias is indexed by key position minus query position. Displacements beyond
    max_relative_distance share the learned endpoint bias (clipping), so longer
    axes remain supported but their largest distances are not distinguished.
    """
    def __init__(self, axis: str, max_relative_distance: int = 47):
        super().__init__()
        if axis not in ('horizontal', 'vertical'):
            raise ValueError('axis must be horizontal or vertical')
        if type(max_relative_distance) is not int or max_relative_distance < 0:
            raise ValueError('max_relative_distance must be a nonnegative integer')
        self.axis = axis
        self.max_relative_distance = max_relative_distance
        self.qkv = nn.Linear(64, 192)
        self.projection = nn.Linear(64, 64)
        self.relative_bias = nn.Parameter(torch.zeros(4, 2 * max_relative_distance + 1))

    def bias(self, length: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(length, device=device)
        distance = positions[None, :] - positions[:, None]
        index = distance.clamp(-self.max_relative_distance, self.max_relative_distance) + self.max_relative_distance
        return self.relative_bias[:, index]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each independent row/column is one batch element; no spatial loops.
        if self.axis == 'vertical':
            x = x.transpose(1, 2)
        batch, lines, length, channels = x.shape
        qkv = self.qkv(x).reshape(batch * lines, length, 3, 4, 16).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = (q @ k.transpose(-2, -1)) * (16 ** -.5)
        scores = scores + self.bias(length, x.device).unsqueeze(0)
        weights = scores.softmax(dim=-1)
        result = (weights @ v).transpose(1, 2).reshape(batch, lines, length, channels)
        result = self.projection(result)
        return result.transpose(1, 2) if self.axis == 'vertical' else result


class AxialContext(nn.Module):
    """Residual 128-channel bottleneck context via 64-channel axial attention."""
    def __init__(self, max_relative_distance: int = 47):
        super().__init__()
        self.reduce = nn.Conv2d(128, 64, 1)
        self.horizontal_norm = nn.LayerNorm(64)
        self.horizontal = AxialAttention('horizontal', max_relative_distance)
        self.vertical_norm = nn.LayerNorm(64)
        self.vertical = AxialAttention('vertical', max_relative_distance)
        self.ffn_norm = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.expand = nn.Conv2d(64, 128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.reduce(x).permute(0, 2, 3, 1)
        z = z + self.horizontal(self.horizontal_norm(z))
        z = z + self.vertical(self.vertical_norm(z))
        z = z + self.ffn(self.ffn_norm(z))
        return x + self.expand(z.permute(0, 3, 1, 2))


class PhaseGridUNetV2(PhaseGridUNet):
    """V1 encoder and decoder with axial context; returns five raw logits.

    RGB height and width must be positive multiples of eight. Distances beyond
    max_relative_distance bottleneck cells use the endpoint relative bias.
    """
    def __init__(self, max_relative_distance: int = 47):
        super().__init__()
        self.context = AxialContext(max_relative_distance)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[2:]) <= 0 or any(n % 8 for n in x.shape[2:]):
            raise ValueError('expected RGB input with positive spatial dimensions divisible by eight')
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))
        x = self.context(self.bottleneck(self.pool(skip3)))
        x = self.dec1(torch.cat([self.up(x), skip3], dim=1))
        x = self.dec2(torch.cat([self.up(x), skip2], dim=1))
        x = self.dec3(torch.cat([self.up(x), skip1], dim=1))
        return self.segmentation_head(x)
