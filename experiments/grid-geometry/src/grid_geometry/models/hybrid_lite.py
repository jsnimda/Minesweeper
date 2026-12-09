"""Dilated context with depthwise directional phase and pointwise geometry heads."""

import torch
from torch import nn

from .dilated import DilatedContext
from .directional import validate_directional_kernel_size
from .unet import PhaseGridUNet


class HybridLiteHead(nn.Module):
    def __init__(self, directional_kernel_size=15):
        super().__init__()
        size = validate_directional_kernel_size(directional_kernel_size)

        def phase_branch(kernel):
            return nn.Sequential(
                nn.Conv2d(
                    16,
                    16,
                    kernel_size=kernel,
                    padding=(kernel[0] // 2, kernel[1] // 2),
                    groups=16,
                ),
                nn.GELU(),
                nn.Conv2d(16, 2, kernel_size=1),
            )

        self.x_phase = phase_branch((size, 1))
        self.y_phase = phase_branch((1, size))
        self.geometry = nn.Conv2d(16, 5, kernel_size=1)

    def forward(self, x):
        return torch.cat((
            self.x_phase(x),
            self.y_phase(x),
            self.geometry(x),
        ), dim=1)


class PhaseGridUNetHybridLite(PhaseGridUNet):
    def __init__(self, context_channels=40, dilations=(1, 2, 4, 8), directional_kernel_size=15):
        super().__init__()
        self.context = DilatedContext(context_channels, dilations)
        self.segmentation_head = HybridLiteHead(directional_kernel_size)
