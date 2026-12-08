"""Directional prediction head for phase, occupancy, and boundaries."""

import torch
from torch import nn

from .unet import PhaseGridUNet


def validate_directional_kernel_size(value):
    if type(value) is not int or value <= 0 or value % 2 == 0:
        raise ValueError("directional_kernel_size must be a positive odd integer")
    return value


class DirectionalHead(nn.Module):
    def __init__(self, directional_kernel_size=15):
        super().__init__()
        size = validate_directional_kernel_size(directional_kernel_size)

        def branch(kernel, channels):
            return nn.Sequential(
                nn.Conv2d(16, 16, kernel_size=kernel,
                          padding=(kernel[0] // 2, kernel[1] // 2)),
                nn.GELU(),
                nn.Conv2d(16, channels, kernel_size=1),
            )

        self.x_phase = branch((size, 1), 2)
        self.y_phase = branch((1, size), 2)
        self.occupancy = branch((3, 3), 1)
        self.left_right = branch((size, 3), 2)
        self.top_bottom = branch((3, size), 2)

    def forward(self, x):
        return torch.cat((
            self.x_phase(x),
            self.y_phase(x),
            self.occupancy(x),
            self.left_right(x),
            self.top_bottom(x),
        ), dim=1)


class PhaseGridUNetDirectional(PhaseGridUNet):
    def __init__(self, directional_kernel_size=15):
        super().__init__()
        self.segmentation_head = DirectionalHead(directional_kernel_size)
