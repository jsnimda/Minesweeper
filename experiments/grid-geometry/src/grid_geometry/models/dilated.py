"""Residual dilated context for the phase U-Net bottleneck."""

from torch import nn

from .unet import PhaseGridUNet


def validate_dilated_parameters(context_channels, dilations):
    if type(context_channels) is not int or context_channels <= 0:
        raise ValueError("context_channels must be a positive integer")
    if not isinstance(dilations, (list, tuple)) or len(dilations) != 4:
        raise ValueError("dilations must contain four positive integers")
    if any(type(value) is not int or value <= 0 for value in dilations):
        raise ValueError("dilations must contain four positive integers")
    return context_channels, list(dilations)


class DilatedContext(nn.Module):
    def __init__(self, context_channels=40, dilations=(1, 2, 4, 8)):
        super().__init__()
        context_channels, dilations = validate_dilated_parameters(context_channels, dilations)
        self.reduce = nn.Conv2d(128, context_channels, kernel_size=1)
        layers = []
        for dilation in dilations:
            layers.extend((
                nn.Conv2d(context_channels, context_channels, kernel_size=3,
                          dilation=dilation, padding=dilation),
                nn.GELU(),
            ))
        self.convolutions = nn.Sequential(*layers)
        self.expand = nn.Conv2d(context_channels, 128, kernel_size=1)

    def forward(self, x):
        return x + self.expand(self.convolutions(self.reduce(x)))


class PhaseGridUNetDilated(PhaseGridUNet):
    def __init__(self, context_channels=40, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.context = DilatedContext(context_channels, dilations)
