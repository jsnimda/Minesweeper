"""Phase U-Net combining dilated context and directional predictions."""

from .dilated import DilatedContext
from .directional import DirectionalHead
from .unet import PhaseGridUNet


class PhaseGridUNetLattice(PhaseGridUNet):
    def __init__(self, context_channels=40, dilations=(1, 2, 4, 8), directional_kernel_size=15):
        super().__init__()
        self.context = DilatedContext(context_channels, dilations)
        self.segmentation_head = DirectionalHead(directional_kernel_size)
