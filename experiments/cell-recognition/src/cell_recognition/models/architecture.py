"""Explicit construction contract for cell-recognition models."""

from dataclasses import dataclass

from .independent import IndependentCellCNN
from .dual_head import DualHeadCellCNN
from .board_context import BoardContextNet

INDEPENDENT_ARCHITECTURE = "independent-cell-cnn-v1"
DUAL_HEAD_ARCHITECTURE = "dual-head-cell-cnn-v1"
BOARD_CONTEXT_ARCHITECTURE = "board-context-net-v1"
VISIBLE_TAXONOMY = "canonical-visible-v2"


@dataclass(frozen=True)
class ModelSpec:
    architecture: str = INDEPENDENT_ARCHITECTURE
    input_channels: int = 3
    input_height: int = 32
    input_width: int = 32
    embedding_dim: int = 64
    output_taxonomy: str = VISIBLE_TAXONOMY

    def __post_init__(self) -> None:
        if self.architecture not in (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE):
            raise ValueError(f"Unknown cell-recognition architecture: {self.architecture!r}")
        dimensions = (self.input_channels, self.input_height, self.input_width, self.embedding_dim)
        if any(type(value) is not int for value in dimensions) or dimensions != (3, 32, 32, 64):
            raise ValueError(f"{self.architecture} requires RGB 32×32 input and a 64-dimensional embedding")
        if self.output_taxonomy != VISIBLE_TAXONOMY:
            raise ValueError(f"{self.architecture} requires the {VISIBLE_TAXONOMY} output taxonomy")


def create_model(spec: ModelSpec) -> IndependentCellCNN | DualHeadCellCNN | BoardContextNet:
    """Construct the registered architecture from validated settings."""
    if not isinstance(spec, ModelSpec):
        raise TypeError("Expected a validated ModelSpec")
    if spec.architecture == BOARD_CONTEXT_ARCHITECTURE:
        return BoardContextNet()
    return DualHeadCellCNN() if spec.architecture == DUAL_HEAD_ARCHITECTURE else IndependentCellCNN()
