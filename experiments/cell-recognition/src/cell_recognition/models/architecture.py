"""Explicit construction contract for cell-recognition models."""

from dataclasses import dataclass

from .independent import IndependentCellCNN
from .dual_head import DualHeadCellCNN
from .board_context import BoardContextNet
from .adaptive_surface_film import AdaptiveSurfaceFiLMNet
from .adaptive_surface_proto import AdaptiveSurfaceProtoNet
from .adaptive_encoder import AdaptiveCellEncoder

INDEPENDENT_ARCHITECTURE = "independent-cell-cnn-v1"
DUAL_HEAD_ARCHITECTURE = "dual-head-cell-cnn-v1"
BOARD_CONTEXT_ARCHITECTURE = "board-context-net-v1"
ADAPTIVE_SURFACE_FILM_ARCHITECTURE = "adaptive-surface-film-net-v1"
ADAPTIVE_SURFACE_PROTO_ARCHITECTURE = "adaptive-surface-proto-net-v1"
VISIBLE_TAXONOMY = "canonical-visible-v2"


@dataclass(frozen=True)
class ModelSpec:
    architecture: str = INDEPENDENT_ARCHITECTURE
    input_channels: int = 3
    input_height: int | None = None
    input_width: int | None = None
    embedding_dim: int | None = None
    output_taxonomy: str = VISIBLE_TAXONOMY

    def __post_init__(self) -> None:
        if self.architecture not in (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                     BOARD_CONTEXT_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
                                     ADAPTIVE_SURFACE_PROTO_ARCHITECTURE):
            raise ValueError(f"Unknown cell-recognition architecture: {self.architecture!r}")
        adaptive = self.is_adaptive
        defaults = (None, None, AdaptiveCellEncoder.embedding_dim) if adaptive else (32, 32, 64)
        for name, default in zip(("input_height", "input_width", "embedding_dim"), defaults):
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
        dimensions = (self.input_height, self.input_width, self.embedding_dim)
        valid = (type(self.input_channels) is int and self.input_channels == 3
                 and all(type(value) is int for value in dimensions if value is not None)
                 and dimensions == defaults)
        if not valid:
            if adaptive:
                raise ValueError(f"{self.architecture} requires variable RGB input (8–32 px) and a 128-dimensional embedding")
            raise ValueError(f"{self.architecture} requires RGB 32×32 input and a 64-dimensional embedding")
        if self.output_taxonomy != VISIBLE_TAXONOMY:
            raise ValueError(f"{self.architecture} requires the {VISIBLE_TAXONOMY} output taxonomy")

    @property
    def is_adaptive(self) -> bool:
        return self.architecture in (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE)


def create_model(spec: ModelSpec, *, context_aggregation: str = "mean_std") -> IndependentCellCNN | DualHeadCellCNN | BoardContextNet | AdaptiveSurfaceFiLMNet | AdaptiveSurfaceProtoNet:
    """Construct the registered architecture from validated settings."""
    if not isinstance(spec, ModelSpec):
        raise TypeError("Expected a validated ModelSpec")
    if spec.architecture == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
        return AdaptiveSurfaceProtoNet()
    if spec.architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE:
        return AdaptiveSurfaceFiLMNet(context_aggregation=context_aggregation)
    if spec.architecture == BOARD_CONTEXT_ARCHITECTURE:
        return BoardContextNet()
    return DualHeadCellCNN() if spec.architecture == DUAL_HEAD_ARCHITECTURE else IndependentCellCNN()
