"""Cell recognition models."""

from .adaptive_encoder import AdaptiveCellEncoder
from .adaptive_content import AdaptiveContentNet
from .adaptive_surface_film import AdaptiveSurfaceFiLMNet
from .adaptive_surface_proto import AdaptiveSurfaceProtoNet
from .architecture import ModelSpec, create_model
from .encoder import CellEncoder
from .independent import IndependentCellCNN
from .dual_head import DualHeadCellCNN, DualHeadOutput
from .board_context import BoardContextNet, board_statistics

from .surface_comparison import (
    BoardConditionedComparison, DirectRGBComparison, SharedSpatialComparison,
)

__all__ = ["BoardConditionedComparison", "DirectRGBComparison", "SharedSpatialComparison",
           "AdaptiveContentNet",
           "AdaptiveCellEncoder", "AdaptiveSurfaceFiLMNet", "AdaptiveSurfaceProtoNet", "BoardContextNet", "CellEncoder", "DualHeadCellCNN", "DualHeadOutput", "IndependentCellCNN",
           "ModelSpec", "board_statistics", "create_model"]
