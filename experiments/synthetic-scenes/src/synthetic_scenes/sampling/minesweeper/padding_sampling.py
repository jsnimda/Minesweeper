"""Sample game-region outer padding independently of other appearance settings."""

from random import Random

from .color_sampling import _weighted_choice
from synthetic_scenes.minesweeper.geometry import REGION_PADDING_SCALE_RANGE
from .surface_sampling import BOARD_STYLE_WEIGHTS


PADDING_MODE_WEIGHTS = {"default": 0.50, "custom": 0.50}
PADDING_SCALE_RANGE = REGION_PADDING_SCALE_RANGE
_PADDING_ENABLED_STYLES = frozenset(("classic", "windows7", "microsoft", "rounded"))


def sample_region_padding_scale(style: str, rng: Random, *, mode_weights=None, scale_range=None) -> float:
    """Select the default scale or one continuous custom scale for the style."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown style: {style}")
    if style not in _PADDING_ENABLED_STYLES:
        return 1.0
    weights = PADDING_MODE_WEIGHTS if mode_weights is None else mode_weights
    if _weighted_choice(rng, weights) == "default":
        return 1.0
    return rng.uniform(*(PADDING_SCALE_RANGE if scale_range is None else scale_range))
