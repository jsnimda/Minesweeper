"""Candidate surface sampling constants; not sampled yet."""

CLASSIC_BEVEL_VARIATION_PROBABILITY = 0.5
CLASSIC_BEVEL_RATIO_RANGE = (0.06, 0.19)

CLASSIC_BORDER_VARIATION_PROBABILITY = 0.5
CLASSIC_BORDER_RATIO_RANGE = (0.02, 0.09)

CLASSIC_REVEALED_BORDER_WEIGHTS = {
    "top_left": 0.5,
    "bottom_right": 0.5,
}

WINDOWS7_COVERED_SHADOW_PROBABILITY = 0.5

WINDOWS7_LIGHTING_STYLE_WEIGHTS = {
    "linear": 0.4,
    "banded": 0.2,
    "uniform": 0.2,
    "single_band": 0.1,
    "radial": 0.1,
}
