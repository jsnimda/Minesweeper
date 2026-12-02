FONT_CATEGORY_WEIGHTS = {
    "sans_serif": 0.30,
    "serif": 0.15,
    "monospace": 0.15,
    "handwriting": 0.10,
    "pixel": 0.20,
    "display": 0.10,
}

FONT_POOL_WEIGHTS = {
    "training": {"training": 1.0},
    "validation": {"training": 0.5, "validation": 0.5},
    "test": {"training": 0.5, "test": 0.5},
}

FONT_BOLD_PROBABILITY = 0.5
FONT_SCALE_RANGE = (0.60, 0.80)
FONT_DISTORTION_PROBABILITY = 0.50
FONT_SX_RANGE = (0.75, 1.25)
FONT_SY_RANGE = (0.80, 1.20)
FONT_DISPLACEMENT_PROBABILITY = 0.50
FONT_DX_RANGE = (-0.08, 0.08)
FONT_DY_RANGE = (-0.08, 0.08)
