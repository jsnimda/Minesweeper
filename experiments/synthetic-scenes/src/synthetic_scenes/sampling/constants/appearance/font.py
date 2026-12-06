# Font categories and eligible pools by split; families are selected uniformly.

FONT_CATEGORY_WEIGHTS = {
    "sans_serif": 40,
    "serif": 15,
    "monospace": 15,
    "handwriting": 5,
    "pixel": 20,
    "display": 5,
}

FONT_POOL_ELIGIBILITY = {
    "training": ("shared", "training"),
    "validation": ("validation",),
    "test": ("test",),
}

FONT_BOLD_PROBABILITY = 0.50

FONT_SCALE_RANGE = (0.60, 0.80)

FONT_DISTORTION_PROBABILITY = 0.50

FONT_SX_RANGE = (0.85, 1.15)

FONT_SY_RANGE = (0.90, 1.10)

FONT_DISPLACEMENT_PROBABILITY = 0.50

FONT_DX_RANGE = (-0.05, 0.05)

FONT_DY_RANGE = (-0.05, 0.05)
