# Font categories and eligible pools by split; families are selected uniformly.

FONT_CATEGORY_WEIGHTS = {
    "sans_serif": 30,
    "serif": 15,
    "monospace": 15,
    "handwriting": 10,
    "pixel": 20,
    "display": 10,
}

FONT_POOL_ELIGIBILITY = {
    "training": ("shared", "training"),
    "validation": ("validation",),
    "test": ("test",),
}

FONT_BOLD_PROBABILITY = 0.50

FONT_SCALE_RANGE = (0.60, 0.80)

FONT_DISTORTION_PROBABILITY = 0.50

FONT_SX_RANGE = (0.75, 1.25)

FONT_SY_RANGE = (0.80, 1.20)

FONT_DISPLACEMENT_PROBABILITY = 0.50

FONT_DX_RANGE = (-0.08, 0.08)

FONT_DY_RANGE = (-0.08, 0.08)
