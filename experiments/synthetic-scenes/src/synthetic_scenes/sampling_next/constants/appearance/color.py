# Provisional color modes and perturbation.

COLORS_ENABLED = True

COLOR_MODE_WEIGHTS = {
    "default": 30,
    "predefined": 70,
}

COLOR_THEME_WEIGHTS = {
    "light": 80,
    "dark": 20,
}

DIGIT_COLOR_MODE_WEIGHTS = {
    "conventional": 40,
    "monochrome": 30,
    "multicolor": 30,
}

CONVENTIONAL_DIGIT_SOURCE_WEIGHTS = {
    "style_specific": 50,
    "shared": 50,
}

FLAG_COLOR_MODE_WEIGHTS = {
    "conventional": 40,
    "monochrome": 30,
    "two_color": 30,
}

MINE_COLOR_MODE_WEIGHTS = {
    "conventional": 50,
    "custom": 50,
}

QUESTION_MARK_COLOR_MODE_WEIGHTS = {
    "conventional": 50,
    "custom": 50,
}

EXPLODED_COLOR_MODE_WEIGHTS = {
    "conventional": 70,
    "custom": 30,
}

WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS = {
    "conventional": 70,
    "custom": 30,
}

COLOR_PERTURBATION_PROBABILITY = 0.50

COLOR_HUE_OFFSET_RANGE = (-20.00, 20.00)

COLOR_SATURATION_MULTIPLIER_RANGE = (0.80, 1.20)

COLOR_LIGHTNESS_OFFSET_RANGE = (-0.05, 0.05)
