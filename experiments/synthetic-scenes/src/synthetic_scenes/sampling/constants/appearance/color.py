# Constrained palette defaults for future Mixed appearance sampling.
# Canonical Default appearance does not use these settings.

COLOR_MODE_WEIGHTS = {
    "light": 80,
    "dark": 20,
}

# Surface lightness by theme.
SURFACE_LIGHTNESS_RANGES = {
    "light": (0.55, 1.00),
    "dark": (0.00, 0.50),
}

# Fraction of the available sRGB chroma at the sampled lightness and hue.
# These are proposal ranges, not hard constraints after RGB quantization.
SURFACE_COLORFULNESS_DISTRIBUTION = {
    "neutral": {"weight": 25, "relative_chroma": (0.0, 0.10)},
    "subtle": {"weight": 25, "relative_chroma": (0.10, 0.35)},
    "colorful": {"weight": 25, "relative_chroma": (0.35, 0.70)},
    "vibrant": {"weight": 25, "relative_chroma": (0.70, 0.95)},
}

# OKLCH hue intervals in degrees wrap through zero when descending.
SAFE_FOREGROUND_RANGES = {
    "digit": {
        "lightness": (0.0, 1.0),
        "chroma": (0.0, 0.35),
        "hue": (0, 360),
    },
    "flag_fill": {
        "lightness": (0.25, 0.85),
        "chroma": (0.08, 0.30),
        "hue": (345, 45),
    },
    "flag_ink": {
        "lightness": (0.0, 1.0),
        "chroma": (0.0, 0.12),
        "hue": (0, 360),
    },
    "mine_body": {
        "lightness": (0.0, 1.0),
        "chroma": (0.0, 0.08),
        "hue": (0, 360),
    },
    "question_mark": {
        "lightness": (0.0, 1.0),
        "chroma": (0.0, 0.15),
        "hue": (0, 360),
    },
    "exploded_fill": {
        "lightness": (0.30, 0.95),
        "chroma": (0.08, 0.30),
        "hue": (350, 75),
    },
    "wrong_flag_cross": {
        "lightness": (0.25, 0.90),
        "chroma": (0.10, 0.30),
        "hue": (350, 40),
    },
    "starting_marker": {
        "lightness": (0.0, 1.0),
        "chroma": (0.10, 0.25),
        "hue": (120, 165),
    },
}

EXTENDED_FOREGROUND_RANGES = {
    "lightness": (0.0, 1.0),
    "chroma": (0.0, 0.25),
    "hue": (0, 360),
}

# Minimum luminance contrast ratios.
MIN_BACKGROUND_SURFACE_CONTRAST = 1.50
MIN_BACKGROUND_REVEALED_CONTRAST = 1.50
MIN_SURFACE_CONTRAST = 1.50
MIN_GEOMETRY_ASSISTED_SURFACE_CONTRAST = 1.20
SAFE_MIN_FOREGROUND_CONTRAST = 3.0
EXTENDED_MIN_FOREGROUND_CONTRAST = 1.5
