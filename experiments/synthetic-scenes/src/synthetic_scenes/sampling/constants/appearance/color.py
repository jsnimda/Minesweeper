# Constrained palette defaults for future Mixed appearance sampling.
# Canonical Default appearance does not use these settings.

COLOR_MODE_WEIGHTS = {
    "light": 80,
    "dark": 20,
}

# OKLCH lightness and inclusive chroma upper bounds (lower bound is zero).
SURFACE_LIGHTNESS_RANGES = {
    "light": (0.55, 1.00),
    "dark": (0.00, 0.50),
}

LEGACY_SURFACE_COLORFULNESS_DISTRIBUTION = {
    "neutral": {
        "weight": 30,
        "max_chroma": {
            "light": 0.02,
            "dark": 0.02,
        },
    },
    "subtle": {
        "weight": 50,
        "max_chroma": {
            "light": 0.08,
            "dark": 0.06,
        },
    },
    "colorful": {
        "weight": 15,
        "max_chroma": {
            "light": 0.15,
            "dark": 0.12,
        },
    },
    "vibrant": {
        "weight": 5,
        "max_chroma": {
            "light": 0.25,
            "dark": 0.20,
        },
    },
}

# Fraction of the available sRGB chroma at the sampled lightness and hue.
# These are proposal ranges, not hard constraints after RGB quantization.
_RELATIVE_CHROMA_RANGES = {
    "neutral": (0.0, 0.10),
    "subtle": (0.10, 0.35),
    "colorful": (0.35, 0.70),
    "vibrant": (0.70, 0.95),
}

SHARED_SURFACE_COLORFULNESS_DISTRIBUTION = {
    name: {"weight": 25, "relative_chroma": bounds}
    for name, bounds in _RELATIVE_CHROMA_RANGES.items()
}

# Keep the active distribution until the named policies select the shared one.
SURFACE_COLORFULNESS_DISTRIBUTION = {
    "neutral": {"weight": 25, "relative_chroma": _RELATIVE_CHROMA_RANGES["neutral"]},
    "subtle": {"weight": 35, "relative_chroma": _RELATIVE_CHROMA_RANGES["subtle"]},
    "colorful": {"weight": 30, "relative_chroma": _RELATIVE_CHROMA_RANGES["colorful"]},
    "vibrant": {"weight": 10, "relative_chroma": _RELATIVE_CHROMA_RANGES["vibrant"]},
}

# OKLCH lightness and chroma; hue is in degrees.
FOREGROUND_LIGHTNESS_RANGE = (0.00, 1.00)
FOREGROUND_CHROMA_RANGE = (0.00, 0.25)
COLOR_HUE_RANGE = (0.00, 360.00)

# Lightness, chroma and hue in ColorScope order. Descending hue pairs wrap through zero.
EXTENDED_FOREGROUND_RANGES = (FOREGROUND_LIGHTNESS_RANGE, FOREGROUND_CHROMA_RANGE, COLOR_HUE_RANGE)
_NEAR_NEUTRAL_RANGES = (FOREGROUND_LIGHTNESS_RANGE, (0.00, 0.04), COLOR_HUE_RANGE)
_MODERATE_RANGES = (FOREGROUND_LIGHTNESS_RANGE, (0.00, 0.15), COLOR_HUE_RANGE)

SAFE_FOREGROUND_RANGES = {
    "digit": EXTENDED_FOREGROUND_RANGES,
    "flag_fill": ((0.35, 0.75), (0.12, 0.25), (350, 45)),
    "flag_ink": _NEAR_NEUTRAL_RANGES,
    "mine_body": _NEAR_NEUTRAL_RANGES,
    "question_mark": _MODERATE_RANGES,
    "exploded_fill": ((0.45, 0.85), (0.12, 0.25), (350, 75)),
    "wrong_flag_cross": ((0.35, 0.80), (0.12, 0.25), (350, 40)),
    "starting_marker": _MODERATE_RANGES,  # Reserved for future use.
}

# Minimum luminance contrast ratios.
MIN_BACKGROUND_SURFACE_CONTRAST = 1.50
MIN_BACKGROUND_REVEALED_CONTRAST = 1.50
MIN_SURFACE_CONTRAST = 1.50
MIN_GEOMETRY_ASSISTED_SURFACE_CONTRAST = 1.20
SAFE_MIN_FOREGROUND_CONTRAST = 3.00
SAFE_CHALLENGING_FOREGROUND_MIN_CONTRAST = None
EXTENDED_MIN_FOREGROUND_CONTRAST = 2.00
EXTENDED_CHALLENGING_FOREGROUND_MIN_CONTRAST = 1.50

MIN_FOREGROUND_CONTRAST = EXTENDED_MIN_FOREGROUND_CONTRAST
CHALLENGING_FOREGROUND_MIN_CONTRAST = EXTENDED_CHALLENGING_FOREGROUND_MIN_CONTRAST
