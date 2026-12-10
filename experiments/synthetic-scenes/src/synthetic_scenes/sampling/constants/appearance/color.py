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
SURFACE_COLORFULNESS_DISTRIBUTION = {
    "neutral": {"weight": 25, "relative_chroma": (0.0, 0.10)},
    "subtle": {"weight": 35, "relative_chroma": (0.10, 0.35)},
    "colorful": {"weight": 30, "relative_chroma": (0.35, 0.70)},
    "vibrant": {"weight": 10, "relative_chroma": (0.70, 0.95)},
}

# OKLCH lightness and chroma; hue is in degrees.
FOREGROUND_LIGHTNESS_RANGE = (0.00, 1.00)
FOREGROUND_CHROMA_RANGE = (0.00, 0.25)
COLOR_HUE_RANGE = (0.00, 360.00)

# Minimum luminance contrast ratios.
MIN_BACKGROUND_SURFACE_CONTRAST = 1.50
MIN_BACKGROUND_REVEALED_CONTRAST = 1.50
MIN_SURFACE_CONTRAST = 1.50
MIN_GEOMETRY_ASSISTED_SURFACE_CONTRAST = 1.20
MIN_FOREGROUND_CONTRAST = 2.00
CHALLENGING_FOREGROUND_MIN_CONTRAST = 1.50
