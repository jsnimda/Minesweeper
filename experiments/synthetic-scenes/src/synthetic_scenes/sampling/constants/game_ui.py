# Game zoom.

# Opt-in while existing detection/geometry baselines remain unchanged.
NUMERIC_MIXED_PROBABILITY = 0.0
NUMERIC_PADDING_RANGE = (0.0, 4.0)
NUMERIC_BORDER_PROBABILITY = 0.5
NUMERIC_LIGHT_BACKGROUND_PROBABILITY = 0.5
NUMERIC_DARK_LIGHTNESS_RANGE = (0.12, 0.35)
NUMERIC_LIGHT_LIGHTNESS_RANGE = (0.78, 0.98)
NUMERIC_GEOMETRY_RANGES = {
    "width_ratio": (0.40, 0.70),
    "thickness_ratio": (0.16, 0.32),
    "gap_ratio": (0.005, 0.025),
    "character_spacing": (0.10, 0.40),
    "slant_degrees": (-5.0, 15.0),
}
NUMERIC_TYPOGRAPHY_RANGES = {
    "size_scale": (0.75, 1.15),
    "horizontal_scale": (0.80, 1.20),
    "vertical_scale": (0.80, 1.20),
    "character_spacing": (0.0, 0.15),
}
NUMERIC_INACTIVE_VISIBILITY_WEIGHTS = {
    (0.0, 0.0): 30,
    (0.05, 0.15): 40,
    (0.15, 0.30): 25,
    (0.30, 0.40): 5,
}

GAME_ZOOM_WEIGHTS = {
    0.5: 5,
    0.75: 10,
    1.0: 55,
    1.25: 15,
    1.5: 10,
    2.0: 5,
}
