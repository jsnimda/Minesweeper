"""Board sampling defaults."""

# Board count and dimensions. Sizes are rows by columns.

BOARD_COUNT_WEIGHTS = {
    0: 10,
    1: 60,
    2: 20,
    3: 5,
    4: 5,
}

MIN_BOARD_DIMENSION = 5

MAX_BOARD_DIMENSION_BY_COUNT = {
    1: 100,
    2: 60,
    3: 40,
    4: 30,
}

BOARD_SIZE_WEIGHTS = {
    "beginner": 5,
    "intermediate": 5,
    "expert": 5,
    "variable": 85,
}

BOARD_DIMENSION_DISTRIBUTION = {
    "small": {
        "weight": 35,
        "range": (5, 19),
    },
    "normal": {
        "weight": 35,
        "range": (20, 39),
    },
    "large": {
        "weight": 15,
        "range": (40, 69),
    },
    "extra_large": {
        "weight": 15,
        "range": (70, 100),
    },
}

STANDARD_BOARD_SIZES = {
    "beginner": (9, 9),
    "intermediate": (16, 16),
    "expert": (16, 30),
}

STANDARD_BOARD_MINE_COUNTS = {
    "beginner": 10,
    "intermediate": 40,
    "expert": 99,
}

ASPECT_RATIO_WEIGHTS = {
    (1.0, 1.2): 30,
    (1.2, 2.0): 45,
    (2.0, 3.0): 20,
    (3.0, 5.0): 5,
}

PORTRAIT_PROBABILITY = 0.50

MINE_DENSITY_RANGE = (0.05, 0.25)

# Minimum cell width and height after capture, in pixels.
MIN_EFFECTIVE_CELL_SIZE = 8.0

MIN_NATIVE_CELL_SIZE = 10
SAFE_MIN_TARGET_PITCH = 10
EXTENDED_MIN_TARGET_PITCH = 8
NATIVE_CELL_SIZE_DISTRIBUTION = {
    (10, 12): 10,
    (12, 16): 10,
    (16, 24): 10,
    (24, 32): 10,
    (32, 48): 10,
    (48, 64): 10,
}

TARGET_PITCH_DISTRIBUTION = {
    (8, 10): 10,
    (10, 12): 10,
    (12, 16): 10,
    (16, 24): 10,
    (24, 32): 10,
    (32, 48): 10,
    (48, 64): 10,
}

# Maximum native cell size and target pitch (px)
# by longest board dimension category.
RESOLUTION_CAPS = {
    "small": 64,
    "normal": 48,
    "large": 32,
    "extra_large": 24,
}
