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
        "weight": 40,
        "range": (5, 19),
    },
    "normal": {
        "weight": 35,
        "range": (20, 39),
    },
    "large": {
        "weight": 20,
        "range": (40, 69),
    },
    "extra_large": {
        "weight": 5,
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

MINE_DENSITY_RANGE = (0.10, 0.25)

# Minimum cell width and height after capture, in pixels.
MIN_EFFECTIVE_CELL_SIZE = 8.0

# Logical cell sizes, before display scaling and capture.

CELL_SIZE_DISTRIBUTION = {
    "small": {
        "weight": 20,
        "range": (12, 19),
    },
    "normal": {
        "weight": 65,
        "range": (20, 32),
    },
    "large": {
        "weight": 13,
        "range": (33, 48),
    },
    "extra_large": {
        "weight": 2,
        "range": (49, 64),
    },
}

CELL_SIZE_WEIGHTS_BY_LONGEST_DIMENSION = [
    {"range": (5, 19), "weights": {"small": 20, "normal": 65, "large": 13, "extra_large": 2}},
    {"range": (20, 39), "weights": {"small": 30, "normal": 60, "large": 9, "extra_large": 1}},
    {"range": (40, 69), "weights": {"small": 50, "normal": 45, "large": 4, "extra_large": 1}},
    {"range": (70, 100), "weights": {"small": 70, "normal": 27, "large": 2, "extra_large": 1}},
]
