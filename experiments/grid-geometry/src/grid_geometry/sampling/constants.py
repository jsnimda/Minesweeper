"""Defaults for controlled geometry observation sampling."""

NEGATIVE_PROBABILITY = 0.15

BOUNDARY_PROBABILITY = 0.70

SOURCE_MODE_WEIGHTS = {
    "boundary": {
        "desktop": 50,
        "game": 50,
        "grid": 0,
    },
    "interior": {
        "desktop": 20,
        "game": 30,
        "grid": 50,
    },
    "negative": {
        "desktop": 100,
        "game": 0,
        "grid": 0,
    },
}

PITCH_DISTRIBUTION = {
    (6.0, 12.0): 10,
    (12.0, 16.0): 15,
    (16.0, 24.0): 30,
    (24.0, 32.0): 30,
    (32.0, 48.0): 10,
    (48.0, 64.0): 5,
}

BOUNDARY_POSITION_RANGE = (0.15, 0.85)

MIN_INTERIOR_PERIODS = 3.0

MIN_EXTERIOR_PERIODS = 0.5

MIN_FREE_AXIS_FRACTION = 0.15

NEGATIVE_OBJECTIVE_WEIGHTS = {
    "ordinary": 50,
    "hard": 50,
}

HARD_NEGATIVE_APPLICATIONS = ("spreadsheet", "sudoku", "other_puzzle")

HARD_NEGATIVE_MIN_OVERLAP_RATIO = 0.5
