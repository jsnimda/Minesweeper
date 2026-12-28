"""Gameplay sampling defaults."""

# Progress and finished status.

PROGRESS_CATEGORY_WEIGHTS = {
    "hidden": 15,
    "very_early": 15,
    "early": 20,
    "mid": 20,
    "late": 15,
    "finished": 15,
}

PROGRESS_RANGES = {
    "very_early": (0.001, 0.05),
    "early": (0.05, 0.25),
    "mid": (0.25, 0.65),
    "late": (0.65, 0.95),
}

FINISHED_STATUS_WEIGHTS = {
    "won": 40,
    "lost": 60,
}

LOST_PROGRESS_RANGE = (0.05, 0.95)

ELAPSED_SECONDS_RANGE = (1, 999)

STARTING_MARKER_PROBABILITY = 0.50
REMOTE_CLICK_PROBABILITY = 0.10
REMOTE_FLAG_PROBABILITY = 0.10

NO_FLAG_PROBABILITY = 0.20
FLAG_RATE_RANGE = (0.0, 1.0)

WRONG_FLAG_PROBABILITY = 0.20
WRONG_FLAG_RATIO_RANGE = (0.05, 0.20)

QUESTION_MARK_PROBABILITY = 0.20
QUESTION_MARK_RATIO_RANGE = (0.05, 0.20)
