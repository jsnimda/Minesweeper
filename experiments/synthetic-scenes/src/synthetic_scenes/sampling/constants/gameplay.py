"""Gameplay sampling defaults."""

# Progress and finished status.

PROGRESS_CATEGORY_WEIGHTS = {
    "hidden": 15,
    "very_early": 15,
    "early": 20,
    "mid": 25,
    "late": 15,
    "finished": 10,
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

QUESTION_MARK_PROBABILITY = 0.10
QUESTION_MARK_COUNT_RANGE = (1, 3)
