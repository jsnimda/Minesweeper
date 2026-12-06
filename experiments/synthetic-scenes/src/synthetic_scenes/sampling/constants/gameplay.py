"""Gameplay sampling defaults."""

# Progress and finished status.

PROGRESS_CATEGORY_WEIGHTS = {
    "hidden": 20,
    "early": 25,
    "mid": 30,
    "late": 20,
    "finished": 5,
}

PROGRESS_RANGES = {
    "early": (0.05, 0.25),
    "mid": (0.25, 0.65),
    "late": (0.65, 0.95),
}

FINISHED_STATUS_WEIGHTS = {
    "won": 40,
    "lost": 60,
}

LOST_PROGRESS_RANGE = (0.20, 0.95)

ELAPSED_SECONDS_RANGE = (1, 999)

# Question marks: the shared sampler has no general-purpose probability or count defaults.
