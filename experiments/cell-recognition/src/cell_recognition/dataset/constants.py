"""Dataset split names and shared preset counts."""

ATLAS_FORMAT = "safe-content-atlas-v2"
TARGET_APPEARANCES = (
    "plain_hidden", "revealed_empty", "starting_marker", "one", "two", "three", "four",
    "five", "six", "seven", "eight", "flag", "question_mark", "mine", "exploded_mine",
    "wrong_flag", "flag_on_mine",
)

GAMEPLAY_MODE_WEIGHTS = {
    "normal": 50,
    "random": 50,
}

SPLITS = ("train", "val", "test")
PRESETS = {
    "smoke": (40, 12, 12),
    "development": (4000, 500, 500),
    "extended": (20000, 2500, 2500),
    "evaluation_only": (0, 0, 1000),
}
PRESET_SEEDS = {
    "smoke": 42,
    "development": 43,
    "extended": 45,
    "evaluation_only": 44,
}


# Supported renderer styles and game states in saved annotations.
THEMES = {
    "flat": ("default",), "rounded": ("default",),
    "classic": ("default", "blue", "green", "warm"),
    "windows7": ("default", "blue", "green"),
    "microsoft": ("default", "blue", "warm"),
    "google": ("default", "blue", "warm"),
}
STATUSES = ("new", "active", "won", "lost")
