"""Dataset split names and shared preset counts."""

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
