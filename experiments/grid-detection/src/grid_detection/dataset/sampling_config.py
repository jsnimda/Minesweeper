
"""Distributions for synthetic desktop dataset sampling.

Weights are relative; they do not have to sum to 100.
"""

from copy import deepcopy
from synthetic_scenes.sampling.minesweeper.appearance_sampling import resolve_appearance_policy
from synthetic_scenes.sampling import DESKTOP_APPEARANCE, MINE_DENSITY, PROGRESS_POLICY

from .config_identity import POLICY_FIELDS

SAMPLING_CONFIG = {
    "scene_mode": {"desktop": 80, "game": 15, "grid": 5},
    "wallpaper_placement": {"cover": 80, "fit": 15, "repeat": 5},
    # Desktop appearance
    **{key: deepcopy(value) for key, value in DESKTOP_APPEARANCE.items() if key != "visibility"},
    "component_visibility": deepcopy(DESKTOP_APPEARANCE["visibility"]),
    "custom_accent": {
        "modern": {True: 70, False: 30},
        "classic": {True: 10, False: 90},
    },
    # Wallpaper categories
    "wallpaper_type": {"procedural": 20, "artwork": 40, "photographs": 40},

    # Screen resolution
    "resolution": {
        "retro": {
            "weight": 15,
            "options": [
                (800, 600), (1024, 768), (1280, 960),
            ],
        },
        "laptop": {
            "weight": 20,
            "options": [
                (1280, 800), (1440, 900), (1920, 1200),
            ],
        },
        "widescreen": {
            "weight": 35,
            "options": [
                (1280, 720), (1366, 768),
                (1600, 900), (1920, 1080),
            ],
        },
        "high_res": {
            "weight": 20,
            "options": [
                (2560, 1440), (2880, 1800), (3840, 2160), (2560, 1600),
            ],
        },
        "ultrawide": {
            "weight": 5,
            "options": [
                (2560, 1080), (3440, 1440),
            ],
        },
        "portrait": {
            "weight": 5,
            "options": [(1080, 1920)],
        },
    },
    # Scene complexity
    "cleanliness": {
        "minimal": 10,
        "clean": 25,
        "normal": 35,
        "busy": 20,
        "chaotic": 10,
    },
    "extra_window_count": {
        "minimal": {0: 100},
        "clean": {0: 50, 1: 50},
        "normal": {1: 45, 2: 55},
        "busy": {2: 30, 3: 45, 4: 25},
        "chaotic": {4: 40, 5: 40, 6: 20},
    },
    "application": {
        "browser": 22,
        "file_manager": 14,
        "spreadsheet": 12,
        "document_editor": 8,
        "presentation": 7,
        "code_editor": 8,
        "terminal": 7,
        "calculator": 4,
        "settings": 5,
        "sudoku": 5,
        "other_puzzle": 4,
        "media_viewer": 4,
    },

    # Minesweeper
    "game_count": {
        0: 10,
        1: 75,
        2: 12,
        3: 1.5,
        4: 1.5,
    },
    "appearance": resolve_appearance_policy(),
    "game_zoom": {0.5: 5, 0.75: 10, 1.0: 55, 1.25: 15, 1.5: 10, 2.0: 5},
    # Either a mapping for every resolution group, or one flat global scale mapping.
    "display_scale": {
        "retro": {0.75: 15, 1.0: 75, 1.25: 8, 1.5: 2, 1.75: 0, 2.0: 0},
        "laptop": {0.75: 5, 1.0: 50, 1.25: 25, 1.5: 15, 1.75: 3, 2.0: 2},
        "widescreen": {0.75: 5, 1.0: 60, 1.25: 20, 1.5: 10, 1.75: 3, 2.0: 2},
        "high_res": {0.75: 2, 1.0: 18, 1.25: 20, 1.5: 25, 1.75: 15, 2.0: 20},
        "ultrawide": {0.75: 5, 1.0: 40, 1.25: 25, 1.5: 20, 1.75: 5, 2.0: 5},
        "portrait": {0.75: 5, 1.0: 50, 1.25: 25, 1.5: 15, 1.75: 3, 2.0: 2},
    },
    "board_size": {
        "beginner": {"weight": 25, "size": (9, 9), "mines": 10},
        "intermediate": {"weight": 25, "size": (16, 16), "mines": 40},
        "expert": {"weight": 20, "size": (16, 30), "mines": 99},
        "small_custom": {"weight": 5, "rows": (5, 12), "columns": (5, 12)},
        "normal_custom": {"weight": 15, "rows": (8, 30), "columns": (8, 40)},
        "large_custom": {"weight": 7, "rows": (20, 60), "columns": (20, 100)},
        "extreme_custom": {"weight": 3, "rows": (5, 100), "columns": (5, 100)},
    },
    "custom_mine_density": MINE_DENSITY,
    "cell_size": {
        "small": {"weight": 20, "range": (12, 19)},
        "normal": {"weight": 65, "range": (20, 32)},
        "large": {"weight": 13, "range": (33, 48)},
        "extra_large": {"weight": 2, "range": (49, 64)},
    },
    # Limits apply to the rendered game/grid before capture augmentation.
    "standalone_image_budget": {"max_dimension": 4096, "max_pixels": 12_000_000},
    "accent_saturation": (0.35, 0.65),
    "accent_lightness": (0.40, 0.60),
    "capture": {"resize_range": (.65, 1.25), "blur_choices": (0., 0., .25, .5),
                "jpeg_quality_choices": (None, None, 85, 95), "resampling": ("LANCZOS",),
                "brightness_range": (1., 1.), "contrast_range": (1., 1.)},
    **deepcopy(PROGRESS_POLICY),
}
