"""Desktop sampling defaults."""

# Resolution and resolution-dependent display scale.

RESOLUTION_CATEGORY_WEIGHTS = {
    "retro": 15,
    "laptop": 20,
    "widescreen": 35,
    "high_res": 20,
    "ultrawide": 5,
    "portrait": 5,
}

RESOLUTION_OPTIONS = {
    "retro": ((800, 600), (1024, 768), (1280, 960)),
    "laptop": ((1280, 800), (1440, 900), (1920, 1200)),
    "widescreen": ((1280, 720), (1366, 768), (1600, 900), (1920, 1080)),
    "high_res": ((2560, 1440), (2880, 1800), (3840, 2160), (2560, 1600)),
    "ultrawide": ((2560, 1080), (3440, 1440)),
    "portrait": ((1080, 1920),),
}

DISPLAY_SCALE_WEIGHTS_BY_RESOLUTION = {
    "retro": {
        0.75: 15,
        1.0: 75,
        1.25: 8,
        1.5: 2,
        1.75: 0,
        2.0: 0,
    },
    "laptop": {
        0.75: 5,
        1.0: 50,
        1.25: 25,
        1.5: 15,
        1.75: 3,
        2.0: 2,
    },
    "widescreen": {
        0.75: 5,
        1.0: 60,
        1.25: 20,
        1.5: 10,
        1.75: 3,
        2.0: 2,
    },
    "high_res": {
        0.75: 2,
        1.0: 18,
        1.25: 20,
        1.5: 25,
        1.75: 15,
        2.0: 20,
    },
    "ultrawide": {
        0.75: 5,
        1.0: 40,
        1.25: 25,
        1.5: 20,
        1.75: 5,
        2.0: 5,
    },
    "portrait": {
        0.75: 5,
        1.0: 50,
        1.25: 25,
        1.5: 15,
        1.75: 3,
        2.0: 2,
    },
}

# Shell, style, scheme and component visibility.

SHELL_WEIGHTS = {
    "taskbar": 60,
    "dock": 25,
    "top_panel": 15,
}

SHELL_STYLE_WEIGHTS_BY_SHELL = {
    "taskbar": {
        "modern": 75,
        "classic": 25,
    },
    "dock": {
        "modern": 95,
        "classic": 5,
    },
    "top_panel": {
        "modern": 80,
        "classic": 20,
    },
}

COLOR_SCHEME_WEIGHTS_BY_STYLE = {
    "modern": {
        "light": 55,
        "dark": 45,
    },
    "classic": {
        "default": 70,
        "dark": 30,
    },
}

COMPONENT_VISIBILITY_PROBABILITIES = {
    "show_taskbar": 0.90,
    "show_dock": 0.85,
    "show_status_bar": 0.95,
    "show_top_panel": 0.95,
}

DOCK_HEIGHT_WEIGHTS = {
    "small": 10,
    "medium": 25,
    "normal": 45,
    "large": 15,
    "extra_large": 5,
}

DOCK_HEIGHT_RANGES = {
    "small": (32, 47),
    "medium": (48, 63),
    "normal": (64, 80),
    "large": (81, 96),
    "extra_large": (97, 120),
}

# Accent customization conditional on shell style.

CUSTOM_ACCENT_WEIGHTS_BY_STYLE = {
    "modern": {
        True: 70,
        False: 30,
    },
    "classic": {
        True: 10,
        False: 90,
    },
}

ACCENT_SATURATION_RANGE = (0.35, 0.65)

ACCENT_LIGHTNESS_RANGE = (0.40, 0.60)

# Wallpaper and scene complexity.

WALLPAPER_TYPE_WEIGHTS = {
    "procedural": 20,
    "artwork": 40,
    "photographs": 40,
}

WALLPAPER_PLACEMENT_WEIGHTS = {
    "cover": 80,
    "fit": 15,
    "repeat": 5,
}

CLEANLINESS_WEIGHTS = {
    "minimal": 10,
    "clean": 25,
    "normal": 35,
    "busy": 20,
    "chaotic": 10,
}

EXTRA_WINDOW_COUNT_WEIGHTS_BY_CLEANLINESS = {
    "minimal": {
        0: 100,
    },
    "clean": {
        0: 50,
        1: 50,
    },
    "normal": {
        1: 45,
        2: 55,
    },
    "busy": {
        2: 30,
        3: 45,
        4: 25,
    },
    "chaotic": {
        4: 40,
        5: 40,
        6: 20,
    },
}

APPLICATION_TYPE_WEIGHTS = {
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
}
