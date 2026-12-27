# Appearance mode and board style.

SAFE_APPEARANCE_MODE_WEIGHTS = {
    "default": 50,
    "mixed": 50,
}

EXTENDED_APPEARANCE_MODE_WEIGHTS = {
    "default": 15,
    "mixed": 85,
}

APPEARANCE_MODE_WEIGHTS = EXTENDED_APPEARANCE_MODE_WEIGHTS

BOARD_STYLE_WEIGHTS = {
    "classic": 20,
    "windows7": 20,
    "microsoft": 20,
    "google": 20,
    "flat": 10,
    "rounded": 10,
}

# Styles use their default theme, except Windows 7.

WINDOWS7_THEME_WEIGHTS = {
    "blue": 50,
    "green": 50,
}
