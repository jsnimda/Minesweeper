"""Dependency-free defaults shared by native renderer entry points."""

# Surface geometry and game-region padding.
REGION_PADDING_SCALE = 1.0
BOUNDARY_RATIO = .08
GOOGLE_BOUNDARY_MODE = "revealed"
CLASSIC_BEVEL_RATIO = .125
CLASSIC_BORDER_RATIO = .0625
CLASSIC_BORDER_ORIENTATION = "top_left"
WINDOWS7_COVERED_SHADOW = True
WINDOWS7_LIGHTING_STYLE = "banded"
MICROSOFT_GAP_RATIO = .09
MICROSOFT_ELEVATION = False
MICROSOFT_ELEVATION_RATIO = .05
FLAT_BORDER_RATIO = .025
ROUNDED_GAP_RATIO = .08
ROUNDED_RADIUS_RATIO = .12

# General appearance and game-region defaults.
STYLE = "classic"
THEME = "default"
CELL_SIZE = 32
ZOOM = 1.0
MINE_VARIANT = "classic"
REGION_BACKGROUND_DEFAULTS = {
    "google": "#4A752C",
    "flat": "#292929",
    "rounded": "#DCE2E8",
}

# Typography and symbol transformations.
FONT_SX = 1.0
FONT_SY = 1.0
FONT_DX = 0.0
FONT_DY = 0.0
SYMBOL_SCALE = 1.0
SYMBOL_SX = 1.0
SYMBOL_SY = 1.0
SYMBOL_FLIP = False
SYMBOL_ROTATION = 0.0
SYMBOL_DX = 0.0
SYMBOL_DY = 0.0

# Flag and mine transforms are independently configurable.
FLAG_SCALE = 1.0
FLAG_SX = 1.0
FLAG_SY = 1.0
FLAG_FLIP = False
FLAG_ROTATION = 0.0
FLAG_DX = 0.0
FLAG_DY = 0.0
MINE_SCALE = 1.0
MINE_SX = 1.0
MINE_SY = 1.0
MINE_FLIP = False
MINE_ROTATION = 0.0
MINE_DX = 0.0
MINE_DY = 0.0

# Native designs and design-specific bases.
NATIVE_FLAG_DESIGNS = {
    "classic": "classic",
    "windows7": "classic",
    "microsoft": "triangular",
    "google": "triangular",
    "flat": "triangular",
    "rounded": "triangular",
}
NATIVE_MINE_DESIGNS = {
    "classic": "classic",
    "windows7": "shaded",
    "microsoft": "classic",
    "google": "circle",
    "flat": "classic",
    "rounded": "classic",
}
CLASSIC_FLAG_BASE = "trapezium"
MODERN_FLAG_BASE = "none"
MICROSOFT_NATIVE_FLAG_BASE = "rounded"

# Native board fonts.
NATIVE_FONT_DEFAULTS = {
    "classic": {
        "font_family": "Arimo",
        "bold": True,
        "font_scale": .72,
    },
    "windows7": {
        "font_family": "Open Sans",
        "bold": False,
        "font_scale": .72,
    },
    "microsoft": {
        "font_family": "Inter",
        "bold": True,
        "font_scale": .72,
    },
    "google": {
        "font_family": "Roboto",
        "bold": True,
        "font_scale": .72,
    },
    "flat": {
        "font_family": "Noto Sans",
        "bold": True,
        "font_scale": .72,
    },
    "rounded": {
        "font_family": "Nunito",
        "bold": True,
        "font_scale": .72,
    },
}

# Native digit palettes.
DIGIT_COLORS = (
    "#0000ff", "#008000", "#ff0000", "#000080",
    "#800000", "#008080", "#000000", "#808080",
)
MICROSOFT_COLORS = (
    "#009db8", "#698323", "#b82759", "#2858a9",
    "#9e352b", "#007e80", "#303030", "#777777",
)
GOOGLE_COLORS = (
    "#1976d2", "#388e3c", "#d32f2f", "#7b1fa2",
    "#ff8f00", "#00838f", "#424242", "#616161",
)
FLAT_COLORS = (
    "#245bb5", "#287d3c", "#c43131", "#59419b",
    "#98461e", "#187b81", "#252525", "#626262",
)
ROUNDED_COLORS = (
    "#4275b8", "#45945c", "#d95555", "#8060ad",
    "#c17c38", "#32949b", "#40566b", "#788898",
)
STYLE_PALETTES = {
    "google": GOOGLE_COLORS,
    "microsoft": MICROSOFT_COLORS,
    "flat": FLAT_COLORS,
    "rounded": ROUNDED_COLORS,
}

# Flag colors.
CLASSIC_FLAG = ("#e02020", "#202020")
GOOGLE_FLAG = ("#ef4136", "#7d2926")
MICROSOFT_FLAG = ("#c82738", "#343b44")
SWALLOWTAIL_FLAG = ("#CC2020", "#202020")
WAVING_FLAG = ("#D92525", "#202020")
INDEPENDENT_FLAG = ("#C92E36", "#202020")

# Game-state colors.
EXPLODED_FILL = "#e45b50"
WRONG_FLAG_CROSS = "#ee2222"

# Mine body colors and conventional references.
CLASSIC_MINE_BODY = "#202020"
MICROSOFT_MINE_BODY = "#49515b"
GOOGLE_MINE_BODY = "#414141"
METAL_MINE_BODY = "#a0a8ae"
SHADED_MINE_REFERENCE_BODY = "#8998a8"
FLOWER_MINE_BODY = "#ffffff"
CARTOON_MINE_BODY = "#222222"
CARTOON_MINE_ACCENT = "#333333"
CONVENTIONAL_MINE_COLORS = (
    CLASSIC_MINE_BODY, MICROSOFT_MINE_BODY, GOOGLE_MINE_BODY, METAL_MINE_BODY,
    FLOWER_MINE_BODY, CARTOON_MINE_BODY, CARTOON_MINE_ACCENT,
)

# Native surface and theme palettes.
CLASSIC_THEMES = {
    "default": ("#c6c6c6", "#ffffff", "#808080"),
    "blue": ("#b8c9dc", "#eaf3ff", "#6c829e"),
    "green": ("#b9cdb9", "#edf9ed", "#728b72"),
    "warm": ("#d5c8b2", "#fff5e3", "#95836b"),
}

FLAT_THEMES = {
    "default": ("#969696", "#E2E2E2", "#777777"),
}

GOOGLE_THEMES = {
    "default": (("#aad751", "#a2d149"), ("#e5c29f", "#d7b899")),
    "blue": (("#80b8de", "#76afd5"), ("#e8e0cf", "#ddd4c2")),
    "warm": (("#d6a65d", "#cda055"), ("#ece0c5", "#e2d5b9")),
}

MICROSOFT_THEMES = {
    "default": ("#8ce4ff", "#379ee7"),
    "blue": ("#a8ddff", "#507dca"),
    "warm": ("#ffe0a0", "#c58a43"),
}

ROUNDED_THEMES = {
    "default": ("#8FA5BA", "#F9FAFB", "#DCE2E8"),
}

WINDOWS7_THEMES = {
    "default": {
        "dark": "#263c9e",
        "light": "#a8e0ff",
        "edge": "#192c66",
        "opened_dark": "#a8b1ce",
        "opened_light": "#e6f5fa",
    },
    "green": {
        "dark": "#31732e",
        "light": "#a4ef94",
        "edge": "#244822",
        "opened_dark": "#a1cda0",
        "opened_light": "#edffeb",
    },
}
WINDOWS7_THEMES["blue"] = WINDOWS7_THEMES["default"]

MICROSOFT_REVEALED_DEFAULT = ("#ffffff", "#aeb4b9")
MICROSOFT_FLAG_DEFAULT = ("#ffe78b", "#dca82c", "#59461b")
MICROSOFT_BOARD_BACKGROUND = "#30363c"
MICROSOFT_TILE_OUTLINE = "#171b20"

# Native game-region background palettes.
CLASSIC_REGION_BACKGROUND = {
    "surface": "#C0C0C0",
    "header": "#BDBDBD",
    "highlight": "#FFFFFF",
    "shadow": "#808080",
}
MICROSOFT_REGION_BACKGROUND = {
    "center": "#424B5C",
    "edge": "#262A35",
}
WINDOWS7_REGION_BACKGROUNDS = {
    "blue": ("#D4DFE6", "#C2CFDB", "#B6C4D4"),
    "green": ("#D9E5D7", "#C8D8C5", "#B8CBB5"),
}
WINDOWS7_REGION_FRAMES = {
    "blue": ("#BAC8D5", "#52677E", "#172C49"),
    "green": ("#C0CEC0", "#607760", "#263D2C"),
}
