"""Dependency-free defaults shared by renderer entry points."""

# Surface geometry and game-region padding.
REGION_PADDING_SCALE = 1.0
BOUNDARY_RATIO = .08
GOOGLE_BOUNDARY_MODE = "revealed"
CLASSIC_BEVEL_RATIO = .125
CLASSIC_BORDER_RATIO = .0625
CLASSIC_BORDER_ORIENTATION = "top_left"
WINDOWS7_COVERED_SHADOW = True
WINDOWS7_LIGHTING_STYLE = "banded"
MICROSOFT_GAP_RATIO = .05
MICROSOFT_ELEVATION = True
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

# Style-default board fonts.
FONT_DEFAULTS = {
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
        "font_family": "Carlito",
        "bold": True,
        "font_scale": .72,
    },
    "google": {
        "font_family": "Roboto",
        "bold": True,
        "font_scale": .72,
    },
    "flat": {
        "font_family": "Inter",
        "bold": True,
        "font_scale": .72,
    },
    "rounded": {
        "font_family": "Nunito",
        "bold": True,
        "font_scale": .72,
    },
}

# Style-default digit palettes, in digit order.
DIGIT_PALETTE_DEFAULTS = {
    "classic": ("#0000ff", "#008000", "#ff0000", "#000080", "#800000", "#008080", "#000000", "#808080"),
    "windows7": ("#4356a0", "#24651b", "#b02020", "#000080", "#800000", "#008080", "#000000", "#808080"),
    "microsoft": ("#009db8", "#698323", "#b82759", "#2858a9", "#9e352b", "#007e80", "#303030", "#777777"),
    "google": ("#1976d2", "#388e3c", "#d32f2f", "#7b1fa2", "#ff8f00", "#00838f", "#424242", "#616161"),
    "flat": ("#245bb5", "#287d3c", "#c43131", "#59419b", "#98461e", "#187b81", "#252525", "#626262"),
    "rounded": ("#4275b8", "#45945c", "#d95555", "#8060ad", "#c17c38", "#32949b", "#40566b", "#788898"),
}

# Default flag appearance by style.
FLAG_DEFAULTS = {
    "classic": {
        "flag_design": "classic",
        "flag_base": "trapezium",
        "flag_fill": "#e02020",
        "flag_ink": "#202020",
    },
    "windows7": {
        "flag_design": "classic",
        "flag_base": "trapezium",
        "flag_fill": "#e02020",
        "flag_ink": "#202020",
    },
    "microsoft": {
        "flag_design": "triangular",
        "flag_base": "rounded",
        "flag_fill": "#c82738",
        "flag_ink": "#343b44",
    },
    "google": {
        "flag_design": "triangular",
        "flag_base": "none",
        "flag_fill": "#ef4136",
        "flag_ink": "#7d2926",
    },
    "flat": {
        "flag_design": "triangular",
        "flag_base": "none",
        "flag_fill": "#c82738",
        "flag_ink": "#343b44",
    },
    "rounded": {
        "flag_design": "triangular",
        "flag_base": "none",
        "flag_fill": "#c82738",
        "flag_ink": "#343b44",
    },
}

# Default mine appearance. A shaded body is a gradient, so it has no single default body color.
MINE_DEFAULTS = {
    "classic": {
        "mine_design": "classic",
        "mine_body": "#202020",
    },
    "windows7": {
        "mine_design": "shaded",
        "mine_body": None,
    },
    "microsoft": {
        "mine_design": "classic",
        "mine_body": "#49515b",
    },
    "google": {
        "mine_design": "circle",
        "mine_body": "#414141",
    },
    "flat": {
        "mine_design": "classic",
        "mine_body": "#202020",
    },
    "rounded": {
        "mine_design": "classic",
        "mine_body": "#202020",
    },
}
WINDOWS7_FLOWER_MINE_DEFAULTS = {
    "mine_design": "flower",
    "mine_body": "#ffffff",
}

# Game-state symbol colors.
EXPLODED_FILL = "#e45b50"
WRONG_FLAG_CROSS = "#ee2222"

STARTING_MARKER = "#005420"
STARTING_MARKER_SPAN = 0.46
STARTING_MARKER_THICKNESS = 0.14
WRONG_FLAG_SPAN = 0.60
WRONG_FLAG_THICKNESS = 0.065
