"""Style and surface defaults used by production appearance sampling."""

BOARD_STYLE_WEIGHTS = {
    "classic": 0.20,
    "windows7": 0.20,
    "microsoft": 0.20,
    "google": 0.20,
    "flat": 0.10,
    "rounded": 0.10,
}

SURFACE_FIELDS_BY_STYLE = {
    "classic": frozenset({"classic_bevel_ratio", "classic_border_ratio", "classic_border_orientation"}),
    "windows7": frozenset({"windows7_covered_shadow", "windows7_lighting_style", "mine_variant"}),
    "microsoft": frozenset({"microsoft_gap_ratio", "microsoft_elevation", "microsoft_elevation_ratio"}),
    "google": frozenset({"google_boundary_mode", "boundary_ratio"}),
    "flat": frozenset({"flat_border_ratio"}),
    "rounded": frozenset({"rounded_gap_ratio", "rounded_radius_ratio"}),
}
SURFACE_FIELDS = frozenset().union(*SURFACE_FIELDS_BY_STYLE.values())

CLASSIC_BEVEL_VARIATION_PROBABILITY = 0.5
CLASSIC_BEVEL_RATIO_RANGE = (0.06, 0.19)

CLASSIC_BORDER_VARIATION_PROBABILITY = 0.5
CLASSIC_BORDER_RATIO_RANGE = (0.02, 0.09)

CLASSIC_REVEALED_BORDER_WEIGHTS = {
    "top_left": 0.5,
    "bottom_right": 0.5,
}

WINDOWS7_COVERED_SHADOW_PROBABILITY = 0.5

WINDOWS7_LIGHTING_STYLE_WEIGHTS = {
    "linear": 0.4,
    "banded": 0.2,
    "uniform": 0.2,
    "single_band": 0.1,
    "radial": 0.1,
}

MICROSOFT_GAP_VARIATION_PROBABILITY = 0.5
MICROSOFT_GAP_RATIO_RANGE = (0.03, 0.20)

MICROSOFT_ELEVATION_PROBABILITY = 0.5
MICROSOFT_ELEVATION_VARIATION_PROBABILITY = 0.5
MICROSOFT_ELEVATION_RATIO_RANGE = (0.025, 0.08)

GOOGLE_BOUNDARY_MODE_WEIGHTS = {
    "revealed": 0.6,
    "covered": 0.2,
    "none": 0.2,
}
GOOGLE_BOUNDARY_VARIATION_PROBABILITY = 0.5
GOOGLE_BOUNDARY_RATIO_RANGE = (0.03, 0.18)

FLAT_BORDER_VARIATION_PROBABILITY = 0.5
FLAT_BORDER_RATIO_RANGE = (0.01, 0.08)

ROUNDED_GAP_VARIATION_PROBABILITY = 0.5
ROUNDED_GAP_RATIO_RANGE = (0.03, 0.20)

ROUNDED_RADIUS_VARIATION_PROBABILITY = 0.5
ROUNDED_RADIUS_RATIO_RANGE = (0.04, 0.25)
