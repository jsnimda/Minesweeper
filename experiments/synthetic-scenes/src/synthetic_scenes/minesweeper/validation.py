"""Lightweight validation shared by appearance models and renderer entry points."""

import math

from . import defaults

THEMES = {
    "classic": ("default", "blue", "green", "warm"),
    "windows7": ("default", "blue", "green"),
    "microsoft": ("default", "blue", "warm"),
    "google": ("default", "blue", "warm"),
    "flat": ("default",),
    "rounded": ("default",),
}


_UNSPECIFIED = object()


def validate_style(style, theme=_UNSPECIFIED):
    if not isinstance(style, str) or style not in THEMES:
        raise ValueError(f"Unknown style: {style}")
    if theme is not _UNSPECIFIED and theme not in THEMES[style]:
        raise ValueError(f"Unknown theme {theme!r} for {style}")


def _number(name, value, low, high, *, low_open=False, high_open=False):
    if type(value) not in (int, float):
        raise ValueError(f"Invalid {name}")
    try:
        valid = (
            math.isfinite(value)
            and (value > low if low_open else value >= low)
            and (value < high if high_open else value <= high)
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"Invalid {name}")


def validate_gap_ratios(microsoft_gap_ratio, rounded_gap_ratio):
    _number("microsoft_gap_ratio", microsoft_gap_ratio, 0, 1)
    _number("rounded_gap_ratio", rounded_gap_ratio, 0, 1, low_open=True)


def validate_surface_options(
    *, boundary_ratio, google_boundary_mode, classic_bevel_ratio, classic_border_ratio,
    classic_border_orientation, windows7_covered_shadow, windows7_lighting_style,
    microsoft_gap_ratio, microsoft_elevation, microsoft_elevation_ratio,
    flat_border_ratio, rounded_gap_ratio, rounded_radius_ratio,
):
    _number("boundary_ratio", boundary_ratio, 0, .25)
    _number("classic_bevel_ratio", classic_bevel_ratio, 0, .5, high_open=True)
    _number("classic_border_ratio", classic_border_ratio, 0, 1)
    validate_gap_ratios(microsoft_gap_ratio, rounded_gap_ratio)
    _number("microsoft_elevation_ratio", microsoft_elevation_ratio, 0, .5, high_open=True)
    _number("flat_border_ratio", flat_border_ratio, 0, 1, low_open=True, high_open=True)
    _number("rounded_radius_ratio", rounded_radius_ratio, 0, .5, low_open=True)
    for name, value, allowed in (
        ("google_boundary_mode", google_boundary_mode, ("none", "revealed", "covered")),
        ("classic_border_orientation", classic_border_orientation, ("top_left", "bottom_right")),
        (
            "windows7_lighting_style", windows7_lighting_style,
            ("banded", "linear", "uniform", "single_band", "radial"),
        ),
    ):
        if value not in allowed:
            raise ValueError(f"Invalid {name}")
    if type(windows7_covered_shadow) is not bool or type(microsoft_elevation) is not bool:
        raise ValueError("Surface switches must be boolean")


def validate_digit_palette(palette):
    if palette is None:
        return
    if not isinstance(palette, (list, tuple)) or len(palette) != 8:
        raise ValueError("Expected eight digit colors")
    for color in palette:
        if not isinstance(color, str):
            raise ValueError("digit palette colors must be hexadecimal")
        try:
            channels = bytes.fromhex(color.lstrip("#"))
        except ValueError:
            raise ValueError("digit palette colors must be hexadecimal") from None
        if len(channels) not in (3, 4):
            raise ValueError("digit palette colors must have three or four channels")


def validate_symbol_compatibility(style, flag_design, flag_base, mine_design, mine_variant):
    if flag_design is not None and flag_design not in (
        "classic", "triangular", "rectangular", "swallowtail", "waving", "google",
    ):
        raise ValueError("Unknown flag design")
    design = flag_design or defaults.FLAG_DEFAULTS[style]["flag_design"]
    allowed_bases = ("trapezium", "stepped") if design == "classic" else ("none", "rounded")
    if design == "google":
        allowed_bases = ("none",)
    if flag_base is not None and flag_base not in allowed_bases:
        raise ValueError(f"Invalid base {flag_base!r} for flag design {design!r}")
    if mine_design is not None and mine_design not in ("classic", "circle", "shaded", "flower", "cartoon_bomb", "asterisk"):
        raise ValueError("Unknown mine design")
    if mine_variant not in ("classic", "flower"):
        raise ValueError("Unknown mine variant")
    if mine_variant == "flower" and style != "windows7":
        raise ValueError("Flower variant is only supported by windows7")


def validate_symbols(style, flag_design, flag_base, mine_design, mine_variant, *,
                     flag_transform, mine_transform):
    validate_symbol_compatibility(style, flag_design, flag_base, mine_design, mine_variant)
    for prefix, transform in (("flag", flag_transform), ("mine", mine_transform)):
        for name in ("scale", "sx", "sy", "rotation", "dx", "dy"):
            positive = name in ("scale", "sx", "sy")
            _number(
                f"{prefix}_{name}", transform[name], 0 if positive else -math.inf,
                math.inf, low_open=positive,
            )
        if type(transform["flip"]) is not bool:
            raise ValueError(f"{prefix}_flip must be a boolean")
