"""Native board typography, independent of dataset split and rendering backend."""

from .defaults import (
    NATIVE_FONT_DEFAULTS,
)


def resolve_native_font(style, *, font_family=None, bold=None, font_scale=None):
    defaults = NATIVE_FONT_DEFAULTS[style]
    return {
        'font_family': defaults['font_family'] if font_family is None else font_family,
        'bold': defaults['bold'] if bold is None else bold,
        'font_scale': defaults['font_scale'] if font_scale is None else font_scale,
    }