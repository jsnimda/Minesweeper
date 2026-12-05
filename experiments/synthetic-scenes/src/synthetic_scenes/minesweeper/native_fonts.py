"""Native board typography, independent of dataset split and rendering backend."""

from . import defaults


def resolve_native_font(style, *, font_family=None, bold=None, font_scale=None):
    native = defaults.NATIVE_FONT_DEFAULTS[style]
    return {
        'font_family': native['font_family'] if font_family is None else font_family,
        'bold': native['bold'] if bold is None else bold,
        'font_scale': native['font_scale'] if font_scale is None else font_scale,
    }
