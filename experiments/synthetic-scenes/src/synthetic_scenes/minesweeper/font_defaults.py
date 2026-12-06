"""Style-default board typography, independent of dataset split and rendering backend."""

from . import defaults


def resolve_font_defaults(style, *, font_family=None, bold=None, font_scale=None):
    style_defaults = defaults.FONT_DEFAULTS[style]
    return {
        'font_family': style_defaults['font_family'] if font_family is None else font_family,
        'bold': style_defaults['bold'] if bold is None else bold,
        'font_scale': style_defaults['font_scale'] if font_scale is None else font_scale,
    }
