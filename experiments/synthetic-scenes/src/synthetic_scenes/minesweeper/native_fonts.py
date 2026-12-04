"""Native board typography, independent of dataset split and rendering backend."""

NATIVE_FONT_DEFAULTS = {
    'classic': {
        'font_family': 'Arimo',
        'bold': True,
        'font_scale': .72,
    },
    'windows7': {
        'font_family': 'Open Sans',
        'bold': False,
        'font_scale': .72,
    },
    'microsoft': {
        'font_family': 'Inter',
        'bold': True,
        'font_scale': .72,
    },
    'google': {
        'font_family': 'Roboto',
        'bold': True,
        'font_scale': .72,
    },
    'flat': {
        'font_family': 'Noto Sans',
        'bold': True,
        'font_scale': .72,
    },
    'rounded': {
        'font_family': 'Nunito',
        'bold': True,
        'font_scale': .72,
    },
}


def resolve_native_font(style, *, font_family=None, bold=None, font_scale=None):
    defaults = NATIVE_FONT_DEFAULTS[style]
    return {
        'font_family': defaults['font_family'] if font_family is None else font_family,
        'bold': defaults['bold'] if bold is None else bold,
        'font_scale': defaults['font_scale'] if font_scale is None else font_scale,
    }
