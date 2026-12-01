"""Built-in conventional digit colors shared by renderers and samplers."""

DIGIT_COLORS = (
    '#0000ff', '#008000', '#ff0000', '#000080',
    '#800000', '#008080', '#000000', '#808080',
)
MICROSOFT_COLORS = (
    '#009db8', '#698323', '#b82759', '#2858a9',
    '#9e352b', '#007e80', '#303030', '#777777',
)
GOOGLE_COLORS = (
    '#1976d2', '#388e3c', '#d32f2f', '#7b1fa2',
    '#ff8f00', '#00838f', '#424242', '#616161',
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
    'google': GOOGLE_COLORS,
    'microsoft': MICROSOFT_COLORS,
    "flat": FLAT_COLORS,
    "rounded": ROUNDED_COLORS,
}


def builtin_digit_palette(style: str) -> tuple[str, ...]:
    """Resolve the renderer's built-in number colors; themes share these colors."""
    if style not in ("classic", "windows7", "microsoft", "google", "flat", "rounded"):
        raise ValueError(f"Unknown style: {style}")
    return STYLE_PALETTES.get(style, DIGIT_COLORS)
