"""Built-in conventional digit colors shared by renderers and samplers."""

from . import defaults


def builtin_digit_palette(style: str) -> tuple[str, ...]:
    """Resolve the renderer's built-in number colors; themes share these colors."""
    if style not in ("classic", "windows7", "microsoft", "google", "flat", "rounded"):
        raise ValueError(f"Unknown style: {style}")
    return defaults.STYLE_PALETTES.get(style, defaults.DIGIT_COLORS)
