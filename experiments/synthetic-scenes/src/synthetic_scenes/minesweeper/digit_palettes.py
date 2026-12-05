"""Built-in conventional digit colors shared by renderers and samplers."""

from .defaults import (
    DIGIT_COLORS, MICROSOFT_COLORS, GOOGLE_COLORS, FLAT_COLORS, ROUNDED_COLORS, STYLE_PALETTES,
)


def builtin_digit_palette(style: str) -> tuple[str, ...]:
    """Resolve the renderer's built-in number colors; themes share these colors."""
    if style not in ("classic", "windows7", "microsoft", "google", "flat", "rounded"):
        raise ValueError(f"Unknown style: {style}")
    return STYLE_PALETTES.get(style, DIGIT_COLORS)