"""Optional typography for font-rendered mine counters and timers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class NumericTypography:
    """Relative typography shared by both numeric controls in a game region.

    None retains the style's native family or weight. Spacing is in em units;
    proportions are applied relative to the requested font size.
    """

    font_family: str | None = None
    font_weight: int | None = None
    size_scale: float = 1.0
    horizontal_scale: float = 1.0
    vertical_scale: float = 1.0
    character_spacing: float = 0.0

    def __post_init__(self):
        if self.font_family is not None:
            from ..assets.fonts.google import FONT_FAMILIES
            if type(self.font_family) is not str or not any(
                self.font_family in families
                for categories in FONT_FAMILIES.values()
                for families in categories.values()
            ):
                raise ValueError("Expected a family from the local font inventory")
        if self.font_weight is not None and (
            type(self.font_weight) is not int or self.font_weight not in (400, 700)
        ):
            raise ValueError("font_weight must be 400 or 700")
        for name, lower, upper in (
            ("size_scale", 0.75, 1.15),
            ("horizontal_scale", 0.8, 1.2),
            ("vertical_scale", 0.8, 1.2),
            ("character_spacing", 0.0, 0.15),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not lower <= value <= upper:
                raise ValueError(f"{name} must be a number in [{lower}, {upper}]")


DEFAULT_NUMERIC_TYPOGRAPHY = NumericTypography()


def make_numeric_font(family, size, typography=None, *, max_ink_height=None):
    """Return a fresh drawing font and inter-character spacing in pixels.

    For custom typography, reduce the requested size if the numeric glyphs
    would exceed the available control height. Keep aspect and spacing ratios.
    The native path uses exactly the original regular font and size.
    """
    from .drawing import font_for
    if typography is not None and not isinstance(typography, NumericTypography):
        raise TypeError("Expected NumericTypography")
    if typography is None or typography == DEFAULT_NUMERIC_TYPOGRAPHY:
        return font_for(family, size, False), 0.0
    import skia

    em = size * typography.size_scale
    font = font_for(typography.font_family or family, em * typography.vertical_scale,
                    typography.font_weight == 700)
    font.setScaleX(typography.horizontal_scale / typography.vertical_scale)
    if max_ink_height is not None:
        # Hinting may round tiny glyphs up; allow bounded refinement.
        for _ in range(12):
            bounds = skia.Rect()
            font.measureText("0123456789-:", bounds=bounds)
            if bounds.height() <= max_ink_height:
                break
            em *= min(0.9, max_ink_height / bounds.height())
            font.setSize(em * typography.vertical_scale)
        else:
            raise ValueError("Numeric typography cannot fit the control height")
    return font, em * typography.horizontal_scale * typography.character_spacing
