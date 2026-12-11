"""Optional typography for font-rendered mine counters and timers."""
from dataclasses import dataclass
import math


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


@dataclass(frozen=True)
class NumericFont:
    """A drawing font and its canvas-local typography, not a scaled SkFont."""

    font: object
    family: str
    bold: bool
    sx: float
    sy: float
    min_ink_gap: float

    def ink_bounds(self, character):
        from .legibility import normalized_glyph_bounds

        left, top, right, bottom = normalized_glyph_bounds(self.family, self.bold, character)[0]
        em = self.font.getSize()
        return (left * em * self.sx, top * em * self.sy,
                right * em * self.sx, bottom * em * self.sy)

    def advance(self, character):
        return self.font.measureText(character) * self.sx


def positioned_glyphs(text, font, spacing):
    """Return (origin, advance, positioned tight ink bounds) for each glyph."""
    x = 0.
    previous_right = None
    for character in text:
        left, top, right, bottom = font.ink_bounds(character)
        if previous_right is not None and font.min_ink_gap > 0:
            x += max(0., previous_right + font.min_ink_gap - (x + left))
        advance = font.advance(character)
        ink = (x + left, top, x + right, bottom)
        yield x, advance, ink
        previous_right = ink[2]
        x += advance + spacing


def make_numeric_font(family, size, typography=None, *, max_ink_height=None, min_ink_gap=0.):
    """Return the drawing font/run configuration and extra spacing in pixels.

    Unmodified native drawing keeps its original full-string path. Custom
    typography and opt-in gap correction use unhinted tight outline geometry
    and a canvas transform, with intrinsic glyph advances retained.
    """
    from .drawing import font_for
    from .legibility import normalized_glyph_bounds

    if typography is not None and not isinstance(typography, NumericTypography):
        raise TypeError("Expected NumericTypography")
    if type(min_ink_gap) not in (int, float) or not math.isfinite(min_ink_gap) or min_ink_gap < 0:
        raise ValueError("min_ink_gap must be finite and nonnegative")
    native = typography is None or typography == DEFAULT_NUMERIC_TYPOGRAPHY
    if native and min_ink_gap == 0:
        return font_for(family, size, False), 0.0
    typography = typography or DEFAULT_NUMERIC_TYPOGRAPHY
    family = typography.font_family or family
    bold = typography.font_weight == 700
    em = size * typography.size_scale
    sx, sy = typography.horizontal_scale, typography.vertical_scale
    if not native and max_ink_height is not None:
        # Fit the union of the actual glyph outlines, including ascenders and
        # descenders, rather than small-size raster metric boxes.
        bounds = [normalized_glyph_bounds(family, bold, ch)[0] for ch in "0123456789-:"]
        span = max(b[3] for b in bounds) - min(b[1] for b in bounds)
        em = min(em, max_ink_height / (span * sy))
    font = font_for(family, em, bold)
    return NumericFont(font, family, bold, sx, sy, min_ink_gap), font.getSize() * sx * typography.character_spacing
