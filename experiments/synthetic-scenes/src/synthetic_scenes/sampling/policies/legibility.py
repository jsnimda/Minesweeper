"""Board-level symbol legibility sampling policy."""
from dataclasses import dataclass

from synthetic_scenes.sampling.constants.legibility import (
    EXTENDED_MIN_GLYPH_HEIGHT, SAFE_MIN_GLYPH_HEIGHT, SYMBOL_LEGIBILITY_PROBABILITY,
)


@dataclass(frozen=True)
class LegibilityPolicy:
    probability: float = SYMBOL_LEGIBILITY_PROBABILITY

    glyph_mode: str | None = None

    def __post_init__(self):
        if self.glyph_mode not in (None, "safe", "extended", "off"):
            raise ValueError("glyph_mode must be safe, extended, off or None")
        if type(self.probability) not in (int, float) or not 0 <= self.probability <= 1:
            raise ValueError("legibility probability must be a number in [0, 1]")

    def minimum_glyph_height(self, symbols_enabled):
        if self.glyph_mode == "safe":
            return SAFE_MIN_GLYPH_HEIGHT
        if self.glyph_mode == "extended" or (self.glyph_mode is None and symbols_enabled):
            return EXTENDED_MIN_GLYPH_HEIGHT
        return None
