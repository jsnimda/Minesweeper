"""Board-level symbol legibility sampling policy."""
from dataclasses import dataclass

from synthetic_scenes.sampling.constants.legibility import (
    EXTENDED_MIN_GLYPH_HEIGHT, SAFE_MIN_GLYPH_HEIGHT, SYMBOL_LEGIBILITY_PROBABILITY,
)


@dataclass(frozen=True)
class LegibilityPolicy:
    probability: float = SYMBOL_LEGIBILITY_PROBABILITY

    min_glyph_height: float | None = EXTENDED_MIN_GLYPH_HEIGHT
    glyph_requires_symbol_activation: bool = True

    @classmethod
    def safe(cls, **kwargs):
        return cls(min_glyph_height=SAFE_MIN_GLYPH_HEIGHT, glyph_requires_symbol_activation=False, **kwargs)

    @classmethod
    def extended(cls, **kwargs):
        return cls(min_glyph_height=EXTENDED_MIN_GLYPH_HEIGHT, glyph_requires_symbol_activation=False, **kwargs)

    def __post_init__(self):
        if type(self.probability) not in (int, float) or not 0 <= self.probability <= 1:
            raise ValueError("legibility probability must be a number in [0, 1]")
        height = self.min_glyph_height
        if height is not None and (type(height) not in (int, float) or not 0 < height < float("inf")):
            raise ValueError("min_glyph_height must be finite and positive or None")
        if type(self.glyph_requires_symbol_activation) is not bool:
            raise ValueError("glyph_requires_symbol_activation must be a boolean")

    def minimum_glyph_height(self, symbols_enabled):
        if self.glyph_requires_symbol_activation and not symbols_enabled:
            return None
        return self.min_glyph_height
