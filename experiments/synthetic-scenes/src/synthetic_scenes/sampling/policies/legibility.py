"""Board-level symbol legibility sampling policy."""
from dataclasses import dataclass

from synthetic_scenes.sampling.constants.legibility import (
    EXTENDED_MIN_FLAG_SIZE, EXTENDED_MIN_MINE_SIZE, SAFE_MIN_FLAG_SIZE, SAFE_MIN_MINE_SIZE,
    EXTENDED_MIN_GLYPH_HEIGHT, SAFE_MIN_GLYPH_HEIGHT,
)


@dataclass(frozen=True)
class LegibilityPolicy:
    min_glyph_height: float | None = EXTENDED_MIN_GLYPH_HEIGHT
    min_flag_size: tuple[int, int] | None = EXTENDED_MIN_FLAG_SIZE
    min_mine_size: tuple[int, int] | None = EXTENDED_MIN_MINE_SIZE

    @classmethod
    def safe(cls, **kwargs):
        return cls(**{"min_glyph_height": SAFE_MIN_GLYPH_HEIGHT,
                      "min_flag_size": SAFE_MIN_FLAG_SIZE, "min_mine_size": SAFE_MIN_MINE_SIZE, **kwargs})

    @classmethod
    def extended(cls, **kwargs):
        return cls(**{"min_glyph_height": EXTENDED_MIN_GLYPH_HEIGHT,
                      "min_flag_size": EXTENDED_MIN_FLAG_SIZE, "min_mine_size": EXTENDED_MIN_MINE_SIZE, **kwargs})

    def __post_init__(self):
        for name in ("min_flag_size", "min_mine_size"):
            size = getattr(self, name)
            if size is None:
                continue
            if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
                    type(value) is not int or value <= 0 for value in size):
                raise ValueError(f"{name} must contain two positive integers")
            object.__setattr__(self, name, tuple(size))
        height = self.min_glyph_height
        if height is not None and (type(height) not in (int, float) or not 0 < height < float("inf")):
            raise ValueError("min_glyph_height must be finite and positive or None")
