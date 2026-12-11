"""Board-level symbol legibility sampling policy."""
from dataclasses import dataclass

from synthetic_scenes.sampling.constants.legibility import SYMBOL_LEGIBILITY_PROBABILITY


@dataclass(frozen=True)
class LegibilityPolicy:
    probability: float = SYMBOL_LEGIBILITY_PROBABILITY

    def __post_init__(self):
        if type(self.probability) not in (int, float) or not 0 <= self.probability <= 1:
            raise ValueError("legibility probability must be a number in [0, 1]")
