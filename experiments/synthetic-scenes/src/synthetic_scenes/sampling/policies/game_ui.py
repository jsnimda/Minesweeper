"""Game zoom and independent numeric appearance sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.minesweeper.geometry import validate_zoom
from synthetic_scenes.sampling.constants.game_ui import GAME_ZOOM_WEIGHTS, NUMERIC_MIXED_PROBABILITY
from synthetic_scenes.sampling.utils import validate_weights


@dataclass(frozen=True)
class GameUIPolicy:
    game_zoom_weights: dict = field(default_factory=lambda: dict(GAME_ZOOM_WEIGHTS))

    numeric_mixed_probability: float = NUMERIC_MIXED_PROBABILITY

    def __post_init__(self):
        if type(self.numeric_mixed_probability) not in (int, float) or not 0 <= self.numeric_mixed_probability <= 1:
            raise ValueError("numeric_mixed_probability must be a number in [0, 1]")
        weights = dict(self.game_zoom_weights)
        for zoom in weights:
            validate_zoom(zoom)
        validate_weights(weights, set(weights), "game_zoom_weights")
        object.__setattr__(self, "game_zoom_weights", weights)

    def to_dict(self):
        result = {"game_zoom_weights": [[key, value] for key, value in self.game_zoom_weights.items()]}
        # Missing means disabled, preserving historical saved policy identities.
        if self.numeric_mixed_probability != 0:
            result["numeric_mixed_probability"] = self.numeric_mixed_probability
        return result

    @classmethod
    def from_dict(cls, data):
        return cls(game_zoom_weights=dict(data["game_zoom_weights"]),
                   numeric_mixed_probability=data.get("numeric_mixed_probability", 0.0))
