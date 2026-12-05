"""Game zoom sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.minesweeper.geometry import validate_zoom
from synthetic_scenes.sampling_next.constants.game_ui import GAME_ZOOM_WEIGHTS
from synthetic_scenes.sampling_next.utils import validate_weights


@dataclass(frozen=True)
class GameUIPolicy:
    game_zoom_weights: dict = field(default_factory=lambda: dict(GAME_ZOOM_WEIGHTS))

    def __post_init__(self):
        weights = dict(self.game_zoom_weights)
        for zoom in weights:
            validate_zoom(zoom)
        validate_weights(weights, set(weights), "game_zoom_weights")
        object.__setattr__(self, "game_zoom_weights", weights)

    def to_dict(self):
        return {"game_zoom_weights": [[key, value] for key, value in self.game_zoom_weights.items()]}

    @classmethod
    def from_dict(cls, data):
        return cls(game_zoom_weights=dict(data["game_zoom_weights"]))
