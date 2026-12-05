"""Appearance style sampling policy."""
from dataclasses import dataclass, field

from synthetic_scenes.sampling_next.constants.appearance import style
from synthetic_scenes.sampling_next.utils import validate_weights


@dataclass(frozen=True)
class StylePolicy:
    appearance_mode_weights: dict[str, float] = field(default_factory=lambda: dict(style.APPEARANCE_MODE_WEIGHTS))
    board_style_weights: dict[str, float] = field(default_factory=lambda: dict(style.BOARD_STYLE_WEIGHTS))
    windows7_theme_weights: dict[str, float] = field(default_factory=lambda: dict(style.WINDOWS7_THEME_WEIGHTS))

    def __post_init__(self):
        for name, allowed in (("appearance_mode_weights", style.APPEARANCE_MODE_WEIGHTS),
                              ("board_style_weights", style.BOARD_STYLE_WEIGHTS),
                              ("windows7_theme_weights", style.WINDOWS7_THEME_WEIGHTS)):
            value = getattr(self, name)
            validate_weights(value, set(allowed), name)
            object.__setattr__(self, name, dict(value))
