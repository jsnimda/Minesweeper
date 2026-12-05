"""Sample appearance mode, board style, and native theme."""

from synthetic_scenes.sampling import choose
from synthetic_scenes.sampling_next.constants.appearance.style import (
    APPEARANCE_MODE_WEIGHTS,
    BOARD_STYLE_WEIGHTS,
    WINDOWS7_THEME_WEIGHTS,
)


def sample_style(rng):
    """Return independently sampled mode and style with a native theme."""
    mode = choose(rng, APPEARANCE_MODE_WEIGHTS)
    style = choose(rng, BOARD_STYLE_WEIGHTS)
    theme = choose(rng, WINDOWS7_THEME_WEIGHTS) if style == "windows7" else "default"
    return {"mode": mode, "style": style, "theme": theme}
