"""Sample primary game-region backgrounds independently of board appearance."""

from random import Random

from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS, MEDIUM_COLORS
from .color_perturbation import perturb_color
from synthetic_scenes.minesweeper.colors import limit_max_luminance
from .color_sampling import _weighted_choice


BACKGROUND_MODE_WEIGHTS = {"default": 0.50, "custom": 0.50}
BACKGROUND_BRIGHTNESS_WEIGHTS = {
    "classic": {"dark": 0.00, "medium": 0.40, "light": 0.60},
    "windows7": {"dark": 0.00, "medium": 0.30, "light": 0.70},
    "microsoft": {"dark": 0.70, "medium": 0.30, "light": 0.00},
    "google": {"dark": 1.00, "medium": 0.00, "light": 0.00},
    "flat": {"dark": 1.00, "medium": 0.00, "light": 0.00},
    "rounded": {"dark": 0.20, "medium": 0.40, "light": 0.40},
}
BACKGROUND_MAX_LUMINANCE = 0.15
_COLOR_GROUPS = {"dark": DARK_COLORS, "medium": MEDIUM_COLORS, "light": LIGHT_COLORS}


def sample_region_background(style: str, rng: Random, *, mode_weights=None,
                             brightness_weights=None, perturbation=None) -> str | None:
    """Select a built-in background or a primary RGB color for one board style."""
    if style not in BACKGROUND_BRIGHTNESS_WEIGHTS:
        raise ValueError(f"Unknown style: {style}")
    modes = BACKGROUND_MODE_WEIGHTS if mode_weights is None else mode_weights
    if _weighted_choice(rng, modes) == "default":
        return None
    weights = BACKGROUND_BRIGHTNESS_WEIGHTS[style] if brightness_weights is None else brightness_weights
    available = [group for group, weight in weights.items() if weight > 0]
    group = available[0] if len(available) == 1 else _weighted_choice(rng, weights)
    selected = rng.choice(_COLOR_GROUPS[group])
    primary = (perturb_color(selected, rng) if perturbation is None
               else perturb_color(selected, rng, policy=perturbation))
    if style in ("google", "flat"):
        primary = limit_max_luminance(primary, BACKGROUND_MAX_LUMINANCE)
    return primary
