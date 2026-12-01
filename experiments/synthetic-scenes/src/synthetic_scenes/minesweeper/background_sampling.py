"""Sample primary game-region backgrounds independently of board appearance."""

from random import Random

from .color_palettes import DARK_COLORS, LIGHT_COLORS, MEDIUM_COLORS
from .color_perturbation import perturb_color
from .color_sampling import _weighted_choice, limit_max_luminance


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


def sample_region_background(style: str, rng: Random) -> str | None:
    """Select a built-in background or a primary RGB color for one board style."""
    if style not in BACKGROUND_BRIGHTNESS_WEIGHTS:
        raise ValueError(f"Unknown style: {style}")
    if _weighted_choice(rng, BACKGROUND_MODE_WEIGHTS) == "default":
        return None
    weights = BACKGROUND_BRIGHTNESS_WEIGHTS[style]
    available = [group for group, weight in weights.items() if weight > 0]
    group = available[0] if len(available) == 1 else _weighted_choice(rng, weights)
    primary = perturb_color(rng.choice(_COLOR_GROUPS[group]), rng)
    if style in ("google", "flat"):
        primary = limit_max_luminance(primary, BACKGROUND_MAX_LUMINANCE)
    return primary
