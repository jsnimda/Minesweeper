"""Shared primary surface colors, independent of style and dataset policy."""

from random import Random

from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.sampling import choose
from .color_perturbation import perturb_palette


COLOR_MODE_WEIGHTS = {"default": 0.30, "predefined": 0.70}
COLOR_THEME_WEIGHTS = {"light": 0.80, "dark": 0.20}

# Categories remain available to the existing inspection notebooks.
PREDEFINED_SURFACE_PALETTES = {
    "neutral": (
        ("#969696", "#dedede"), ("#b0b0b0", "#eeeeee"),
        ("#777777", "#bcbcbc"), ("#999da3", "#dfe3e8"),
        ("#ada498", "#e8e0d5"), ("#92998f", "#dce1d9"),
    ),
    "muted": (
        ("#8098af", "#dce6ef"), ("#8da58b", "#dee8d9"),
        ("#b19ca6", "#e9dfe5"), ("#b9a589", "#ece1d2"),
        ("#8b9fa0", "#dbe8e8"), ("#9e94b2", "#e5e0ef"),
    ),
    "pastel": (
        ("#a9c7e6", "#edf4fc"), ("#b0cab8", "#e7f4e9"),
        ("#e5b6c8", "#f8e8ee"), ("#c6b5e0", "#f1e9fa"),
    ),
    "vibrant": (
        ("#448aca", "#d3e9fa"), ("#86b94b", "#e5f2ce"),
        ("#cd8053", "#f6e0ce"), ("#a273c6", "#e8dcf5"),
    ),
    "warm": (
        ("#c49a50", "#f5e6bb"), ("#cf9875", "#f8e2d0"),
        ("#b8a078", "#ece0c7"), ("#999b59", "#e5e8c3"),
        ("#b97666", "#f0dcd3"), ("#77604b", "#382b23"),
    ),
    "dark": (
        ("#626262", "#2c2c2c"), ("#50637b", "#252e3a"),
        ("#4e6759", "#24332a"), ("#6f5a77", "#33283a"),
    ),
}


# The warm category contains one dark pair. Sampling is uniform within each theme.
SURFACE_PALETTES_BY_THEME = {
    'light': (
        PREDEFINED_SURFACE_PALETTES['neutral'] + PREDEFINED_SURFACE_PALETTES['muted']
        + PREDEFINED_SURFACE_PALETTES['pastel'] + PREDEFINED_SURFACE_PALETTES['vibrant']
        + PREDEFINED_SURFACE_PALETTES['warm'][:-1]
    ),
    'dark': PREDEFINED_SURFACE_PALETTES['dark'] + PREDEFINED_SURFACE_PALETTES['warm'][-1:],
}


def _weighted_choice(rng: Random, weights: dict[str, float]) -> str:
    return choose(rng, weights, keys=weights)


def sample_predefined_palette(rng: Random, *, theme_weights=None, perturbation=None) -> BoardPalette:
    """Choose a theme and a pair, then optionally perturb both colors together."""
    theme = _weighted_choice(rng, COLOR_THEME_WEIGHTS if theme_weights is None else theme_weights)
    pair = rng.choice(SURFACE_PALETTES_BY_THEME[theme])
    covered, revealed = (perturb_palette(pair, rng) if perturbation is None
                         else perturb_palette(pair, rng, policy=perturbation))
    return BoardPalette(covered=covered, revealed=revealed)


def sample_surface_palette(rng: Random, *, mode_weights=None, theme_weights=None, perturbation=None) -> BoardPalette | None:
    """Sample a predefined primary pair, or keep the style's default colors."""
    if _weighted_choice(rng, COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights) == 'default':
        return None
    if theme_weights is None and perturbation is None:
        return sample_predefined_palette(rng)
    return sample_predefined_palette(rng, theme_weights=theme_weights, perturbation=perturbation)


