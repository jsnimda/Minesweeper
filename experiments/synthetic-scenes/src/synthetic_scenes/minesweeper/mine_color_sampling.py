"""Inventory-based ordinary mine color sampling."""

from random import Random

from .color_sampling import foreground_colors, limit_foreground_luminance
from .color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color



MINE_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}
# Sampling-only sources; legacy renderer references remain in mine_colors.
DARK_CONVENTIONAL_MINE_COLORS = ('#202020', '#49515b', '#414141', '#222222', '#26313a', '#333333')
LIGHT_CONVENTIONAL_MINE_COLORS = ('#ffffff', '#eeeeee', '#dcdcdc', '#dfe3e8')
MINE_DESIGNS = ('naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower')


def sample_mine_color(revealed_color: str, rng: Random) -> str:
    """Sample and finalize one ordinary mine body against the primary face."""
    mode = rng.choices(tuple(MINE_COLOR_MODE_WEIGHTS), weights=tuple(MINE_COLOR_MODE_WEIGHTS.values()), k=1)[0]
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    if mode == 'conventional':
        choices = LIGHT_CONVENTIONAL_MINE_COLORS if group == 'light' else DARK_CONVENTIONAL_MINE_COLORS
    else:
        choices = inventory
    color = perturb_color(rng.choice(choices), rng)
    return limit_foreground_luminance(color, group)
