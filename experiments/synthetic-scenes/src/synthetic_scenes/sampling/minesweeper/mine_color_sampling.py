"""Inventory-based ordinary mine color sampling."""

from random import Random

from synthetic_scenes.minesweeper.colors import foreground_colors, limit_foreground_luminance
from .color_sampling import _weighted_choice
from synthetic_scenes.minesweeper.color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color



MINE_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}
# Sampling-only sources; renderer references remain in defaults.
CONVENTIONAL_MINE_COLORS = (
    "#202020", "#49515b", "#414141", "#a0a8ae", "#ffffff", "#222222", "#333333",
)
DARK_CONVENTIONAL_MINE_COLORS = ('#202020', '#49515b', '#414141', '#222222', '#26313a', '#333333')
LIGHT_CONVENTIONAL_MINE_COLORS = ('#ffffff', '#eeeeee', '#dcdcdc', '#dfe3e8')
MINE_DESIGNS = ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb')


def sample_mine_color(revealed_color: str, rng: Random, *, mode_weights=None, perturbation=None) -> str:
    """Sample and finalize one ordinary mine body against the primary face."""
    weights = MINE_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights
    mode = _weighted_choice(rng, weights)
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    if mode == 'conventional':
        choices = LIGHT_CONVENTIONAL_MINE_COLORS if group == 'light' else DARK_CONVENTIONAL_MINE_COLORS
    else:
        choices = inventory
    selected = rng.choice(choices)
    color = (perturb_color(selected, rng) if perturbation is None
             else perturb_color(selected, rng, policy=perturbation))
    return limit_foreground_luminance(color, group)
