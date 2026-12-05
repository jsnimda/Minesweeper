"""Question mark, explosion, and wrong-flag color sampling."""

from random import Random

from synthetic_scenes.minesweeper.colors import foreground_colors, limit_foreground_luminance
from .color_sampling import _weighted_choice
from synthetic_scenes.minesweeper.color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color
from synthetic_scenes.minesweeper.defaults import NATIVE_DIGIT_PALETTES


QUESTION_MARK_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}

# The renderer falls back to digit 7 of its selected digit palette.
CONVENTIONAL_QUESTION_MARK_COLORS = tuple(dict.fromkeys((
    NATIVE_DIGIT_PALETTES["classic"][6], NATIVE_DIGIT_PALETTES["microsoft"][6],
    NATIVE_DIGIT_PALETTES["google"][6], NATIVE_DIGIT_PALETTES["flat"][6],
    NATIVE_DIGIT_PALETTES["rounded"][6],
)))
LIGHT_CONVENTIONAL_QUESTION_MARK_COLORS = ('#ffffff', '#eeeeee', '#dcdcdc')


def sample_question_mark_color(covered_color: str, rng: Random, *, mode_weights=None, perturbation=None) -> str:
    """Sample a question mark against the resolved primary covered surface."""
    mode = _weighted_choice(rng, QUESTION_MARK_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights)
    inventory = foreground_colors(covered_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    if mode == 'conventional':
        inventory = (LIGHT_CONVENTIONAL_QUESTION_MARK_COLORS if group == 'light'
                     else CONVENTIONAL_QUESTION_MARK_COLORS)
    selected = rng.choice(inventory)
    color = (perturb_color(selected, rng) if perturbation is None
             else perturb_color(selected, rng, policy=perturbation))
    return limit_foreground_luminance(color, group)


EXPLODED_COLOR_MODE_WEIGHTS = {'conventional': 0.70, 'custom': 0.30}
DARK_CONVENTIONAL_EXPLODED_COLORS = ('#982b35', '#a32626', '#b83232')
LIGHT_CONVENTIONAL_EXPLODED_COLORS = ('#f8b4b4', '#f5a6a6', '#ffc0c0')
DARK_CUSTOM_EXPLODED_COLORS = ('#a34a19', '#805919', '#65338b', '#174d95')
LIGHT_CUSTOM_EXPLODED_COLORS = ('#ffc49b', '#f5d678', '#c6b5f0', '#a9d2fa')


def sample_exploded_fill(mine_body: str, rng: Random, *, mode_weights=None, perturbation=None) -> str:
    """Select an opposite-brightness warning fill for the finalized mine body."""
    mode = _weighted_choice(rng, EXPLODED_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights)
    group = 'light' if foreground_colors(mine_body) is LIGHT_COLORS else 'dark'
    if mode == 'conventional':
        colors = LIGHT_CONVENTIONAL_EXPLODED_COLORS if group == 'light' else DARK_CONVENTIONAL_EXPLODED_COLORS
    else:
        colors = LIGHT_CUSTOM_EXPLODED_COLORS if group == 'light' else DARK_CUSTOM_EXPLODED_COLORS
    selected = rng.choice(colors)
    color = (perturb_color(selected, rng) if perturbation is None
             else perturb_color(selected, rng, policy=perturbation))
    return limit_foreground_luminance(color, group)


WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS = {'conventional': 0.70, 'custom': 0.30}
CONVENTIONAL_WRONG_FLAG_CROSS_COLORS = ('#ee2222', '#e53935', '#d32f2f', '#ff4040')
CUSTOM_WRONG_FLAG_CROSS_COLORS = ('#e67e22', '#d9a520', '#c65b70', '#a273c6',
                                  '#448aca', '#86b94b', '#cd8053', '#d94f9a')


def sample_wrong_flag_cross(rng: Random, *, mode_weights=None, perturbation=None) -> str:
    """Sample a warning cross independently of the mine and background."""
    mode = _weighted_choice(rng, WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights)
    colors = CONVENTIONAL_WRONG_FLAG_CROSS_COLORS if mode == 'conventional' else CUSTOM_WRONG_FLAG_CROSS_COLORS
    selected = rng.choice(colors)
    return (perturb_color(selected, rng) if perturbation is None
            else perturb_color(selected, rng, policy=perturbation))
