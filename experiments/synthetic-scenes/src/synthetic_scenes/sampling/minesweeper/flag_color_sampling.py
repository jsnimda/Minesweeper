"""Inventory-based ordinary flag color sampling."""

from random import Random

from synthetic_scenes.minesweeper.colors import foreground_colors, limit_foreground_luminance
from .color_sampling import _weighted_choice
from synthetic_scenes.minesweeper.color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color, perturb_palette


FLAG_COLOR_MODE_WEIGHTS = {'conventional': 0.40, 'monochrome': 0.30, 'two_color': 0.30}
OUTLINE_FLAG_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}

# Sampling-only variants; renderer palettes in flag_palettes remain unchanged.
DARK_CONVENTIONAL_FLAG_PALETTES = (
    ('#982b35', '#202020'), ('#92232d', '#304f70'), ('#952a24', '#61221e'),
    ('#982638', '#343b42'), ('#8d2020', '#202020'), ('#942525', '#202020'),
    ('#932e36', '#202020'),
)
LIGHT_CONVENTIONAL_FLAG_PALETTES = (
    ('#f8b4b4', '#eeeeee'), ('#f5b8bb', '#a9d2fa'), ('#f5bab4', '#e9dfe5'),
    ('#f2b6c3', '#dfe3e8'), ('#f3b0b0', '#eeeeee'), ('#f6b5b5', '#eeeeee'),
    ('#f1b6ba', '#eeeeee'),
)
DARK_CONVENTIONAL_FLAG_INKS = tuple(dict.fromkeys(
    (*(ink for _, ink in DARK_CONVENTIONAL_FLAG_PALETTES), '#333333')
))
LIGHT_CONVENTIONAL_FLAG_INKS = tuple(dict.fromkeys(ink for _, ink in LIGHT_CONVENTIONAL_FLAG_PALETTES))
FLAG_DESIGNS = (None, 'classic', 'triangular', 'rectangular', 'swallowtail', 'waving', 'outline')


def flagged_surface_color(style: str, covered_color: str, *, resolved_palette: dict | None = None) -> str:
    """Use the renderer-resolved Microsoft flag center, or the covered primary."""
    if style == 'microsoft':
        if resolved_palette is not None:
            return resolved_palette['flag_center']
        from synthetic_scenes.minesweeper.styles.microsoft import FLAG_DEFAULT
        return FLAG_DEFAULT[0]
    return covered_color


def sample_flag_colors(flagged_color: str, rng: Random, *, design: str | None = None,
                       mode_weights=None, outline_mode_weights=None, perturbation=None) -> dict[str, str]:
    """Sample consumed flag roles for the finalized primary flagged face."""
    if design not in FLAG_DESIGNS:
        raise ValueError(f'Unknown flag design: {design}')
    inventory = foreground_colors(flagged_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    if design == 'outline':
        mode = _weighted_choice(rng, OUTLINE_FLAG_COLOR_MODE_WEIGHTS if outline_mode_weights is None else outline_mode_weights)
        if mode == 'conventional':
            choices = LIGHT_CONVENTIONAL_FLAG_INKS if group == 'light' else DARK_CONVENTIONAL_FLAG_INKS
        else:
            choices = inventory
        selected = rng.choice(choices)
        ink = (perturb_color(selected, rng) if perturbation is None
               else perturb_color(selected, rng, policy=perturbation))
        return {'flag_ink': limit_foreground_luminance(ink, group)}

    mode = _weighted_choice(rng, FLAG_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights)
    if mode == 'monochrome':
        selected = rng.choice(inventory)
        color = (perturb_color(selected, rng) if perturbation is None
                 else perturb_color(selected, rng, policy=perturbation))
        color = limit_foreground_luminance(color, group)
        return {'flag_fill': color, 'flag_ink': color}
    if mode == 'conventional':
        pairs = LIGHT_CONVENTIONAL_FLAG_PALETTES if group == 'light' else DARK_CONVENTIONAL_FLAG_PALETTES
        pair = rng.choice(pairs)
    else:
        pair = rng.sample(inventory, 2)
    fill, ink = (perturb_palette(pair, rng) if perturbation is None
                 else perturb_palette(pair, rng, policy=perturbation))
    return {'flag_fill': limit_foreground_luminance(fill, group),
            'flag_ink': limit_foreground_luminance(ink, group)}
