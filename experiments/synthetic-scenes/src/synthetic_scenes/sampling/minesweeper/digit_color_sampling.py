"""Inventory-based digit color sampling."""

from random import Random

from synthetic_scenes.minesweeper.colors import foreground_colors, limit_foreground_luminance
from .color_sampling import _weighted_choice
from synthetic_scenes.minesweeper.color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color, perturb_palette
from synthetic_scenes.minesweeper.digit_palettes import builtin_digit_palette


DIGIT_COLOR_MODE_WEIGHTS = {"conventional": 0.40, "monochrome": 0.30, "multicolor": 0.30}
CONVENTIONAL_DIGIT_SOURCE_WEIGHTS = {"style_specific": 0.50, "shared": 0.50}
# Sampling-only palettes; the renderer's original defaults are unchanged.
DARK_CONVENTIONAL_DIGIT_PALETTES = (
    ('#0000ff', '#008000', '#982b35', '#000080', '#800000', '#15646a', '#000000', '#555555'),
    ('#174d95', '#25652c', '#982b35', '#304f70', '#800000', '#15646a', '#303030', '#555555'),
    ('#174d95', '#25652c', '#982b35', '#65338b', '#805919', '#15646a', '#424242', '#49433c'),
)
LIGHT_CONVENTIONAL_DIGIT_PALETTES = (
    ('#a9d2fa', '#bce99b', '#f8b4b4', '#c6b5f0', '#f8b4b4', '#a8e5e0', '#ffffff', '#dcdcdc'),
    ('#a8e5e0', '#bce99b', '#f8b4b4', '#a9d2fa', '#ece1d2', '#dbe8e8', '#eeeeee', '#dcdcdc'),
    ('#a9d2fa', '#bce99b', '#f8b4b4', '#c6b5f0', '#f5d678', '#a8e5e0', '#eeeeee', '#dcdcdc'),
)


def sample_conventional_digit_palette(revealed_color: str, rng: Random, *, perturbation=None) -> tuple[str, ...]:
    """Perturb one conventional palette together, then limit its colors."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    palettes = LIGHT_CONVENTIONAL_DIGIT_PALETTES if group == 'light' else DARK_CONVENTIONAL_DIGIT_PALETTES
    selected = rng.choice(palettes)
    colors = (perturb_palette(selected, rng) if perturbation is None
              else perturb_palette(selected, rng, policy=perturbation))
    return tuple(limit_foreground_luminance(color, group) for color in colors)


def sample_style_conventional_digit_palette(revealed_color: str, rng: Random, *, style: str, perturbation=None) -> tuple[str, ...]:
    """Adapt the selected style's ordered built-in colors, perturb, then limit."""
    source = builtin_digit_palette(style)
    group = "light" if foreground_colors(revealed_color) is LIGHT_COLORS else "dark"
    adapted = tuple(limit_foreground_luminance(color, group) for color in source)
    colors = (perturb_palette(adapted, rng) if perturbation is None
              else perturb_palette(adapted, rng, policy=perturbation))
    return tuple(limit_foreground_luminance(color, group) for color in colors)


def sample_monochrome_digit_palette(revealed_color: str, rng: Random, *, perturbation=None) -> tuple[str, ...]:
    """Choose and finalize one color for all eight digits."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    selected = rng.choice(inventory)
    color = (perturb_color(selected, rng) if perturbation is None
             else perturb_color(selected, rng, policy=perturbation))
    return (limit_foreground_luminance(color, group),) * 8


def sample_multicolor_digit_palette(revealed_color: str, rng: Random, *, perturbation=None) -> tuple[str, ...]:
    """Select eight distinct sources and independently finalize each color."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    colors = rng.sample(inventory, 8)
    def finalize(color):
        adjusted = (perturb_color(color, rng) if perturbation is None
                    else perturb_color(color, rng, policy=perturbation))
        return limit_foreground_luminance(adjusted, group)
    return tuple(finalize(color) for color in colors)


def sample_digit_palette(revealed_color: str, rng: Random, *, style: str | None = None,
                         mode_weights=None, source_weights=None, perturbation=None) -> tuple[str, ...]:
    """Sample colors; callers without a style retain shared conventional sampling."""
    if style is not None:
        builtin_digit_palette(style)
    mode = _weighted_choice(rng, DIGIT_COLOR_MODE_WEIGHTS if mode_weights is None else mode_weights)
    extra = {} if perturbation is None else {'perturbation': perturbation}
    if mode == 'conventional':
        if style is not None and _weighted_choice(rng, CONVENTIONAL_DIGIT_SOURCE_WEIGHTS if source_weights is None else source_weights) == 'style_specific':
            return sample_style_conventional_digit_palette(revealed_color, rng, style=style, **extra)
        return sample_conventional_digit_palette(revealed_color, rng, **extra)
    if mode == 'monochrome':
        return sample_monochrome_digit_palette(revealed_color, rng, **extra)
    return sample_multicolor_digit_palette(revealed_color, rng, **extra)
