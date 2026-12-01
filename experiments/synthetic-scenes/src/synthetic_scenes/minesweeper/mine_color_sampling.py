"""Inventory-based ordinary mine colors and legacy structural analysis."""

from collections.abc import Iterable
from random import Random

from .color_sampling import foreground_colors, limit_foreground_luminance
from .color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color

from .contrast import _gradient_span, feasible_luminance_ranges, minimum_contrast
from .mine_colors import flower_petal_edge, legacy_metal_colors, shaded_mine_colors


MINE_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}
# Sampling-only sources; legacy renderer references remain in mine_colors.
DARK_CONVENTIONAL_MINE_COLORS = ('#202020', '#49515b', '#414141', '#222222', '#26313a', '#333333')
LIGHT_CONVENTIONAL_MINE_COLORS = ('#ffffff', '#eeeeee', '#dcdcdc', '#dfe3e8')
MINE_MIN_CONTRAST = 2.5
MINE_DESIGNS = ('naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower')
MINE_STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def _validate_design(design, style, variant):
    if design is not None and design not in MINE_DESIGNS:
        raise ValueError(f'Unknown mine design: {design}')
    if style is not None and style not in MINE_STYLES:
        raise ValueError(f'Unknown mine style: {style}')
    if variant not in ('classic', 'flower') or (variant == 'flower' and style != 'windows7'):
        raise ValueError('Invalid legacy mine variant for style')
    if design is None and style is None:
        raise ValueError('A style is required for a legacy mine')


def structural_mine_spans(body: str, *, design: str | None = None, style: str | None = None,
                          variant: str = 'classic') -> tuple[tuple[float, float], ...]:
    """Return body and structural luminance ranges, excluding decorative details."""
    from .color_sampling import relative_luminance

    _validate_design(design, style, variant)
    luminance = relative_luminance(body)
    spans = [(luminance, luminance)]
    if design == 'flower' or (design is None and style == 'windows7' and variant == 'flower'):
        edge = relative_luminance(flower_petal_edge(body))
        spans.append((edge, edge))
    elif design == 'shaded':
        spans.append(_gradient_span(*shaded_mine_colors(body)))
    elif design is None and style == 'windows7':
        spikes, gradient = legacy_metal_colors(body)
        spike = relative_luminance(spikes)
        spans.extend(((spike, spike), _gradient_span(*gradient)))
    return tuple(spans)


def mine_color_is_valid(body: str, background_spans: Iterable[tuple[float, float]], *,
                        design: str | None = None, style: str | None = None, variant: str = 'classic') -> bool:
    """Validate all structural intervals against each revealed background."""
    spans = tuple(background_spans)
    # Validate background intervals using the generic contrast utility.
    minimum_contrast(body, spans)
    surfaces = structural_mine_spans(body, design=design, style=style, variant=variant)
    # Contrast is symmetric; feasible foreground ranges encode the full
    # background constraint and must contain every structural interval.
    feasible = feasible_luminance_ranges(spans, MINE_MIN_CONTRAST)
    return all(any(a <= lower and upper <= b for a, b in feasible) for lower, upper in surfaces)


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
