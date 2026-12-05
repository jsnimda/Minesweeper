"""Generate complete constrained palettes for future Mixed appearances."""

from dataclasses import dataclass
from random import Random
from typing import Mapping

from synthetic_scenes.color.palette import (
    ColorDistance,
    ColorRole,
    ColorScope,
    Contrast,
    Diagnostics,
    Measurement,
    SearchBudget,
    generate_palette,
)
from synthetic_scenes.sampling_next.constants.appearance.color import (
    COLOR_HUE_RANGE,
    FOREGROUND_CHROMA_RANGE,
    FOREGROUND_LIGHTNESS_RANGE,
    MIN_BACKGROUND_SURFACE_CONTRAST,
    MIN_FOREGROUND_CONTRAST,
    MIN_SURFACE_CONTRAST,
    SURFACE_COLORFULNESS_DISTRIBUTION,
    SURFACE_LIGHTNESS_RANGES,
)
from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS


@dataclass(frozen=True)
class MixedColorPalette:
    style: str
    mode: str
    colorfulness: str
    colors: Mapping[str, tuple[tuple[int, int, int], ...]]
    measurements: tuple[Measurement, ...]
    diagnostics: Diagnostics


def build_color_scopes(
    *,
    mode,
    colorfulness,
    surface_lightness_ranges=SURFACE_LIGHTNESS_RANGES,
    surface_colorfulness_distribution=SURFACE_COLORFULNESS_DISTRIBUTION,
    foreground_lightness_range=FOREGROUND_LIGHTNESS_RANGE,
    foreground_chroma_range=FOREGROUND_CHROMA_RANGE,
    hue_range=COLOR_HUE_RANGE,
):
    """Construct the selected surface scope and shared foreground scope."""
    if mode not in ("light", "dark") or mode not in surface_lightness_ranges:
        raise ValueError(f"Unknown color mode: {mode}")
    if colorfulness not in surface_colorfulness_distribution:
        raise ValueError(f"Unknown surface colorfulness: {colorfulness}")
    try:
        max_chroma = surface_colorfulness_distribution[colorfulness]["max_chroma"][mode]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing surface chroma limit") from error
    return {
        "surface": ColorScope(
            lightness=tuple(surface_lightness_ranges[mode]),
            chroma=(0.0, max_chroma),
            hue=tuple(hue_range),
        ),
        "foreground": ColorScope(
            lightness=tuple(foreground_lightness_range),
            chroma=tuple(foreground_chroma_range),
            hue=tuple(hue_range),
        ),
    }


def build_color_constraints(
    *,
    mode,
    min_background_surface_contrast=MIN_BACKGROUND_SURFACE_CONTRAST,
    min_surface_contrast=MIN_SURFACE_CONTRAST,
    min_foreground_contrast=MIN_FOREGROUND_CONTRAST,
    min_background_revealed_contrast=None,
    min_digit_distance=None,
):
    """Construct semantic constraints; optional constraints are disabled by default."""
    if mode not in ("light", "dark"):
        raise ValueError(f"Unknown color mode: {mode}")
    constraints = [
        Contrast("background", "covered", min_ratio=min_background_surface_contrast),
        Contrast(
            lighter="revealed" if mode == "light" else "covered",
            darker="covered" if mode == "light" else "revealed",
            min_ratio=min_surface_contrast,
        ),
        Contrast("digit", "revealed", min_ratio=min_foreground_contrast),
        Contrast("flag_fill", "covered", min_ratio=min_foreground_contrast),
        Contrast("flag_ink", "covered", min_ratio=min_foreground_contrast),
        Contrast("mine_body", "revealed", min_ratio=min_foreground_contrast),
        Contrast("mine_body", "exploded_fill", min_ratio=min_foreground_contrast),
        Contrast("question_mark", "covered", min_ratio=min_foreground_contrast),
        Contrast("wrong_flag_cross", "revealed", min_ratio=min_foreground_contrast),
        Contrast("wrong_flag_cross", "mine_body", min_ratio=min_foreground_contrast),
    ]
    if min_background_revealed_contrast is not None:
        constraints.append(
            Contrast("background", "revealed", min_ratio=min_background_revealed_contrast),
        )
    if min_digit_distance is not None:
        constraints.append(ColorDistance(within="digit", min_distance=min_digit_distance))
    return tuple(constraints)


def sample_color_palette(
    *,
    rng: Random,
    style,
    mode,
    colorfulness=None,
    budget=SearchBudget(
        candidate_pool_size=64,
        candidate_batch_size=256,
        generation_attempts=4096,
        search_steps=500,
        pool_retries=3,
    ),
    surface_lightness_ranges=SURFACE_LIGHTNESS_RANGES,
    surface_colorfulness_distribution=SURFACE_COLORFULNESS_DISTRIBUTION,
    foreground_lightness_range=FOREGROUND_LIGHTNESS_RANGE,
    foreground_chroma_range=FOREGROUND_CHROMA_RANGE,
    hue_range=COLOR_HUE_RANGE,
    min_background_surface_contrast=MIN_BACKGROUND_SURFACE_CONTRAST,
    min_surface_contrast=MIN_SURFACE_CONTRAST,
    min_foreground_contrast=MIN_FOREGROUND_CONTRAST,
    min_background_revealed_contrast=None,
    min_digit_distance=None,
):
    """Sample one policy and solve for all primary colors, propagating failures."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("light", "dark"):
        raise ValueError(f"Unknown color mode: {mode}")
    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance")
    if colorfulness is None:
        names = tuple(surface_colorfulness_distribution)
        try:
            weights = tuple(surface_colorfulness_distribution[name]["weight"] for name in names)
        except (KeyError, TypeError) as error:
            raise ValueError("Missing colorfulness weight") from error
        if not weights or any(type(weight) is not int or weight < 0 for weight in weights) or sum(weights) == 0:
            raise ValueError("Colorfulness weights must be nonnegative integers with a positive total")
        choice = rng.randrange(sum(weights))
        for name, weight in zip(names, weights):
            if choice < weight:
                colorfulness = name
                break
            choice -= weight
    scopes = build_color_scopes(
        mode=mode,
        colorfulness=colorfulness,
        surface_lightness_ranges=surface_lightness_ranges,
        surface_colorfulness_distribution=surface_colorfulness_distribution,
        foreground_lightness_range=foreground_lightness_range,
        foreground_chroma_range=foreground_chroma_range,
        hue_range=hue_range,
    )
    roles = {
        "background": ColorRole("surface"),
        "covered": ColorRole("surface"),
        "revealed": ColorRole("surface"),
        "digit": ColorRole("foreground", count=8),
        "flag_fill": ColorRole("foreground"),
        "flag_ink": ColorRole("foreground"),
        "mine_body": ColorRole("foreground"),
        "question_mark": ColorRole("foreground"),
        "exploded_fill": ColorRole("foreground"),
        "wrong_flag_cross": ColorRole("foreground"),
    }
    constraints = build_color_constraints(
        mode=mode,
        min_background_surface_contrast=min_background_surface_contrast,
        min_surface_contrast=min_surface_contrast,
        min_foreground_contrast=min_foreground_contrast,
        min_background_revealed_contrast=min_background_revealed_contrast,
        min_digit_distance=min_digit_distance,
    )
    result = generate_palette(
        seed=rng.getrandbits(64),
        scopes=scopes,
        roles=roles,
        constraints=constraints,
        budget=budget,
    )
    return MixedColorPalette(
        style=style,
        mode=mode,
        colorfulness=colorfulness,
        colors=result.colors,
        measurements=result.measurements,
        diagnostics=result.diagnostics,
    )
