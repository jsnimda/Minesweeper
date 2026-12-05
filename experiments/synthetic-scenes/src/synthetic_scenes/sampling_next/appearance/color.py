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
    generate_palette,
)
from synthetic_scenes.sampling_next.policies.appearance.color import ColorPolicy

from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS


@dataclass(frozen=True)
class MixedColorPalette:
    style: str
    mode: str
    colorfulness: str
    colors: Mapping[str, tuple[tuple[int, int, int], ...]]
    measurements: tuple[Measurement, ...]
    diagnostics: Diagnostics


def build_color_scopes(*, mode, colorfulness, policy: ColorPolicy):
    """Construct the selected surface scope and shared foreground scope."""
    if mode not in ("light", "dark") or mode not in policy.surface_lightness_ranges:
        raise ValueError(f"Unknown color mode: {mode}")
    if colorfulness not in policy.surface_colorfulness_distribution:
        raise ValueError(f"Unknown surface colorfulness: {colorfulness}")
    try:
        max_chroma = policy.surface_colorfulness_distribution[colorfulness]["max_chroma"][mode]
    except (KeyError, TypeError) as error:
        raise ValueError("Missing surface chroma limit") from error
    return {
        "surface": ColorScope(
            lightness=tuple(policy.surface_lightness_ranges[mode]),
            chroma=(0.0, max_chroma),
            hue=tuple(policy.hue_range),
        ),
        "foreground": ColorScope(
            lightness=tuple(policy.foreground_lightness_range),
            chroma=tuple(policy.foreground_chroma_range),
            hue=tuple(policy.hue_range),
        ),
    }


def build_color_constraints(*, mode, policy: ColorPolicy):
    """Construct semantic constraints; optional constraints are disabled by default."""
    if mode not in ("light", "dark"):
        raise ValueError(f"Unknown color mode: {mode}")
    constraints = [
        Contrast("background", "covered", min_ratio=policy.min_background_surface_contrast),
        Contrast(
            lighter="revealed" if mode == "light" else "covered",
            darker="covered" if mode == "light" else "revealed",
            min_ratio=policy.min_surface_contrast,
        ),
        Contrast("digit", "revealed", min_ratio=policy.min_foreground_contrast),
        Contrast("flag_fill", "covered", min_ratio=policy.min_foreground_contrast),
        Contrast("flag_ink", "covered", min_ratio=policy.min_foreground_contrast),
        Contrast("mine_body", "revealed", min_ratio=policy.min_foreground_contrast),
        Contrast("mine_body", "exploded_fill", min_ratio=policy.min_foreground_contrast),
        Contrast("question_mark", "covered", min_ratio=policy.min_foreground_contrast),
        Contrast("wrong_flag_cross", "revealed", min_ratio=policy.min_foreground_contrast),
        Contrast("wrong_flag_cross", "mine_body", min_ratio=policy.min_foreground_contrast),
    ]
    if policy.min_background_revealed_contrast is not None:
        constraints.append(
            Contrast("background", "revealed", min_ratio=policy.min_background_revealed_contrast),
        )
    if policy.min_digit_distance is not None:
        constraints.append(ColorDistance(within="digit", min_distance=policy.min_digit_distance))
    return tuple(constraints)


def sample_color_palette(*, rng: Random, style, mode, policy: ColorPolicy, colorfulness=None):
    """Sample one policy and solve for all primary colors, propagating failures."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("light", "dark"):
        raise ValueError(f"Unknown color mode: {mode}")
    if not isinstance(rng, Random):
        raise TypeError("rng must be a random.Random instance")
    if colorfulness is None:
        names = tuple(policy.surface_colorfulness_distribution)
        try:
            weights = tuple(policy.surface_colorfulness_distribution[name]["weight"] for name in names)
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
    scopes = build_color_scopes(mode=mode, colorfulness=colorfulness, policy=policy)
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
    constraints = build_color_constraints(mode=mode, policy=policy)
    result = generate_palette(
        seed=rng.getrandbits(64),
        scopes=scopes,
        roles=roles,
        constraints=constraints,
        budget=policy.budget,
    )
    return MixedColorPalette(
        style=style,
        mode=mode,
        colorfulness=colorfulness,
        colors=result.colors,
        measurements=result.measurements,
        diagnostics=result.diagnostics,
    )
