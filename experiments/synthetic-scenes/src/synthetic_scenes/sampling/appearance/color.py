"""Generate complete constrained palettes for future Mixed appearances."""

from dataclasses import dataclass, replace
from random import Random
from typing import Mapping
from types import MappingProxyType

from synthetic_scenes.color.palette import (
    ColorDistance,
    ColorRole,
    ColorScope,
    Contrast,
    Diagnostics,
    Measurement,
    SearchExhausted,
    generate_palette,
)
from synthetic_scenes.sampling.policies.appearance.color import ColorPolicy

from synthetic_scenes.sampling.constants.appearance.style import BOARD_STYLE_WEIGHTS


@dataclass(frozen=True)
class MixedColorPalette:
    style: str
    mode: str
    colorfulness: str
    colors: Mapping[str, tuple[tuple[int, int, int], ...]]
    measurements: tuple[Measurement, ...]
    diagnostics: Diagnostics
    relaxed: bool = False


def build_color_scopes(*, mode, colorfulness, policy: ColorPolicy):
    """Construct the surface, shared foreground and configured role scopes."""
    if mode not in ("light", "dark") or mode not in policy.surface_lightness_ranges:
        raise ValueError(f"Unknown color mode: {mode}")
    if colorfulness not in policy.surface_colorfulness_distribution:
        raise ValueError(f"Unknown surface colorfulness: {colorfulness}")
    profile = policy.surface_colorfulness_distribution[colorfulness]
    relative = profile.get("relative_chroma")
    gamut_aware = relative is not None or policy.gamut_aware is True
    max_chroma = 0.4 if relative is not None else profile["max_chroma"][mode]
    scopes = {
        "surface": ColorScope(
            lightness=tuple(policy.surface_lightness_ranges[mode]),
            chroma=(0.0, max_chroma),
            gamut_aware=gamut_aware,
            relative_chroma=relative,
            hue=tuple(policy.hue_range),
        ),
        "foreground": ColorScope(
            lightness=tuple(policy.foreground_lightness_range),
            chroma=tuple(policy.foreground_chroma_range),
            gamut_aware=gamut_aware,
            hue=tuple(policy.hue_range),
        ),
    }
    for role, (lightness, chroma, hue) in policy.foreground_ranges.items():
        if role != "starting_marker":
            scopes[role] = ColorScope(lightness=lightness, chroma=chroma, hue=hue, gamut_aware=gamut_aware)
    return scopes


def build_color_constraints(*, mode, policy: ColorPolicy, style=None):
    """Construct semantic constraints, including enabled optional constraints."""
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
    if style == "classic":
        constraints = constraints[2:]
    if style != "classic" and policy.min_background_revealed_contrast is not None:
        constraints.append(
            Contrast("background", "revealed", min_ratio=policy.min_background_revealed_contrast),
        )
    if policy.min_digit_distance is not None:
        constraints.append(ColorDistance(within="digit", min_distance=policy.min_digit_distance))
    return tuple(constraints)


def sample_color_palette(*, rng: Random, style, mode, policy: ColorPolicy, colorfulness=None, instrumentation=False):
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
    }
    foreground_roles = ("digit", "flag_fill", "flag_ink", "mine_body", "question_mark",
                        "exploded_fill", "wrong_flag_cross")
    for role in foreground_roles:
        roles[role] = ColorRole(role if role in scopes else "foreground", count=8 if role == "digit" else 1)
    constraints = build_color_constraints(mode=mode, policy=policy, style=style)
    if style == "classic":
        # One solver variable supplies all three surface roles.
        del roles["background"]
        del roles["revealed"]
        solver_constraints = tuple(
            replace(c, first="covered" if c.first == "revealed" else c.first,
                    second="covered" if c.second == "revealed" else c.second)
            if isinstance(c, Contrast) else c for c in constraints
        )
    else:
        solver_constraints = constraints
    options = dict(seed=rng.getrandbits(64), scopes=scopes, roles=roles,
                   budget=policy.budget, instrumentation=instrumentation)
    relaxed = False
    try:
        result = generate_palette(constraints=solver_constraints, **options)
    except SearchExhausted:
        minimum = policy.challenging_foreground_min_contrast
        if minimum is None or minimum == policy.min_foreground_contrast:
            raise
        relaxed = True
        relaxed_constraints = tuple(
            replace(c, min_ratio=minimum)
            if isinstance(c, Contrast) and c.first in foreground_roles else c
            for c in solver_constraints
        )
        result = generate_palette(constraints=relaxed_constraints, **options)
    colors, measurements = result.colors, result.measurements
    if style == "classic":
        colors = MappingProxyType({**colors, "background": colors["covered"], "revealed": colors["covered"]})
        measurements = tuple(
            replace(m, first=(constraints[m.constraint_index].first, m.first[1]),
                    second=(constraints[m.constraint_index].second, m.second[1]))
            if isinstance(constraints[m.constraint_index], Contrast) else m
            for m in measurements
        )
    return MixedColorPalette(
        style=style,
        mode=mode,
        colorfulness=colorfulness,
        colors=colors,
        measurements=measurements,
        diagnostics=result.diagnostics,
        relaxed=relaxed,
    )
