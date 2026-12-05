"""Sample style-specific surface overrides for Mixed appearances."""

from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS
from synthetic_scenes.sampling_next.policies.appearance.surface import SurfacePolicy
from synthetic_scenes.sampling_next.utils import choose


def sample_surface(rng, *, style, mode, policy: SurfacePolicy):
    """Return surface overrides; omitted fields retain renderer defaults."""
    if style not in BOARD_STYLE_WEIGHTS:
        raise ValueError(f"Unknown board style: {style}")
    if mode not in ("default", "mixed"):
        raise ValueError(f"Unknown appearance mode: {mode}")
    if mode == "default":
        return {}

    values = {}
    ratios = {
        "classic": (("classic_bevel_ratio", policy.classic_bevel_variation_probability, policy.classic_bevel_ratio_range),
                    ("classic_border_ratio", policy.classic_border_variation_probability, policy.classic_border_ratio_range)),
        "windows7": (),
        "microsoft": (("microsoft_gap_ratio", policy.microsoft_gap_variation_probability, policy.microsoft_gap_ratio_range),),
        "google": (("boundary_ratio", policy.google_boundary_variation_probability, policy.google_boundary_ratio_range),),
        "flat": (("flat_border_ratio", policy.flat_border_variation_probability, policy.flat_border_ratio_range),),
        "rounded": (("rounded_gap_ratio", policy.rounded_gap_variation_probability, policy.rounded_gap_ratio_range),
                    ("rounded_radius_ratio", policy.rounded_radius_variation_probability, policy.rounded_radius_ratio_range)),
    }[style]
    if style == "classic":
        values["classic_border_orientation"] = choose(rng, policy.classic_revealed_border_weights)
    elif style == "windows7":
        values["windows7_covered_shadow"] = rng.random() < policy.windows7_covered_shadow_probability
        values["windows7_lighting_style"] = choose(rng, policy.windows7_lighting_style_weights)
    elif style == "microsoft":
        values["microsoft_elevation"] = rng.random() < policy.microsoft_elevation_probability
        if values["microsoft_elevation"]:
            ratios += (("microsoft_elevation_ratio", policy.microsoft_elevation_variation_probability,
                        policy.microsoft_elevation_ratio_range),)
    elif style == "google":
        values["google_boundary_mode"] = choose(rng, policy.google_boundary_mode_weights)
    for field, probability, bounds in ratios:
        if rng.random() < probability:
            values[field] = rng.uniform(*bounds)
    return values
