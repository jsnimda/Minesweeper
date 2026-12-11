"""Independent numeric display appearance sampling with a named RNG stream."""
from dataclasses import asdict
from random import Random

from synthetic_scenes.color._vector import max_srgb_chroma
from synthetic_scenes.color.hex import readable_foreground
from synthetic_scenes.color.math import in_srgb_gamut, oklab_to_srgb, oklch_to_oklab, quantize_rgb
from synthetic_scenes.minesweeper.numeric_appearance import NumericAppearance
from synthetic_scenes.minesweeper.numeric_typography import NumericTypography
from synthetic_scenes.minesweeper.seven_segment import SevenSegmentGeometry
from synthetic_scenes.sampling.constants.game_ui import (
    NUMERIC_BORDER_PROBABILITY,
    NUMERIC_DARK_LIGHTNESS_RANGE,
    NUMERIC_GEOMETRY_RANGES,
    NUMERIC_LIGHT_BACKGROUND_PROBABILITY,
    NUMERIC_LIGHT_LIGHTNESS_RANGE,
    NUMERIC_TYPOGRAPHY_RANGES,
    NUMERIC_INACTIVE_VISIBILITY_WEIGHTS,
    NUMERIC_PADDING_RANGE,
)
from synthetic_scenes.sampling.utils import choose


def _sample_color(rng, lightness_range):
    lightness = rng.uniform(*lightness_range)
    hue = rng.uniform(0, 360)
    # Reuse the shared gamut boundary, not clipping out-of-gamut proposals.
    chroma = rng.uniform(0, 1) * float(max_srgb_chroma(lightness, hue))
    rgb = oklab_to_srgb(oklch_to_oklab((lightness, chroma, hue)))
    if not in_srgb_gamut(rgb):
        # An OKLCH radial slice need not be connected (notably near blue).
        # A fraction of an in-gamut boundary can itself be out of gamut.
        # Keep L/H and the RNG stream unchanged; reduce only invalid chroma.
        # Track a verified valid lower bracket, even on nonmonotone slices.
        low, high = 0., chroma
        rgb = oklab_to_srgb(oklch_to_oklab((lightness, low, hue)))
        for _ in range(12):
            middle = (low + high) / 2
            candidate = oklab_to_srgb(oklch_to_oklab((lightness, middle, hue)))
            if in_srgb_gamut(candidate):
                low, rgb = middle, candidate
            else:
                high = middle
    return "#{:02x}{:02x}{:02x}".format(*quantize_rgb(rgb))


def sample_numeric_appearance(*, game_seed, style, split, faces=None, policy):
    """Return a serialized customization or None for native display appearance.

    The board's native/mixed branch and main RNG are not involved. Font
    selection uses the shared inventory, eligible pools and available faces.
    """
    probability = policy.game_ui.numeric_mixed_probability
    if probability == 0:
        return None
    rng = Random(f"numeric_appearance:{game_seed}")
    if rng.random() >= probability:
        return None
    bg_range, fg_range = NUMERIC_DARK_LIGHTNESS_RANGE, NUMERIC_LIGHT_LIGHTNESS_RANGE
    if rng.random() < NUMERIC_LIGHT_BACKGROUND_PROBABILITY:
        bg_range, fg_range = fg_range, bg_range
    background = _sample_color(rng, bg_range)
    foreground = readable_foreground(_sample_color(rng, fg_range), background)
    options = dict(
        foreground=foreground,
        background=background,
        padding_x=rng.uniform(*NUMERIC_PADDING_RANGE),
        padding_y=rng.uniform(*NUMERIC_PADDING_RANGE),
        border=rng.random() < NUMERIC_BORDER_PROBABILITY,
    )
    if style == "classic":
        options["geometry"] = SevenSegmentGeometry(**{
            name: rng.uniform(*bounds) for name, bounds in NUMERIC_GEOMETRY_RANGES.items()
        })
        options["inactive_visibility"] = rng.uniform(*choose(rng, NUMERIC_INACTIVE_VISIBILITY_WEIGHTS))
    else:
        from synthetic_scenes.sampling.appearance.font import sample_font_face

        family, bold = sample_font_face(rng, split=split, faces=faces, policy=policy.appearance.font)
        options["typography"] = NumericTypography(
            font_family=family,
            font_weight=700 if bold else 400,
            **{name: rng.uniform(*bounds) for name, bounds in NUMERIC_TYPOGRAPHY_RANGES.items()},
        )
    return asdict(NumericAppearance(**options))
