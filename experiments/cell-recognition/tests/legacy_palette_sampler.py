"""Historical palette generator retained solely to exercise schema-v1 validation."""

from collections import Counter
from colorsys import hls_to_rgb
from dataclasses import dataclass
from random import Random

from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.renderer import STYLES

from cell_recognition.dataset.palette_policy import (
    MIN_CONTRAST, MIN_EXPLOSION_SEPARATION, PALETTE_VERSION, encoded_luminance,
    ink_contrast, luminance, measure_palette, parity_separates_surfaces, readability,
    separation, surface_relationship, surface_spans,
)
from cell_recognition.dataset.sampling_config import DIGIT_PALETTE_MODES, PALETTE_RELATIONSHIPS, StrongPaletteConfig


class PaletteSamplingError(ValueError):
    def __init__(self, relationship, digit_mode, candidates, reasons):
        self.candidates = candidates
        super().__init__(f"{relationship}/{digit_mode}: exhausted {candidates} palette candidates ({dict(reasons)})")


@dataclass(frozen=True)
class StrongPalette:
    override: dict[str, str]
    digit_palette: tuple[str, ...]
    provenance: dict

    @property
    def candidates(self):
        return self.provenance["candidates"]


def choose_relationship(seed: int, config: StrongPaletteConfig) -> str:
    """A separate stream keeps this draw independent of candidate feasibility."""
    rng = Random(f"strong-relationship:{seed}")
    return rng.choices(tuple(PALETTE_RELATIONSHIPS),
                       [config.relationship_weights[name] for name in PALETTE_RELATIONSHIPS])[0]


def _color_at_luminance(hue, saturation, target):
    """Search HLS lightness at fixed hue/saturation, then round to 8-bit sRGB."""
    low, high = 0., 1.
    for _ in range(18):
        middle = (low + high) / 2
        if encoded_luminance(hls_to_rgb(hue, middle, saturation)) < target:
            low = middle
        else:
            high = middle
    return "#" + bytes(round(channel * 255)
                       for channel in hls_to_rgb(hue, (low + high) / 2, saturation)).hex()


def _surface_pair(rng, relationship):
    hue = rng.random()
    if relationship == "similar_chromatic":
        level = rng.uniform(.09, .64)
        offset = rng.uniform(-.012, .012)
        return (
            _color_at_luminance(hue, rng.uniform(.60, .95), level),
            _color_at_luminance((hue + rng.uniform(.30, .61)) % 1, rng.uniform(.60, .95), level + offset),
        )
    saturation_range = rng.choice(((0., .12), (.20, .55), (.55, .92)))
    low = rng.uniform(.035, .38)
    high = low + rng.uniform(.145, .43)
    other_hue = (hue + rng.uniform(.05, .55)) % 1
    darker = _color_at_luminance(hue, rng.uniform(*saturation_range), low)
    brighter = _color_at_luminance(other_hue, rng.uniform(*saturation_range), high)
    return (darker, brighter) if relationship == "covered_darker" else (brighter, darker)


def _ink_candidates(rng, levels):
    hue = rng.random()
    return [_color_at_luminance((hue + i * .381966) % 1, rng.uniform(.35, .92), level)
            for i, level in enumerate(levels)]


def _candidate(rng, style, relationship, digit_mode):
    covered, revealed = _surface_pair(rng, relationship)
    if surface_relationship(covered, revealed) != relationship:
        return None, "surface_separation"
    base = {"covered": covered, "revealed": revealed}
    surfaces = STYLES[style].resolve_palette(BoardPalette.model_validate(base))
    if not parity_separates_surfaces(style, surfaces):
        return None, "checkerboard_separation"
    covered_spans, revealed_spans, _ = surface_spans(style, surfaces)
    ink_colors = ["#000000", "#ffffff", *_ink_candidates(rng, (.008, .018, .028, .82, .91, .97) * 2)]
    digit_inks = list(dict.fromkeys(
        ink for ink in ink_colors if ink_contrast(ink, revealed_spans) >= MIN_CONTRAST["digits"]
    ))
    if not digit_inks or (digit_mode == "multicolor" and len(digit_inks) < 2):
        return None, "digit_contrast"
    if digit_mode == "monochrome":
        digits = (rng.choice(digit_inks),) * 8
    else:
        # Give each value a fixed color and allow repeats when few inks qualify.
        distinct = rng.sample(digit_inks, 2)
        digits = (*distinct, *rng.choices(digit_inks, k=6))

    markers = [ink for ink in ink_colors if ink_contrast(ink, covered_spans) >= MIN_CONTRAST["question_mark"]]
    if not markers:
        return None, "question_mark_contrast"
    explosion_y = min(.90, max(.025, luminance(revealed) + rng.uniform(-.035, .035)))
    explosion = _color_at_luminance(rng.uniform(-.075, .085) % 1, rng.uniform(.70, .95), explosion_y)
    if separation(explosion, revealed) < MIN_EXPLOSION_SEPARATION:
        return None, "explosion_separation"
    mine_candidates = [
        ink for ink in ink_colors
        if ink_contrast(ink, revealed_spans + [(luminance(explosion),) * 2]) >= MIN_CONTRAST["mine_body"]
    ]
    if not mine_candidates:
        return None, "mine_contrast"
    mine = rng.choice(mine_candidates)
    cross_candidates = _ink_candidates(rng, (.055, .10, .16, .23, .32, .43, .56, .71))
    crosses = [ink for ink in cross_candidates
               if ink_contrast(ink, revealed_spans + [(luminance(mine),) * 2]) >= MIN_CONTRAST["wrong_flag_cross"]]
    if not crosses:
        return None, "wrong_flag_contrast"

    flag_colors = _ink_candidates(rng, (.009, .91))
    if rng.random() < .5:
        flag_colors.reverse()
    palette = {
        **base, "question_mark": rng.choice(markers), "flag_fill": flag_colors[0], "flag_ink": flag_colors[1],
        "mine_body": mine, "exploded_fill": explosion, "wrong_flag_cross": rng.choice(crosses),
    }
    contrast_scores = readability(style, surfaces, palette, digits)
    if any(contrast_scores[name] < threshold for name, threshold in MIN_CONTRAST.items()):
        return None, "symbol_contrast"
    return (palette, digits), None


def sample_palette(
    style: str, seed: int, relationship: str, config: StrongPaletteConfig, *, digit_mode: str | None = None,
) -> StrongPalette:
    """Sample one board palette, keeping the relationship and digit mode fixed on retries."""
    if style not in STYLES or relationship not in PALETTE_RELATIONSHIPS:
        raise ValueError("unsupported style or strong palette relationship")
    rng = Random(f"strong-palette:{seed}")
    drawn_mode = rng.choices(tuple(DIGIT_PALETTE_MODES),
                            [config.digit_mode_weights[name] for name in DIGIT_PALETTE_MODES])[0]
    mode = drawn_mode if digit_mode is None else digit_mode
    if mode not in DIGIT_PALETTE_MODES:
        raise ValueError("unsupported digit palette mode")

    reasons = Counter()
    for candidates in range(1, config.max_candidates + 1):
        result, reason = _candidate(rng, style, relationship, mode)
        if result is not None:
            palette, digits = result
            return StrongPalette(palette, digits, {
                "version": PALETTE_VERSION, "requested_relationship": relationship,
                "realized_relationship": surface_relationship(palette["covered"], palette["revealed"]),
                "digit_mode": mode, "candidates": candidates,
                **measure_palette(palette["covered"], palette["revealed"]),
            })
        reasons[reason] += 1
    raise PaletteSamplingError(relationship, mode, config.max_candidates, reasons)
