import pytest

from cell_recognition.dataset.palette_policy import (
    MAX_SIMILAR_LUMINANCE_GAP, MIN_CONTRAST, MIN_GOOGLE_PARITY_SEPARATION, MIN_ORDERED_LUMINANCE_GAP,
    MIN_SURFACE_SEPARATION, ink_contrast, luminance, readability, rgb_channels, separation, surface_relationship,
    validate_palette_record,
)
from cell_recognition.dataset.sampling_config import LEGACY_STYLES, PALETTE_RELATIONSHIPS, StrongPaletteConfig

pytest.importorskip("synthetic_scenes", reason="install the development dependencies with uv sync")

from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.renderer import STYLES as RENDERERS

import legacy_palette_sampler as palette_sampler


@pytest.mark.parametrize("style", LEGACY_STYLES)
@pytest.mark.parametrize("relationship", PALETTE_RELATIONSHIPS)
@pytest.mark.parametrize("mode", ["monochrome", "multicolor"])
def test_sampled_palette_satisfies_surface_and_glyph_constraints(style, relationship, mode):
    policy = StrongPaletteConfig()
    sampled = palette_sampler.sample_palette(style, 42, relationship, policy, digit_mode=mode)
    palette, digits = sampled.override, sampled.digit_palette
    surfaces = RENDERERS[style].resolve_palette(BoardPalette.model_validate(palette))
    covered, revealed = palette["covered"], palette["revealed"]
    assert all(0 <= channel <= 1 for color in (*palette.values(), *digits) for channel in rgb_channels(color))
    assert surface_relationship(covered, revealed) == relationship
    assert separation(covered, revealed) >= MIN_SURFACE_SEPARATION
    delta = luminance(covered) - luminance(revealed)
    if relationship == "similar_chromatic":
        assert abs(delta) <= MAX_SIMILAR_LUMINANCE_GAP
    elif relationship == "covered_darker":
        assert delta <= -MIN_ORDERED_LUMINANCE_GAP
    else:
        assert delta >= MIN_ORDERED_LUMINANCE_GAP
    assert (len(set(digits)) == 1) == (mode == "monochrome")
    assert len(digits) == 8 and 1 <= sampled.candidates <= policy.max_candidates
    scores = readability(style, surfaces, palette, digits)
    assert all(scores[name] >= threshold for name, threshold in MIN_CONTRAST.items())
    if style == "google":
        assert all(len(set(surfaces[role])) == 2 for role in ("covered", "revealed"))
        assert min(separation(a, b) for a in surfaces["covered"] for b in surfaces["revealed"]) >= (
            MIN_GOOGLE_PARITY_SEPARATION
        )
    if style == "microsoft":
        assert surfaces["flag_center"] != surfaces["flag_rim"]


def test_palette_is_deterministic_with_reordered_policy_keys():
    config = StrongPaletteConfig()
    reordered = StrongPaletteConfig(relationship_weights=dict(reversed(tuple(config.relationship_weights.items()))),
                                    digit_mode_weights=dict(reversed(tuple(config.digit_mode_weights.items()))))
    choose = palette_sampler.choose_relationship
    assert choose(42, config) == choose(42, reordered)
    category = choose(42, config)
    assert palette_sampler.sample_palette("windows7", 42, category, config) == (
        palette_sampler.sample_palette("windows7", 42, category, reordered)
    )


def test_color_measures_use_linear_srgb_and_check_the_interior_of_a_luminance_span():
    assert luminance("#808080") == pytest.approx(.2158605)
    assert luminance("#ff0000") == pytest.approx(.2126)
    assert separation("#000000", "#ffffff") == 1
    assert ink_contrast("#808080", [(.1, .4)]) == 1
    with pytest.raises(ValueError, match="opaque sRGB"):
        rgb_channels("#ffffff00")


def test_legacy_strong_palette_requires_a_full_primary_pair():
    record = {'version': 'strong-srgb-v1', 'requested_relationship': 'covered_darker',
              'realized_relationship': 'covered_darker', 'digit_mode': 'monochrome', 'candidates': 1,
              'covered_luminance': .1, 'revealed_luminance': .5, 'surface_separation': .4}
    settings = {'palette_override': {'mine_body': '#123456'},
                'effective_palette': {'surfaces': None, 'symbol_overrides': {}},
                'digit_palette': ['#000000'] * 8}
    with pytest.raises(ValueError, match='malformed'):
        validate_palette_record(record, 'classic', settings)


@pytest.mark.parametrize('style', LEGACY_STYLES)
def test_legacy_strong_palette_validates_effective_colors_and_rejects_tampering(style):
    sampled = palette_sampler.sample_palette(style, 42, 'covered_darker', StrongPaletteConfig(),
                                             digit_mode='monochrome')
    palette = sampled.override
    symbols = {name: palette[name] for name in (
        'question_mark', 'flag_fill', 'flag_ink', 'mine_body', 'exploded_fill', 'wrong_flag_cross')}
    settings = {'palette_override': palette, 'digit_palette': sampled.digit_palette,
                'effective_palette': {
                    'surfaces': RENDERERS[style].resolve_palette(BoardPalette.model_validate(palette)),
                    'symbol_overrides': symbols.copy(), 'question_mark': symbols['question_mark']}}
    validate_palette_record(sampled.provenance, style, settings)
    settings['effective_palette']['symbol_overrides']['mine_body'] = '#123456'
    with pytest.raises(ValueError, match='symbol colors'):
        validate_palette_record(sampled.provenance, style, settings)


def test_legacy_palette_candidate_budget_is_bounded(monkeypatch):
    calls = []

    def reject(rng, style, relationship, mode):
        calls.append((relationship, mode))
        return None, "test_infeasibility"

    monkeypatch.setattr(palette_sampler, "_candidate", reject)
    config = StrongPaletteConfig(max_candidates=3)
    with pytest.raises(palette_sampler.PaletteSamplingError, match="exhausted 3 palette candidates"):
        palette_sampler.sample_palette("classic", 42, "similar_chromatic", config, digit_mode="multicolor")
    assert calls == [("similar_chromatic", "multicolor")] * 3
