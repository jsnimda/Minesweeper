from dataclasses import replace
import json

import pytest

from cell_recognition.dataset.palette_policy import (
    MAX_SIMILAR_LUMINANCE_GAP, MIN_CONTRAST, MIN_GOOGLE_PARITY_SEPARATION, MIN_ORDERED_LUMINANCE_GAP,
    MIN_SURFACE_SEPARATION, ink_contrast, luminance, readability, rgb_channels, separation, surface_relationship,
    validate_palette_record,
)
from cell_recognition.dataset.sampling_config import PALETTE_RELATIONSHIPS, STYLES, StrongPaletteConfig, preset

pytest.importorskip("synthetic_scenes", reason="install the development dependencies with uv sync")

from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.renderer import STYLES as RENDERERS

from cell_recognition.dataset import generator, palette_sampler, validate_dataset
from cell_recognition.dataset.sampler import plan_render, sample_request


@pytest.mark.parametrize("style", STYLES)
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


def _strong_config(**overrides):
    settings = dict(train=1, val=0, test=0, targeted_fraction=0, pitch_bins=((16, 16, 1),),
                    appearance_weights=dict(faithful=0, moderate=0, strong=1),
                    status_weights=dict(new=1, active=0, won=0, lost=0),
                    style_weights=dict(classic=1, windows7=0, microsoft=0, google=0),
                    strong_palette=StrongPaletteConfig(
                        relationship_weights=dict(covered_darker=0, covered_brighter=0, similar_chromatic=1),
                        digit_mode_weights=dict(monochrome=0, multicolor=1),
                    ))
    return preset("smoke", **(settings | overrides))


def test_strong_relationship_draw_does_not_change_unrelated_board_choices():
    strong = _strong_config()
    faithful = replace(strong, appearance_weights=dict(faithful=1, moderate=0, strong=0))
    for attempt in (0, 1):
        requested = sample_request(strong, "train", 0, attempt)
        baseline = sample_request(faithful, "train", 0, attempt)
        assert requested.palette_relationship == "similar_chromatic"
        assert replace(requested, appearance_policy="faithful", palette_relationship=None) == baseline


def test_candidate_budget_and_board_attempt_budget_are_distinct(tmp_path, monkeypatch):
    calls = []

    def reject(rng, style, relationship, mode):
        calls.append((relationship, mode))
        return None, "test_infeasibility"

    def unexpected_render(*args, **kwargs):
        pytest.fail("an exhausted palette must not reach the renderer")

    monkeypatch.setattr(palette_sampler, "_candidate", reject)
    monkeypatch.setattr(generator, "_render_board", unexpected_render)
    base = _strong_config()
    config = replace(base, max_attempts_per_sample=2, strong_palette=replace(base.strong_palette, max_candidates=3))
    with pytest.raises(generator.GenerationExhaustedError, match="exhausted 3 palette candidates"):
        generator.generate_dataset(tmp_path / "failed", config)
    assert calls == [("similar_chromatic", "multicolor")] * 6
    recorded = json.loads((tmp_path / "failed" / "generation_report.json").read_text())
    train = recorded["splits"]["train"]
    assert train["attempts"] == 2 and train["palette_candidates"]["total"] == 6
    assert train["rejection_reasons"] == {"palette_infeasible": 2}
    assert train["board_distributions"]["rejected"]["requested_palette_relationship"] == {"similar_chromatic": 2}


def test_strong_export_retains_geometry_and_has_independently_validated_provenance(tmp_path):
    config = _strong_config()
    destination = tmp_path / "strong"
    report = generator.generate_dataset(destination, config)
    annotation_path = destination / "train" / "000000" / "annotation.json"
    annotation = json.loads(annotation_path.read_text())
    record = annotation["provenance"]["strong_palette"]
    parameters = annotation["source"]["rendering"]["style_parameters"]
    assert record["digit_mode"] == "multicolor"
    assert len(set(parameters["digit_palette"])) > 1
    assert record["requested_relationship"] == record["realized_relationship"] == "similar_chromatic"
    validate_palette_record(record, "classic", parameters)

    request = sample_request(config, "train", 0, 0)
    faithful = replace(request, appearance_policy="faithful", palette_relationship=None)
    _, baseline = generator._render_board(faithful, plan_render(faithful, config))
    source = annotation["source"]
    for key in ("x_edges", "y_edges", "rows", "columns", "board_id", "game_state_id", "cell_states", "opened_surfaces"):
        assert source[key] == baseline[key]
    checked = validate_dataset(destination, level="extraction", output_height=3, output_width=3)
    assert checked["valid"] and checked["generation_report"]["status"] == "matched"
    strata = checked["statistics"]["strata"]
    assert strata["appearance_policy"]["strong"]["boards"] == 1
    assert strata["palette_relationship"]["similar_chromatic"]["boards"] == 1
    accepted = report["splits"]["train"]["board_distributions"]["accepted"]
    assert accepted["digit_palette_mode"] == {"multicolor": 1}
    assert accepted["requested_palette_relationship"] == accepted["realized_palette_relationship"] == {"similar_chromatic": 1}

    record["covered_luminance"] = 0.
    annotation_path.write_text(json.dumps(annotation))
    invalid = validate_dataset(destination, level="metadata")
    assert not invalid["valid"] and "covered_luminance" in invalid["errors"][0]["message"]
