from dataclasses import asdict
import json
from random import Random
from types import SimpleNamespace

import pytest

from synthetic_scenes.color.palette import Diagnostics, SearchBudget
from synthetic_scenes.sampling.appearance import color
from synthetic_scenes.sampling.appearance.flag import sample_flag
from synthetic_scenes.sampling.appearance.mine import sample_mine
from synthetic_scenes.sampling.appearance.style import sample_style
from synthetic_scenes.sampling.appearance.surface import sample_surface
from synthetic_scenes.sampling.constants.appearance import color as defaults
from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling.policies.appearance.color import ColorPolicy
from synthetic_scenes.sampling.policies.appearance.font import FontPolicy
from synthetic_scenes.sampling.policies.appearance.flag import FlagPolicy
from synthetic_scenes.sampling.policies.appearance.mine import MinePolicy
from synthetic_scenes.sampling.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling.policies.appearance.surface import SurfacePolicy
from synthetic_scenes.sampling.policy import SamplingPolicy


def test_defaults_and_independent_copies():
    first, second = AppearancePolicy(), AppearancePolicy()
    assert first.color.budget == SearchBudget(candidate_pool_size=64, candidate_batch_size=96,
                                               generation_attempts=4096, search_steps=500, pool_retries=3)
    assert first.color.color_mode_weights == defaults.COLOR_MODE_WEIGHTS
    for component, field, choice in (("flag", "flag_design_weights", "classic"), ("mine", "mine_design_weights", "classic")):
        weights = {choice: 1}
        component_policy = (FlagPolicy if component == "flag" else MinePolicy)(**{field: weights})
        composed = AppearancePolicy(**{component: component_policy})
        weights[choice] = 2
        getattr(component_policy, field)[choice] = 3
        assert getattr(getattr(composed, component), field) == {choice: 1}
        getattr(getattr(first, component), field)[choice] = 0
        assert getattr(getattr(second, component), field)[choice] > 0
    first.font.font_category_weights["pixel"] = 0
    assert second.font.font_category_weights["pixel"] == 20
    font_weights = {"pixel": 1}
    font_policy = FontPolicy(font_category_weights=font_weights)
    composed_font = AppearancePolicy(font=font_policy)
    font_weights["pixel"] = 2
    font_policy.font_category_weights["pixel"] = 3
    assert composed_font.font.font_category_weights == {"pixel": 1}
    first.style.board_style_weights["flat"] = 0
    first.color.surface_colorfulness_distribution["neutral"]["relative_chroma"] = (0, .01)
    assert second.style.board_style_weights["flat"] == 10
    assert second.color.surface_colorfulness_distribution["neutral"]["relative_chroma"] == (0, .10)
    weights = {"classic": 1}
    policy = StylePolicy(board_style_weights=weights)
    weights["classic"] = 2
    assert policy.board_style_weights["classic"] == 1
    supplied = ColorPolicy()
    composed = AppearancePolicy(color=supplied)
    supplied.color_mode_weights["light"] = 0
    assert composed.color.color_mode_weights["light"] == 80


def test_overrides_are_used():
    style = StylePolicy(appearance_mode_weights={"mixed": 1}, board_style_weights={"windows7": 1},
                        windows7_theme_weights={"green": 1})
    assert sample_style(Random(1), policy=style) == {"mode": "mixed", "style": "windows7", "theme": "green"}
    surface = SurfacePolicy(microsoft_elevation_variation_probability=1,
                            microsoft_elevation_ratio_range=(.07, .07), microsoft_gap_variation_probability=0)
    assert sample_surface(Random(2), style="microsoft", mode="mixed", policy=surface) == {
        "microsoft_elevation_ratio": .07}
    assert sample_surface(Random(2), style="microsoft", mode="default", policy=surface) == {}


def test_json_round_trip_preserves_draws(monkeypatch):
    original = AppearancePolicy()
    restored = AppearancePolicy(**json.loads(json.dumps(asdict(original), sort_keys=True)))
    assert asdict(original) == asdict(restored)
    def generate(**kwargs):
        return SimpleNamespace(colors={"covered": ((0, 0, 0),)}, measurements=(), diagnostics=Diagnostics(1, 0, 0, 0, 0, 0))
    monkeypatch.setattr(color, "generate_palette", generate)
    def draw(policy):
        rng = Random(14)
        return [(sample_style(rng, policy=policy.style),
                 sample_flag(rng, style="windows7", mode="mixed", policy=policy.flag),
                 sample_mine(rng, style="windows7", mode="mixed", policy=policy.mine),
                 color.sample_color_palette(rng=rng, style="classic", mode="light", policy=policy.color).colorfulness)
                for _ in range(100)]
    assert draw(original) == draw(restored)


@pytest.mark.parametrize("minimum", [None, 1.75])
def test_saved_background_revealed_contrast_round_trip(minimum):
    snapshot = SamplingPolicy().to_dict()
    snapshot["appearance"]["color"]["min_background_revealed_contrast"] = minimum
    saved = json.loads(json.dumps(snapshot))
    restored = SamplingPolicy.from_dict(saved)
    assert restored.appearance.color.min_background_revealed_contrast == minimum
    assert json.loads(json.dumps(restored.to_dict())) == saved
    constraints = color.build_color_constraints(mode="light", policy=restored.appearance.color)
    matches = [c for c in constraints if getattr(c, "first", None) == "background"
               and getattr(c, "second", None) == "revealed"]
    assert len(matches) == (0 if minimum is None else 1)
    if minimum is not None:
        assert matches[0].min_ratio == minimum


@pytest.mark.parametrize("factory", [
    lambda: StylePolicy(board_style_weights={"unknown": 1}),
    lambda: StylePolicy(appearance_mode_weights={"default": 0}),
    lambda: SurfacePolicy(flat_border_variation_probability=1.1),
    lambda: SurfacePolicy(flat_border_ratio_range=(0, .1)),
    lambda: ColorPolicy(color_mode_weights={"other": 1}),
    lambda: ColorPolicy(foreground_lightness_range=(.9, .1)),
    lambda: ColorPolicy(min_foreground_contrast=22),
    lambda: ColorPolicy(budget=SearchBudget(search_steps=0)),
    lambda: ColorPolicy(surface_colorfulness_distribution={}),
    lambda: AppearancePolicy(style="bad"),
    lambda: AppearancePolicy(font="bad"),
    lambda: AppearancePolicy(flag="bad"),
    lambda: AppearancePolicy(mine="bad"),
])
def test_invalid_policy(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("policy, field, value", [
    (StylePolicy(), "board_style_weights", {"flat": 1}),
    (SurfacePolicy(), "microsoft_elevation_variation_probability", 1),
    (ColorPolicy(), "min_foreground_contrast", 3),
    (AppearancePolicy(), "style", StylePolicy()),
    (FontPolicy(), "font_bold_probability", 1),
    (FlagPolicy(), "flag_flip_probability", 1),
    (MinePolicy(), "mine_flip_probability", 1),
    (AppearancePolicy(), "flag", FlagPolicy()),
    (AppearancePolicy(), "mine", MinePolicy()),
    (AppearancePolicy(), "font", FontPolicy()),
])
def test_policy_attributes_are_frozen(policy, field, value):
    from dataclasses import FrozenInstanceError

    with pytest.raises(FrozenInstanceError):
        setattr(policy, field, value)


def test_replace_validates_and_copies_customizations():
    from dataclasses import replace

    original = AppearancePolicy()
    weights = {"flat": 1}
    updated_style = replace(original.style, board_style_weights=weights)
    updated = replace(original, style=updated_style)
    weights["flat"] = 2
    updated_style.board_style_weights["flat"] = 3
    assert updated.style.board_style_weights == {"flat": 1}
    assert original.style.board_style_weights["flat"] == 10
    assert replace(original.surface, rounded_gap_ratio_range=[.1, .2]).rounded_gap_ratio_range == (.1, .2)
    assert replace(original.color, min_digit_distance=.05).min_digit_distance == .05
    with pytest.raises(ValueError):
        replace(original.surface, microsoft_elevation_variation_probability=2)
    with pytest.raises(ValueError):
        replace(original.color, min_foreground_contrast=22)
    with pytest.raises(ValueError):
        replace(original.style, board_style_weights={"unknown": 1})


@pytest.mark.parametrize("appearance", [AppearancePolicy(), AppearancePolicy.safe(), AppearancePolicy.extended()])
def test_color_policy_round_trip(appearance):
    policy = SamplingPolicy(appearance=appearance)
    saved = json.loads(json.dumps(policy.to_dict()))
    color = saved["appearance"]["color"]
    assert color["foreground_ranges"] == json.loads(json.dumps(appearance.color.foreground_ranges))
    assert SamplingPolicy.from_dict(saved) == policy
    assert SamplingPolicy().appearance == AppearancePolicy.extended()


def test_mine_policy_presets_and_serialization():
    weights = {"classic": 40, "circle": 20, "shaded": 15, "flower": 15, "cartoon_bomb": 10, "asterisk": 10}
    assert MinePolicy.extended().mine_design_weights == weights
    assert MinePolicy.safe().mine_design_weights == {**weights, "asterisk": 0}
    assert MinePolicy() == MinePolicy.extended()
    assert AppearancePolicy() == AppearancePolicy.extended()
    assert AppearancePolicy.safe().mine == MinePolicy.safe()
    assert AppearancePolicy.extended().mine == MinePolicy.extended()
    custom = AppearancePolicy(font=FontPolicy.safe(), mine={"mine_design_weights": {"asterisk": 1}})
    for policy in (AppearancePolicy.safe(), AppearancePolicy.extended(), custom):
        assert AppearancePolicy(**json.loads(json.dumps(asdict(policy)))) == policy
    assert sample_mine(Random(1), style="classic", mode="mixed", policy=custom.mine) == {"mine_design": "asterisk"}
    with pytest.raises(ValueError, match="mine_design_weights"):
        MinePolicy(mine_design_weights={"unknown": 1})
