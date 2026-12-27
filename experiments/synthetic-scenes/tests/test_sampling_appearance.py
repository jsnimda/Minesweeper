"""Integration contract for composed appearance sampling."""
from copy import deepcopy
from dataclasses import asdict
import json
import hashlib
from random import Random
from types import SimpleNamespace

import pytest

from synthetic_scenes.sampling.appearance import appearance as sampler
from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, pool_families
from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.schema import GameAppearance


STYLES = ("classic", "windows7", "microsoft", "google", "flat", "rounded")
ROLES = ("background", "covered", "revealed", "flag_fill", "flag_ink", "mine_body",
         "question_mark", "exploded_fill", "wrong_flag_cross")


def policy_for(style, mode, **kwargs):
    return AppearancePolicy(style={"board_style_weights": {style: 1},
                                   "appearance_mode_weights": {mode: 1}}, **kwargs)


def faces_for(pool):
    return {family: (False, True) for group in FONT_POOL_ELIGIBILITY[pool]
            for family in pool_families(group, "sans_serif")}


@pytest.fixture
def palette_stub(monkeypatch):
    colors = {role: ((index, index + 1, index + 2),) for index, role in enumerate(ROLES)}
    colors["digit"] = tuple((index, 0, 255) for index in range(8))
    calls = []

    def generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(colors=colors, colorfulness="neutral")

    monkeypatch.setattr(sampler, "sample_color_palette", generate)
    return calls


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mode", ["default", "mixed"])
def test_renderer_schema_and_provenance(style, mode, palette_stub):
    policy = policy_for(style, mode, font={"font_category_weights": {"sans_serif": 1}})
    before = deepcopy(policy)
    result = sampler.sample_appearance(Random(12), split="train", faces=faces_for("training"), policy=policy)
    assert policy == before
    assert result["metadata"]["appearance_mode"] == mode
    assert "cell_size" not in result["appearance"] and "zoom" not in result["appearance"]
    validated = GameAppearance.model_validate({**result["appearance"], "cell_size": 24, "zoom": 1.0})
    assert ("theme" in result["appearance"]) == (style == "windows7")
    if style != "windows7":
        assert validated.theme == "default"
    json.dumps(result)
    if style == "windows7":
        assert validated.windows7_covered_shadow is True
        assert "windows7_covered_shadow" not in result["appearance"]
    if style == "microsoft":
        assert validated.microsoft_elevation is True
        assert "microsoft_elevation" not in result["appearance"]
    if mode == "default":
        assert set(result["appearance"]) == ({"style", "theme", "mine_variant"} if style == "windows7" else {"style"})
        assert result["metadata"]["color_mode"] is None
        assert not palette_stub
    else:
        assert "flag_design" in result["appearance"]
        assert "mine_design" in result["appearance"]
        assert result["appearance"]["region_background"] == "#000102"
        assert result["appearance"]["palette_override"]["covered"] == "#010203"
        assert result["appearance"]["palette_override"]["wrong_flag_cross"] == "#08090a"
        assert result["appearance"]["digit_palette"] == [f"#{i:02x}00ff" for i in range(8)]
        assert result["metadata"]["colorfulness"] == "neutral"


@pytest.mark.parametrize("theme", ["blue", "green"])
@pytest.mark.parametrize("variant", ["classic", "flower"])
def test_windows_default_selections(theme, variant):
    policy = AppearancePolicy(style={"appearance_mode_weights": {"default": 1},
                                      "board_style_weights": {"windows7": 1},
                                      "windows7_theme_weights": {theme: 1}},
                              mine={"windows7_mine_variant_weights": {variant: 1}})
    result = sampler.sample_appearance(Random(7), split="test", faces=None, policy=policy)
    assert result["appearance"] == {"style": "windows7", "theme": theme, "mine_variant": variant}
    GameAppearance.model_validate(result["appearance"])


@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_overrides_split_and_reproducibility(split, pool, palette_stub):
    policy = policy_for("flat", "mixed", color={"color_mode_weights": {"dark": 1}},
                        font={"font_category_weights": {"sans_serif": 1}, "font_scale_range": (.7, .7)})
    faces = faces_for(pool)
    first = sampler.sample_appearance(Random(99), split=split, faces=faces, policy=policy)
    second = sampler.sample_appearance(Random(99), split=split, faces=faces, policy=policy)
    assert first == second
    assert first["appearance"]["font_family"] in faces
    assert first["appearance"]["font_scale"] == .7
    assert first["metadata"]["color_mode"] == "dark"
    assert all(call["policy"] is policy.color and call["mode"] == "dark" for call in palette_stub)
    with pytest.raises(ValueError, match="Missing prepared"):
        sampler.sample_appearance(Random(99), split=split, faces={}, policy=policy)


def test_palette_failure_propagates(monkeypatch):
    error = RuntimeError("palette failure")
    def fail(**kwargs):
        raise error
    monkeypatch.setattr(sampler, "sample_color_palette", fail)
    with pytest.raises(RuntimeError) as caught:
        sampler.sample_appearance(Random(1), split="train", faces={}, policy=policy_for("classic", "mixed"))
    assert caught.value is error


def test_real_palette_integration():
    policy = policy_for("classic", "mixed", font={"font_category_weights": {"sans_serif": 1}})
    result = sampler.sample_appearance(Random(42), split="train", faces=faces_for("training"), policy=policy)
    GameAppearance.model_validate(result["appearance"])
    assert result["metadata"]["color_mode"] in ("light", "dark")
    assert result["metadata"]["colorfulness"] in policy.color.surface_colorfulness_distribution
    json.dumps(result)


@pytest.mark.usefixtures('prepared_fonts')
@pytest.mark.parametrize('color_mode', ['light', 'dark'])
def test_classic_mixed_shared_surface_reaches_renderer(color_mode):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    policy = policy_for('classic', 'mixed', font={'font_category_weights': {'sans_serif': 1}},
                        color={'color_mode_weights': {color_mode: 1}})
    result = sampler.sample_appearance(Random(12), split='train', faces=faces_for('training'), policy=policy)
    appearance = result['appearance']
    shared = appearance['region_background']
    assert appearance['palette_override']['covered'] == appearance['palette_override']['revealed'] == shared
    _, annotation = render_board(generate_game(), **appearance)
    surfaces = annotation['style_parameters']['effective_palette']['surfaces']
    assert surfaces['covered_face'] == surfaces['revealed_face'] == shared
    assert surfaces['covered_highlight'] != surfaces['covered_edge']
    assert surfaces['revealed_edge'] != shared


@pytest.mark.parametrize("factory", [AppearancePolicy.safe, AppearancePolicy.extended])
def test_named_appearance_ownership_and_serialization(factory):
    policy = factory()
    other = factory()
    default = AppearancePolicy()
    safe = factory == AppearancePolicy.safe
    assert policy.style.appearance_mode_weights == {"default": 50 if safe else 15, "mixed": 50 if safe else 85}
    assert policy.color == (default.color.safe() if safe else default.color.extended())
    assert policy.font == (default.font.safe() if safe else default.font.extended())
    for name in ("surface", "flag", "mine", "padding"):
        assert getattr(policy, name) == getattr(default, name)
    assert AppearancePolicy(**json.loads(json.dumps(asdict(policy)))) == policy
    policy.style.board_style_weights.clear()
    policy.font.font_category_weights.clear()
    assert other == factory()
    assert default.font == AppearancePolicy.extended().font
    assert default.style == AppearancePolicy.extended().style


@pytest.mark.parametrize("seed,expected", [
    (12, "a37ca9c8c33bc2510f915d840eda65a7d32caa8240b9c73b7acfc48731d536d9"),
    (42, "db9d983e0da0438cb9ad150fc4b6cde7380c04172f5e74363f2e7d93e3c801aa"),
    (77, "cb84e1d8919f3dd50fe0930db9df465062a6d3acc6df64c377fee962eddee529"),
])
def test_legacy_appearance_and_metadata(seed, expected):
    policy = policy_for("classic", "mixed", font={"font_category_weights": {"sans_serif": 1}})
    saved = json.loads(json.dumps(asdict(policy)))
    del saved["color"]["foreground_ranges"]
    del saved["color"]["challenging_foreground_min_contrast"]
    for current in (policy, AppearancePolicy(**saved)):
        result = sampler.sample_appearance(Random(seed), split="train", faces=faces_for("training"), policy=current)
        assert hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest() == expected


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mode", ["default", "mixed"])
def test_safe_resolved_typography(style, mode, palette_stub):
    font = AppearancePolicy.safe().font
    policy = policy_for(style, mode, font=font)
    faces = {family: (False, True) for category, weight in font.font_category_weights.items() if weight
             for pool in FONT_POOL_ELIGIBILITY["training"] for family in pool_families(pool, category)}
    result = sampler.sample_appearance(Random(12), split="train", faces=faces, policy=policy)
    resolved = GameAppearance.model_validate({**result["appearance"], "cell_size": 24, "zoom": 1.0})
    assert resolved.font_family in faces
    assert 0.60 <= resolved.font_scale <= 0.80
    assert (resolved.font_sx, resolved.font_sy, resolved.font_dx, resolved.font_dy) == (1.0, 1.0, 0.0, 0.0)
