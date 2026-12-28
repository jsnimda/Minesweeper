"""Integration contract for composed appearance sampling."""
from copy import deepcopy
from dataclasses import asdict
import json
from random import Random
from types import SimpleNamespace

import pytest

from synthetic_scenes.sampling.appearance import appearance as sampler
from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, pool_families
from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.schema import GameAppearance


STYLES = ("classic", "windows7", "microsoft", "google", "flat", "rounded")
ROLES = ("background", "covered", "revealed", "flag_fill", "flag_ink", "mine_body",
         "question_mark", "exploded_fill", "wrong_flag_cross", "starting_marker")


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
    assert policy.style.appearance_mode_weights == {"default": 20, "mixed": 80}
    assert policy.color == (default.color.safe() if safe else default.color.extended())
    assert policy.font == (default.font.safe() if safe else default.font.extended())
    assert policy.mine == (default.mine.safe() if safe else default.mine.extended())
    for name in ("surface", "flag", "padding", "cross"):
        assert getattr(policy, name) == getattr(default, name)
    assert AppearancePolicy(**json.loads(json.dumps(asdict(policy)))) == policy
    policy.style.board_style_weights.clear()
    policy.font.font_category_weights.clear()
    assert other == factory()
    assert default.font == AppearancePolicy.extended().font
    assert default.style == AppearancePolicy.extended().style


@pytest.mark.parametrize("seed", [12, 42, 77])
def test_current_appearance_and_metadata(seed):
    policy = policy_for("classic", "mixed", font={"font_category_weights": {"sans_serif": 1}})
    restored = AppearancePolicy(**json.loads(json.dumps(asdict(policy))))
    options = dict(split="train", faces=faces_for("training"))
    assert sampler.sample_appearance(Random(seed), policy=policy, **options) == (
        sampler.sample_appearance(Random(seed), policy=restored, **options)
    )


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


def test_cross_sampling_audit():
    from collections import Counter
    from synthetic_scenes.sampling.appearance.cross import sample_crosses

    policy = AppearancePolicy.safe().cross
    assert policy == AppearancePolicy.extended().cross
    assert policy.cross_cap_weights == {"round": 60, "flat": 40}
    rng = Random(42)
    samples = [sample_crosses(rng, policy=policy) for _ in range(20000)]
    for role in ("starting_marker", "wrong_flag"):
        counts = Counter(row[role + "_cap"] for row in samples)
        print(role, counts)
        assert set(counts) == set(policy.cross_cap_weights)
        for cap, weight in policy.cross_cap_weights.items():
            assert counts[cap] / len(samples) == pytest.approx(weight / 100, abs=.015)
        for parameter in ("span", "thickness"):
            key = f"{role}_{parameter}"
            low, high = getattr(policy, key + "_range")
            values = [row[key] for row in samples]
            print(key, min(values), max(values))
            assert low <= min(values) <= max(values) <= high
            assert sum(values) / len(values) == pytest.approx((low + high) / 2, abs=.001)
    assert any(row["starting_marker_cap"] != row["wrong_flag_cap"] for row in samples)
    assert samples[0] == sample_crosses(Random(42), policy=policy)
    assert samples[0]["min_cross_stroke_width"] == 1
    appearance = GameAppearance(**samples[0])
    assert GameAppearance.model_validate_json(appearance.model_dump_json()) == appearance


@pytest.mark.parametrize("fields", [
    {"starting_marker_span": float("nan")}, {"wrong_flag_thickness": float("inf")},
    {"wrong_flag_cap": "butt"}, {"min_cross_stroke_width": -1},
    {"wrong_flag_span": .84, "wrong_flag_cap": "square", "min_cross_stroke_width": 1},
])
def test_invalid_cross_geometry(fields):
    with pytest.raises(ValueError):
        GameAppearance(**fields)


@pytest.mark.parametrize("fields", [
    {"starting_marker_span_range": (.6, .4)}, {"wrong_flag_thickness_range": (0, .1)},
    {"cross_cap_weights": {"butt": 1}}, {"wrong_flag_span_range": (.6, .9)},
    {"min_cross_stroke_width": float("inf")}, {"min_cross_stroke_width": -1},
    {"min_cross_stroke_width": 0, "starting_marker_span_range": (.90, .90),
     "starting_marker_thickness_range": (.05, .05), "cross_cap_weights": {"round": 1}},
])
def test_invalid_cross_policy(fields):
    with pytest.raises(ValueError):
        AppearancePolicy(cross=fields)


def test_custom_square_caps_and_wrong_flag_minimum():
    from synthetic_scenes.sampling.appearance.cross import sample_crosses

    policy = AppearancePolicy(cross={
        "cross_cap_weights": {"square": 1}, "min_cross_stroke_width": 0,
        "wrong_flag_span_range": (.90, .90), "wrong_flag_thickness_range": (.05, .05),
    }).cross
    appearance = GameAppearance(**sample_crosses(Random(42), policy=policy))
    assert appearance.starting_marker_cap == appearance.wrong_flag_cap == "square"


def test_cross_extremes():
    from itertools import product
    import skia
    from synthetic_scenes.minesweeper import renderer

    policy = AppearancePolicy.safe().cross
    for role in ("starting_marker", "wrong_flag"):
        for span, thickness, cap, size in product(
            getattr(policy, role + "_span_range"), getattr(policy, role + "_thickness_range"),
            ("round", "flat", "square"), (8, 10, 12, 16, 24, 32, 48, 64),
        ):
            options = {role + "_span": span, role + "_thickness": thickness, role + "_cap": cap,
                       "min_cross_stroke_width": 1.0}
            GameAppearance(**options)
            surface = skia.Surface(size + 4, size + 4)
            canvas = surface.getCanvas()
            canvas.clear(skia.ColorTRANSPARENT)
            renderer.draw_cross(canvas, 2, 2, size, "#ff0000", span=span,
                                thickness=max(1, size * thickness),
                                cap={"flat": skia.Paint.kButt_Cap, "round": skia.Paint.kRound_Cap,
                                     "square": skia.Paint.kSquare_Cap}[cap])
            pixels = surface.makeImageSnapshot().toarray()
            assert not pixels[:2].any() and not pixels[-2:].any()
            assert not pixels[:, :2].any() and not pixels[:, -2:].any()


def test_board_crosses_and_defaults(monkeypatch):
    from synthetic_scenes.minesweeper import renderer

    calls = []
    original = renderer.draw_cross

    def record(*args, **kwargs):
        calls.append(kwargs)
        original(*args, **kwargs)

    monkeypatch.setattr(renderer, "draw_cross", record)
    hidden, wrong = renderer.CellState.HIDDEN, renderer.CellState.WRONG_FLAG
    board = dict(visible_cells=[[hidden, hidden, wrong, wrong]],
                 starting_markers=[[True, True, False, False]], cell_size=8, mine_design="asterisk")
    default, _ = renderer.render_board(None, **board)
    assert calls[0] == calls[1] and calls[2] == calls[3]
    assert calls[0]["span"] == .46 and calls[0]["thickness"] == 1.12
    assert calls[2]["span"] == .60 and calls[2]["thickness"] == .52
    calls.clear()
    mixed, metadata = renderer.render_board(None, **board, starting_marker_span=.4, starting_marker_thickness=.1,
                                     wrong_flag_span=.75, wrong_flag_thickness=.08,
                                     wrong_flag_cap="flat", min_cross_stroke_width=1.)
    assert calls[0] == calls[1] and calls[2] == calls[3]
    assert calls[0]["thickness"] == calls[2]["thickness"] == 1
    assert calls[0]["cap"] != calls[2]["cap"]
    parameters = metadata["style_parameters"]
    assert parameters["wrong_flag_stroke_width"] == parameters["starting_marker_stroke_width"] == 1
    assert parameters["wrong_flag_cap"] == "flat"
    assert mixed.tobytes() != default.tobytes()


def test_crosses_independent_of_color_draws(palette_stub, monkeypatch):
    policy = policy_for("classic", "mixed", font={"font_category_weights": {"sans_serif": 1}})
    options = dict(split="train", policy=policy, faces=faces_for("training"))
    first = sampler.sample_appearance(Random(42), **options)["appearance"]
    palette = sampler.sample_color_palette

    def extra_draws(**kwargs):
        kwargs["rng"].random()
        return palette(**kwargs)

    monkeypatch.setattr(sampler, "sample_color_palette", extra_draws)
    second = sampler.sample_appearance(Random(42), **options)["appearance"]
    for role in ("starting_marker", "wrong_flag"):
        for parameter in ("span", "thickness", "cap"):
            key = f"{role}_{parameter}"
            assert first[key] == second[key]


@pytest.mark.parametrize("policy", [AppearancePolicy.safe(), AppearancePolicy.extended()])
def test_mixed_mine_eligibility(policy, palette_stub):
    rng = Random(420)
    designs = set()
    for _ in range(500):
        result = sampler.sample_appearance(rng, split="train", policy=policy)
        appearance = result["appearance"]
        if result["metadata"]["appearance_mode"] == "default":
            assert "mine_design" not in appearance
        else:
            designs.add(appearance["mine_design"])
    assert designs == {design for design, weight in policy.mine.mine_design_weights.items() if weight}
