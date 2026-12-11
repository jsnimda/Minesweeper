"""Numeric display configuration, sampling and shared rendering contracts."""
from dataclasses import asdict, replace
import json
from random import Random

import pytest

from synthetic_scenes.color.hex import hex_contrast_ratio, mix_rgb
from synthetic_scenes.minesweeper.numeric_appearance import (
    NumericAppearance, container_insets, resolve_numeric_appearance,
)
from synthetic_scenes.minesweeper.numeric_typography import NumericTypography
from synthetic_scenes.minesweeper.seven_segment import SevenSegmentGeometry
from synthetic_scenes.sampling.appearance.numeric import sample_numeric_appearance
from synthetic_scenes.sampling.policies.game_ui import GameUIPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.schema import GameAppearance


STYLES = ("classic", "windows7", "microsoft", "google", "flat", "rounded")
BASE = NumericAppearance("#FFFFFF", "#111111")


@pytest.mark.parametrize("field,value", [
    ("foreground", "red"), ("background", "#EEEEEE"),
    ("inactive_visibility", -.01), ("inactive_visibility", .41),
    ("inactive_visibility", True), ("padding_x", -1), ("padding_y", 4.01),
    ("padding_x", float("nan")), ("border", 1),
    ("geometry", 1), ("typography", 1),
])
def test_invalid_appearance(field, value):
    with pytest.raises(ValueError):
        replace(BASE, **{field: value})


@pytest.mark.parametrize("alpha", [0., .1, .25, .4])
def test_inactive_color(alpha):
    appearance = replace(BASE, inactive_visibility=alpha)
    assert appearance.inactive_color == mix_rgb(BASE.background, BASE.foreground, alpha)
    if alpha == 0:
        assert appearance.inactive_color == BASE.background


def test_native_inactive_color_can_be_reproduced():
    appearance = NumericAppearance("#FF0000", "#080000", inactive_visibility=72 / 247)
    assert appearance.inactive_color == "#500000"


def test_style_compatibility_and_json_roundtrip():
    classic = replace(BASE, geometry=SevenSegmentGeometry(slant_degrees=15), inactive_visibility=.25)
    font = replace(BASE, typography=NumericTypography(font_family="Tinos"))
    for style, appearance in (("classic", classic), ("flat", font)):
        raw = json.loads(json.dumps(asdict(appearance)))
        assert resolve_numeric_appearance(raw, style) == appearance
        assert GameAppearance(style=style, numeric_appearance=raw).numeric_appearance == raw
    for style, appearance in (("classic", font), ("flat", classic)):
        with pytest.raises(ValueError):
            resolve_numeric_appearance(appearance, style)
        with pytest.raises(ValueError):
            GameAppearance(style=style, numeric_appearance=asdict(appearance))
    with pytest.raises(ValueError):
        replace(classic, typography=NumericTypography())


@pytest.mark.parametrize("zoom,expected", [(.25, (2, 2)), (1., (4, 5)), (2., (8, 10))])
def test_padding_and_border_insets(zoom, expected):
    assert container_insets(None, zoom) == (0, 0)
    assert container_insets(replace(BASE, padding_x=3, padding_y=4, border=True), zoom) == expected


@pytest.mark.parametrize("value", [-1, 1.01, True, float("nan"), "0.5"])
def test_invalid_policy(value):
    with pytest.raises(ValueError):
        GameUIPolicy(numeric_mixed_probability=value)


def test_policy_roundtrip_and_legacy_default():
    old = SamplingPolicy().to_dict()
    assert "numeric_mixed_probability" not in old["game_ui"]
    assert SamplingPolicy.from_dict(old).game_ui.numeric_mixed_probability == 0
    policy = SamplingPolicy(game_ui=GameUIPolicy(numeric_mixed_probability=.5))
    snapshot = json.loads(json.dumps(policy.to_dict()))
    assert SamplingPolicy.from_dict(snapshot) == policy
    assert sample_numeric_appearance(game_seed=1, style="classic", split="train", policy=SamplingPolicy()) is None


def test_numeric_color_disconnected_gamut():
    from synthetic_scenes.color._vector import max_srgb_chroma
    from synthetic_scenes.color.hex import hex_to_rgb
    from synthetic_scenes.color.math import in_srgb_gamut, oklab_to_srgb, oklch_to_oklab
    from synthetic_scenes.sampling.appearance.numeric import _sample_color

    # Actual extended/train/094774 proposal, seed 45, first attempt.
    lightness = 0.3197012511331131
    hue = 264.1130165641856
    chroma = 0.20570005711454417
    maximum = float(max_srgb_chroma(lightness, hue))
    assert in_srgb_gamut(oklab_to_srgb(oklch_to_oklab((lightness, maximum, hue))))
    assert not in_srgb_gamut(oklab_to_srgb(oklch_to_oklab((lightness, chroma, hue))))

    class FixedRandom:
        def __init__(self, values):
            self.values = iter(values)

        def uniform(self, low, high):
            value = next(self.values)
            assert low <= value <= high
            return value

    rng = FixedRandom([lightness, hue, chroma / maximum])
    result = _sample_color(rng, (.12, .35))
    assert in_srgb_gamut(hex_to_rgb(result))
    # A valid proposal must remain exactly unchanged.
    from synthetic_scenes.color.math import quantize_rgb
    valid_chroma = maximum * .5
    expected = "#{:02x}{:02x}{:02x}".format(*quantize_rgb(
        oklab_to_srgb(oklch_to_oklab((lightness, valid_chroma, hue)))))
    assert _sample_color(FixedRandom([lightness, hue, .5]), (.12, .35)) == expected


def test_extended_numeric_appearance_gamut_regression():
    # Game seed recovered from the failed extended dataset task.
    # Classic exercises the identical color sampling without requiring fonts.
    policy = SamplingPolicy(game_ui=GameUIPolicy(numeric_mixed_probability=.85))
    params = dict(game_seed=13703783048962746607, style="classic", split="train", policy=policy)
    raw = sample_numeric_appearance(**params)
    assert raw is not None
    assert raw == sample_numeric_appearance(**params)
    assert hex_contrast_ratio(raw["foreground"], raw["background"]) >= 4.5


def test_classic_sampling_determinism_and_contrast():
    policy = SamplingPolicy(game_ui=GameUIPolicy(numeric_mixed_probability=1))
    samples = []
    for seed in range(500):
        params = dict(game_seed=seed, style="classic", split="train", policy=policy)
        raw = sample_numeric_appearance(**params)
        assert raw == sample_numeric_appearance(**params)
        appearance = resolve_numeric_appearance(raw, "classic")
        assert appearance.geometry is not None and appearance.typography is None
        assert hex_contrast_ratio(appearance.foreground, appearance.background) >= 4.5
        samples.append(appearance)
    assert 100 < sum(a.inactive_visibility == 0 for a in samples) < 200
    assert 175 < sum(a.border for a in samples) < 325
    assert len({a.background for a in samples}) > 450
    assert len({a.foreground for a in samples}) > 400


@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_numeric_font_uses_existing_eligible_faces(split, pool):
    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
    from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY

    faces = {name: (False,) for key in FONT_POOL_ELIGIBILITY[pool]
             for families in FONT_FAMILIES[key].values() for name in families}
    policy = SamplingPolicy(game_ui=GameUIPolicy(numeric_mixed_probability=1))
    for seed in range(50):
        raw = sample_numeric_appearance(game_seed=seed, style="microsoft", split=split, faces=faces, policy=policy)
        appearance = resolve_numeric_appearance(raw, "microsoft")
        assert appearance.geometry is None and appearance.inactive_visibility == 0
        assert appearance.typography.font_family in faces
        assert appearance.typography.font_weight == 400


def test_scene_sampling_is_independent_and_grid_only_unchanged():
    from synthetic_scenes.sampling.scene import sample_scene

    options = {"appearance": {"style": {"appearance_mode_weights": {"default": 1},
                                      "board_style_weights": {"classic": 1}}}}
    before = SamplingPolicy(**options)
    after = SamplingPolicy(**options, game_ui=GameUIPolicy(numeric_mixed_probability=1))
    for mode in ("game", "desktop", "grid"):
        first_rng, second_rng = Random(42), Random(42)
        native = sample_scene(first_rng, mode=mode, policy=before, split="train")
        mixed = sample_scene(second_rng, mode=mode, policy=after, split="train")
        assert first_rng.getstate() == second_rng.getstate()
        for window in mixed["scene"]["windows"]:
            if window["type"] == "minesweeper" and mode != "grid":
                assert window["content"]["appearance"].pop("numeric_appearance")["geometry"] is not None
        for game in mixed["metadata"]["games"]:
            if mode != "grid":
                assert game.pop("numeric_appearance_mode") == "mixed"
        assert mixed == native


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("zoom", [.25, .75, 1.25, 2.0])
def test_custom_display_measurement_and_annotations(style, zoom):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.geometry import displayed_elapsed, measure_game_region
    from synthetic_scenes.minesweeper.renderer import render_game_region

    appearance = replace(BASE, padding_x=4, padding_y=4, border=True)
    if style == "classic":
        appearance = replace(appearance, geometry=SevenSegmentGeometry(.7, .32, .025, .4, 15), inactive_visibility=.4)
    else:
        appearance = replace(appearance, typography=NumericTypography(
            font_family="Tinos", font_weight=700, size_scale=1.15,
            horizontal_scale=1.2, vertical_scale=1.2, character_spacing=.15,
        ))
    game = generate_game(rows=5, columns=6, mine_count=4, status="new", seed=42)
    game["status"] = "active"
    game["flags"].flat[:6] = True
    game["elapsed_seconds"] = 1250
    options = dict(numeric_appearance=asdict(appearance), region_padding_scale=1.5)
    image, metadata = render_game_region(game, style=style, cell_size=24, zoom=zoom, **options)
    assert image.size == measure_game_region(5, 6, style, 24, zoom, remaining=-2,
        elapsed=displayed_elapsed(style, 1250), **options)
    assert metadata["numeric_appearance"] == asdict(appearance)
    for name, display in metadata["numeric_displays"].items():
        assert display["box"] == metadata["boxes"][name]
        x, y, right, bottom = display["box"]
        assert 0 <= x < right <= image.width and 0 <= y < bottom <= image.height
        assert "".join(c["character"] for c in display["characters"]) == display["text"]
        assert display["value"] == (-2 if name == "mine_counter" else displayed_elapsed(style, 1250))
        for c in display["characters"]:
            assert c["ink_box"] is not None
            ix, iy, ir, ib = c["ink_box"]
            assert x - 1e-6 <= ix < ir <= right + 1e-6
            assert y - 1e-6 <= iy < ib <= bottom + 1e-6
        # A full-pixel border is present at the outer edge, and the padding is
        # background colored, independently of the game region surface.
        assert image.convert("RGB").getpixel((int(x), int(y))) == (255, 255, 255)


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("style", ["classic", "microsoft"])
@pytest.mark.parametrize("mode", ["game", "desktop", "grid"])
def test_scene_fitting_with_serialized_numeric_appearance(style, mode):
    from synthetic_scenes.render import render_scene

    request = {"mode": mode, "seed": 7, "windows": [{"type": "minesweeper", "content": {
        "rows": 5, "columns": 6, "mine_count": 4, "status": "new", "progress": 0.,
        "seed": 4, "appearance": {"style": style, "cell_size": 20,
            "numeric_appearance": asdict(replace(BASE, padding_x=4, padding_y=4, border=True))},
    }}]}
    if mode == "desktop":
        request.update(screen={"width": 800, "height": 600},
                       desktop={"shell": "taskbar", "style": "modern", "color_scheme": "light"},
                       wallpaper={"category": "procedural", "seed": 2})
    _, _, annotations = render_scene(request)
    board = annotations["boards"][0]
    if mode == "grid":
        assert "numeric_displays" not in board and "numeric_appearance" not in board
    else:
        assert board["numeric_appearance"] == request["windows"][0]["content"]["appearance"]["numeric_appearance"]
        assert all(display["box"] == board["boxes"][name] for name, display in board["numeric_displays"].items())
