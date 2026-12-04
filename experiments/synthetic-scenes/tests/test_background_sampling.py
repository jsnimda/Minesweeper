"""Sampling policy and deterministic primary background selection."""
import random
import re

import pytest

from synthetic_scenes.sampling.minesweeper import background_sampling as sampling
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, MEDIUM_COLORS, LIGHT_COLORS
from synthetic_scenes.minesweeper.colors import limit_max_luminance, relative_luminance
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.schema import GameAppearance


def test_weights_and_catalog_identity():
    assert sampling.BACKGROUND_MODE_WEIGHTS == {"default": .5, "custom": .5}
    assert sampling.BACKGROUND_BRIGHTNESS_WEIGHTS == {
        "classic": {"dark": 0., "medium": .4, "light": .6},
        "windows7": {"dark": 0., "medium": .3, "light": .7},
        "microsoft": {"dark": .7, "medium": .3, "light": 0.},
        "google": {"dark": 1., "medium": 0., "light": 0.},
        "flat": {"dark": 1., "medium": 0., "light": 0.},
        "rounded": {"dark": .2, "medium": .4, "light": .4},
    }
    assert set(sampling.BACKGROUND_BRIGHTNESS_WEIGHTS) == set(STYLES)
    for weights in (sampling.BACKGROUND_MODE_WEIGHTS, *sampling.BACKGROUND_BRIGHTNESS_WEIGHTS.values()):
        assert sum(weights.values()) == pytest.approx(1)
        assert all(weight >= 0 for weight in weights.values())
    assert sampling._COLOR_GROUPS["dark"] is DARK_COLORS
    assert sampling._COLOR_GROUPS["medium"] is MEDIUM_COLORS
    assert sampling._COLOR_GROUPS["light"] is LIGHT_COLORS


class ControlledRandom:
    def __init__(self, mode, group=None):
        self.mode = mode
        self.group = group
        self.calls = []

    def choices(self, population, weights, k):
        self.calls.append(("choices", tuple(population), tuple(weights), k))
        return [self.mode if len(self.calls) == 1 else self.group]

    def choice(self, population):
        self.calls.append(("choice", population))
        return population[-1]


def test_default_stops_before_color_selection(monkeypatch):
    rng = ControlledRandom("default")
    monkeypatch.setattr(sampling, "perturb_color", lambda *args: pytest.fail("unexpected perturbation"))
    assert sampling.sample_region_background("classic", rng) is None
    assert len(rng.calls) == 1
    with pytest.raises(ValueError):
        sampling.sample_region_background("unknown", rng)


@pytest.mark.parametrize("style,group", [("classic", "medium"), ("windows7", "light"),
                                         ("microsoft", "dark"), ("rounded", "light"),
                                         ("google", "dark"), ("flat", "dark")])
def test_custom_uses_catalog_and_perturbation(style, group, monkeypatch):
    rng = ControlledRandom("custom", group)
    seen = []
    monkeypatch.setattr(sampling, "perturb_color", lambda color, supplied: seen.append((color, supplied)) or color)
    result = sampling.sample_region_background(style, rng)
    inventory = sampling._COLOR_GROUPS[group]
    assert rng.calls[-1][0] == "choice" and rng.calls[-1][1] is inventory
    assert seen == [(inventory[-1], rng)]
    expected = limit_max_luminance(inventory[-1], .15) if style in ("google", "flat") else inventory[-1]
    assert result == expected
    assert len(rng.calls) == (2 if style in ("google", "flat") else 3)


def test_limiter_is_after_perturbation_and_only_for_selected_styles(monkeypatch):
    monkeypatch.setattr(sampling, "perturb_color", lambda color, rng: "#ffffff")
    for style in STYLES:
        rng = ControlledRandom("custom", "medium")
        result = sampling.sample_region_background(style, rng)
        assert result == (limit_max_luminance("#ffffff", .15) if style in ("google", "flat") else "#ffffff")


@pytest.mark.parametrize("color", ["#000000", "#606060", "#abcdef", "#ffffff", "#ff0000", "#00ff00", "#0000ff"])
def test_max_luminance_quantization_and_boundary(color):
    luminance = relative_luminance(color)
    assert limit_max_luminance(color, luminance) == color
    result = limit_max_luminance(color, .15)
    assert relative_luminance(result) <= .15
    assert result == limit_max_luminance(color, .15)
    if luminance <= .15:
        assert result == color
    else:
        assert all(a <= b for a, b in zip(bytes.fromhex(result[1:]), bytes.fromhex(color[1:])))
    assert limit_max_luminance(color, 0) == "#000000" or luminance == 0


def test_deterministic_seeded_sequences_and_readability():
    for style in STYLES:
        first, second = random.Random(184), random.Random(184)
        sequence = [sampling.sample_region_background(style, first) for _ in range(100)]
        assert sequence == [sampling.sample_region_background(style, second) for _ in range(100)]
        for color in sequence:
            assert color is None or re.fullmatch(r"#[0-9a-f]{6}", color)
            if color is not None and style in ("google", "flat"):
                assert relative_luminance(color) <= .15


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_color_rendering_and_geometry(style):
    rng = random.Random(31)
    samples = [sampling.sample_region_background(style, rng) for _ in range(30)]
    custom = next(color for color in samples if color is not None)
    assert GameAppearance(style=style, region_background=custom).region_background == custom
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    options = {"style": style, "cell_size": 24}
    baseline, meta = render_game_region(game, **options)
    default, default_meta = render_game_region(game, region_background=None, **options)
    changed, changed_meta = render_game_region(game, region_background=custom, **options)
    assert baseline.tobytes() == default.tobytes()
    assert meta == default_meta == changed_meta
    assert baseline.size == changed.size
    board, board_meta = render_board(game, **options)
    unchanged, unchanged_meta = render_board(game, region_background=custom, **options)
    assert board.tobytes() == unchanged.tobytes() and board_meta == unchanged_meta


@pytest.mark.usefixtures("prepared_fonts")
def test_manual_override_is_not_limited():
    assert GameAppearance(style="google", region_background="#ffffff").region_background == "#ffffff"
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    image, _ = render_game_region(game, style="flat", region_background="#ffffff")
    assert image.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("style", ["microsoft", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_background_is_inherited_in_integrated_gaps(style, monkeypatch):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.geometry import region_layout
    from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient

    monkeypatch.setattr(sampling, "perturb_color", lambda color, rng: "#8098af")
    background = sampling.sample_region_background(style, ControlledRandom("custom", "medium"))
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    options = {"style": style, "cell_size": 32, "region_background": background}
    options["microsoft_gap_ratio" if style == "microsoft" else "rounded_gap_ratio"] = .5
    image, metadata = render_game_region(game, **options)
    x, y, right, bottom = metadata["boxes"]["grid"]
    point = (x + 40, y + 16)
    if style == "rounded":
        expected = (128, 152, 175)
    else:
        layout = region_layout((right - x, bottom - y), "microsoft", 32, 1.0, tile_gap=16)
        surface = skia.Surface(layout["board_width"], image.height)
        _draw_ambient(surface.getCanvas(), layout["board_width"], image.height, background)
        expected = image_to_pillow(surface.makeImageSnapshot()).getpixel(point)
    assert image.getpixel(point) == expected


def test_limit_directional_quantization_and_foreground_compatibility():
    from synthetic_scenes.minesweeper.colors import DARK_FOREGROUND_MAX_LUMINANCE, limit_foreground_luminance

    assert limit_max_luminance("#ffffff", .15) == "#6c6c6c"
    assert limit_max_luminance("#6c6c6c", .15) == "#6c6c6c"
    assert relative_luminance("#6d6d6d") > .15
    assert limit_max_luminance("#6d6d6d", .15) == "#6c6c6c"
    for color in ("#ffffff", "#982b35", "#777777", "#000000"):
        assert limit_foreground_luminance(color, "dark") == limit_max_luminance(
            color, DARK_FOREGROUND_MAX_LUMINANCE,
        )
    for maximum in (-.01, 1.01, float("nan")):
        with pytest.raises(ValueError):
            limit_max_luminance("#ffffff", maximum)


def test_sampler_does_not_seed_or_draw_from_global_random(monkeypatch):
    rng = random.Random(91)
    global_state = random.getstate()
    monkeypatch.setattr(sampling, "Random", lambda *args, **kwargs: pytest.fail("internal RNG"))
    for _ in range(20):
        sampling.sample_region_background("rounded", rng)
    assert random.getstate() == global_state
