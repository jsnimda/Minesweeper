"""Policy, caller RNG behavior and rendering integration for padding samples."""
import random

import pytest

from synthetic_scenes.sampling.minesweeper import padding_sampling as sampling
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import REGION_PADDING_SCALE_RANGE, measure_game_region
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.schema import GameAppearance


class ControlledRandom:
    def __init__(self, mode, value=1.23456789):
        self.mode = mode
        self.value = value
        self.calls = []

    def choices(self, population, weights, k):
        self.calls.append(("choices", tuple(population), tuple(weights), k))
        return [self.mode]

    def uniform(self, lower, upper):
        self.calls.append(("uniform", lower, upper))
        return self.value


def test_sampling_constants_and_styles():
    assert sampling.PADDING_MODE_WEIGHTS == {"default": .5, "custom": .5}
    assert sum(sampling.PADDING_MODE_WEIGHTS.values()) == 1.0
    assert sampling.PADDING_SCALE_RANGE == REGION_PADDING_SCALE_RANGE == (.5, 2.0)
    assert set(STYLES) == {"classic", "windows7", "microsoft", "google", "flat", "rounded"}
    with pytest.raises(ValueError, match="Unknown style"):
        sampling.sample_region_padding_scale("unknown", ControlledRandom("default"))


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "rounded"])
def test_default_and_custom_draws(style):
    default = ControlledRandom("default")
    assert sampling.sample_region_padding_scale(style, default) == 1.0
    assert default.calls == [("choices", ("default", "custom"), (.5, .5), 1)]
    custom = ControlledRandom("custom")
    assert sampling.sample_region_padding_scale(style, custom) == 1.23456789
    assert custom.calls == [("choices", ("default", "custom"), (.5, .5), 1),
                            ("uniform", .5, 2.0)]
    for endpoint in (.5, 2.0):
        rng = ControlledRandom("custom", endpoint)
        assert sampling.sample_region_padding_scale(style, rng) == endpoint


@pytest.mark.parametrize("style", ["google", "flat"])
def test_flush_styles_consume_no_randomness(style):
    rng = ControlledRandom("custom")
    assert sampling.sample_region_padding_scale(style, rng) == 1.0
    assert rng.calls == []


def test_seed_determinism_and_no_internal_rng(monkeypatch):
    monkeypatch.setattr(sampling, "Random", lambda *args, **kwargs: pytest.fail("internal RNG"))
    global_state = random.getstate()
    for style in STYLES:
        first, second = random.Random(42), random.Random(42)
        samples = [sampling.sample_region_padding_scale(style, first) for _ in range(30)]
        assert samples == [sampling.sample_region_padding_scale(style, second) for _ in range(30)]
        assert all(.5 <= value <= 2.0 for value in samples)
    assert random.getstate() == global_state


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_padding_rendering_and_board_geometry(style):
    scale = sampling.sample_region_padding_scale(style, ControlledRandom("custom", 1.375))
    assert GameAppearance(style=style, region_padding_scale=scale).region_padding_scale == scale
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    options = {"style": style, "cell_size": 24, "zoom": 1.25, "region_background": "#8098af"}
    image, meta = render_game_region(game, region_padding_scale=scale, **options)
    _, baseline = render_game_region(game, **options)
    assert image.size == measure_game_region(3, 3, style, 24, 1.25, remaining=1,
                                              region_padding_scale=scale)
    assert meta["style_parameters"] == baseline["style_parameters"]
    assert meta["cell_states"] == baseline["cell_states"]
    for metadata in (meta, baseline):
        x, y = metadata["grid_origin"]
        assert tuple(value - (x if i % 2 == 0 else y)
                     for i, value in enumerate(metadata["cell_boxes"][0][0])) == (0, 0, 30, 30)
    board, board_meta = render_board(game, **options)
    unchanged, other_meta = render_board(game, region_padding_scale=scale, **options)
    assert board.tobytes() == unchanged.tobytes() and board_meta == other_meta


@pytest.mark.parametrize("style", ["microsoft", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_padding_preserves_inherited_gaps(style):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.geometry import region_layout
    from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient

    scale = sampling.sample_region_padding_scale(style, ControlledRandom("custom", 1.375))
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    options = {"style": style, "cell_size": 32, "region_padding_scale": scale,
               "region_background": "#8098af"}
    options["microsoft_gap_ratio" if style == "microsoft" else "rounded_gap_ratio"] = .5
    image, metadata = render_game_region(game, **options)
    x, y, right, bottom = metadata["boxes"]["grid"]
    point = (x + 40, y + 16)
    if style == "rounded":
        expected = (128, 152, 175)
    else:
        layout = region_layout((right - x, bottom - y), style, 32, tile_gap=16,
                               region_padding_scale=scale)
        surface = skia.Surface(layout["board_width"], image.height)
        _draw_ambient(surface.getCanvas(), layout["board_width"], image.height, "#8098af")
        expected = image_to_pillow(surface.makeImageSnapshot()).getpixel(point)
    assert image.getpixel(point) == expected
