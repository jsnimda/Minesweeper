"""Style-specific conventional number colors and compatible sampling paths."""
import random
import re

import numpy as np
import pytest

from synthetic_scenes.sampling.minesweeper import digit_color_sampling as sampling
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.colors import limit_foreground_luminance, relative_luminance
from synthetic_scenes.minesweeper.defaults import NATIVE_DIGIT_PALETTES
from synthetic_scenes.minesweeper.digit_palettes import builtin_digit_palette
from synthetic_scenes.minesweeper.renderer import STYLES, render_board
from synthetic_scenes.schema import GameAppearance


class BranchRandom:
    def __init__(self, *choices):
        self.results = iter(choices)
        self.calls = []

    def choices(self, population, weights, k):
        self.calls.append((tuple(population), tuple(weights), k))
        return [next(self.results)]


@pytest.mark.parametrize("style,expected", [
    ("classic", NATIVE_DIGIT_PALETTES["classic"]), ("windows7", NATIVE_DIGIT_PALETTES["windows7"]),
    ("microsoft", NATIVE_DIGIT_PALETTES["microsoft"]), ("google", NATIVE_DIGIT_PALETTES["google"]),
    ("flat", NATIVE_DIGIT_PALETTES["flat"]), ("rounded", NATIVE_DIGIT_PALETTES["rounded"]),
])
def test_authoritative_palette(style, expected):
    assert builtin_digit_palette(style) is expected
    assert len(expected) == 8


def test_weights_and_unknown_style():
    assert sampling.DIGIT_COLOR_MODE_WEIGHTS == {"conventional": .4, "monochrome": .3, "multicolor": .3}
    assert sampling.CONVENTIONAL_DIGIT_SOURCE_WEIGHTS == {"style_specific": .5, "shared": .5}
    with pytest.raises(ValueError):
        builtin_digit_palette("unknown")
    with pytest.raises(ValueError):
        sampling.sample_digit_palette("#ffffff", BranchRandom(), style="unknown")


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("surface,group", [("#ffffff", "dark"), ("#000000", "light")])
def test_style_source_adapts_before_shared_perturbation_and_limits_after(style, surface, group, monkeypatch):
    captured = []
    source = builtin_digit_palette(style)
    before = tuple(source)
    def perturb(colors, rng):
        captured.append((colors, rng))
        return ("#ffffff" if group == "dark" else "#000000",) * 8
    monkeypatch.setattr(sampling, "perturb_palette", perturb)
    rng = BranchRandom()
    result = sampling.sample_style_conventional_digit_palette(surface, rng, style=style)
    assert captured == [(tuple(limit_foreground_luminance(color, group) for color in source), rng)]
    assert result == (limit_foreground_luminance("#ffffff" if group == "dark" else "#000000", group),) * 8
    assert source == before and rng.calls == []
    assert all(relative_luminance(color) <= .08 if group == "dark" else relative_luminance(color) >= .65
               for color in result)


@pytest.mark.parametrize("style", STYLES)
def test_style_associations_and_deterministic_output(style, monkeypatch):
    monkeypatch.setattr(sampling, "perturb_palette", lambda colors, rng: colors)
    result = sampling.sample_style_conventional_digit_palette("#ffffff", random.Random(4), style=style)
    assert result == tuple(limit_foreground_luminance(color, "dark") for color in builtin_digit_palette(style))
    assert all(re.fullmatch(r"#[0-9a-f]{6}", color) for color in result)


def test_conventional_source_dispatch_and_legacy_compatibility(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, "sample_style_conventional_digit_palette",
                        lambda surface, rng, *, style: calls.append(("style", style)) or ("#123456",) * 8)
    monkeypatch.setattr(sampling, "sample_conventional_digit_palette",
                        lambda surface, rng: calls.append(("shared", None)) or ("#654321",) * 8)
    for source in ("style_specific", "shared"):
        rng = BranchRandom("conventional", source)
        sampling.sample_digit_palette("#ffffff", rng, style="google")
        assert len(rng.calls) == 2
        assert rng.calls[1][:2] == (tuple(sampling.CONVENTIONAL_DIGIT_SOURCE_WEIGHTS),
                                    tuple(sampling.CONVENTIONAL_DIGIT_SOURCE_WEIGHTS.values()))
    assert calls == [("style", "google"), ("shared", None)]
    rng = BranchRandom("conventional")
    sampling.sample_digit_palette("#ffffff", rng)
    assert calls[-1] == ("shared", None) and len(rng.calls) == 1


@pytest.mark.parametrize("mode,function", [("monochrome", "sample_monochrome_digit_palette"),
                                             ("multicolor", "sample_multicolor_digit_palette")])
def test_other_modes_do_not_select_source(mode, function, monkeypatch):
    monkeypatch.setattr(sampling, function, lambda surface, rng: ("#123456",) * 8)
    for style in STYLES:
        rng = BranchRandom(mode)
        assert sampling.sample_digit_palette("#ffffff", rng, style=style) == ("#123456",) * 8
        assert len(rng.calls) == 1


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("surface,limit", [("#ffffff", "dark"), ("#000000", "light")])
def test_real_sampling_repeatability_and_brightness(style, surface, limit):
    first, second = random.Random(7), random.Random(7)
    for _ in range(20):
        colors = sampling.sample_style_conventional_digit_palette(surface, first, style=style)
        assert colors == sampling.sample_style_conventional_digit_palette(surface, second, style=style)
        assert all(relative_luminance(color) <= .08 if limit == "dark" else relative_luminance(color) >= .65
                   for color in colors)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_builtin_and_sampled_board_rendering(style):
    game = generate_game(rows=1, columns=8, mine_count=0, status="new", seed=42)
    cells = np.arange(1, 9).reshape(1, 8)
    options = {"style": style, "cell_size": 24, "visible_cells": cells}
    default, metadata = render_board(game, **options)
    explicit, other = render_board(game, digit_palette=builtin_digit_palette(style), **options)
    assert default.tobytes() == explicit.tobytes() and metadata == other
    sampled = sampling.sample_style_conventional_digit_palette("#eeeeee", random.Random(21), style=style)
    assert GameAppearance(style=style, digit_palette=sampled).digit_palette == sampled
    _, changed = render_board(game, digit_palette=sampled, font_family="Arimo", font_scale=.7, **options)
    assert metadata["boxes"] == changed["boxes"]
    assert metadata["cell_boxes"] == changed["cell_boxes"]
    assert changed["style_parameters"]["digit_palette"] == list(sampled)


@pytest.mark.usefixtures("prepared_fonts")
def test_windows7_theme_digit_colors_unchanged():
    game = generate_game(rows=1, columns=8, mine_count=0, status="new", seed=42)
    cells = np.arange(1, 9).reshape(1, 8)
    for theme in ("default", "blue", "green"):
        _, meta = render_board(game, style="windows7", theme=theme, visible_cells=cells)
        assert meta["style_parameters"]["digit_palette"] == list(NATIVE_DIGIT_PALETTES["windows7"])


@pytest.mark.parametrize("mode", ["conventional", "monochrome", "multicolor"])
def test_shared_and_nonconventional_modes_are_style_independent(mode, monkeypatch):
    class FixedRandom(BranchRandom):
        def choice(self, colors):
            return colors[0]
        def sample(self, colors, count):
            return list(colors[:count])

    monkeypatch.setattr(sampling, "perturb_palette", lambda colors, rng: colors)
    monkeypatch.setattr(sampling, "perturb_color", lambda color, rng: color)
    choices = ("conventional", "shared") if mode == "conventional" else (mode,)
    expected = sampling.sample_digit_palette("#eeeeee", FixedRandom(*choices), style="classic")
    for style in STYLES:
        assert sampling.sample_digit_palette("#eeeeee", FixedRandom(*choices), style=style) == expected


def test_style_sampling_uses_no_internal_or_global_rng(monkeypatch):
    first, second = random.Random(55), random.Random(55)
    global_state = random.getstate()
    monkeypatch.setattr(sampling, "Random", lambda *args, **kwargs: pytest.fail("internal RNG"))
    colors = [sampling.sample_digit_palette("#eeeedd", first, style="google") for _ in range(30)]
    assert colors == [sampling.sample_digit_palette("#eeeedd", second, style="google") for _ in range(30)]
    assert random.getstate() == global_state
