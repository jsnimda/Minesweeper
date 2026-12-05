"""Checks for the shared primary surface color policy."""

from random import Random

import pytest

from synthetic_scenes.minesweeper.colors import contrast_ratio, linearize_srgb, mix_rgb, relative_luminance
from synthetic_scenes.sampling.minesweeper.color_sampling import COLOR_MODE_WEIGHTS, COLOR_THEME_WEIGHTS, SURFACE_PALETTES_BY_THEME, PREDEFINED_SURFACE_PALETTES, sample_predefined_palette, sample_surface_palette
from synthetic_scenes.minesweeper.palette import BoardPalette


def test_color_math():
    assert linearize_srgb(0.04045) == pytest.approx(0.04045 / 12.92)
    assert relative_luminance('#000000') == 0
    assert relative_luminance('#ffffff') == pytest.approx(1)
    assert relative_luminance('#ff0000') == pytest.approx(0.2126)
    assert relative_luminance('#808080') == pytest.approx(0.21586, abs=0.00001)
    assert contrast_ratio('#000000', '#ffffff') == pytest.approx(21)
    assert contrast_ratio('#ffffff', '#000000') == pytest.approx(21)
    assert contrast_ratio('#123456', '#123456') == pytest.approx(1)
    with pytest.raises(ValueError):
        relative_luminance('#xx0000')


def test_predefined_inventory_and_weights():
    import re

    assert COLOR_MODE_WEIGHTS == {'default': 0.3, 'predefined': 0.7}
    assert COLOR_THEME_WEIGHTS == {'light': 0.8, 'dark': 0.2}
    assert {theme: len(pairs) for theme, pairs in SURFACE_PALETTES_BY_THEME.items()} == {
        'light': 25, 'dark': 5,
    }
    pairs = [pair for group in SURFACE_PALETTES_BY_THEME.values() for pair in group]
    assert len(set(pairs)) == 30
    assert set(pairs) == {pair for group in PREDEFINED_SURFACE_PALETTES.values() for pair in group}
    for theme, group in SURFACE_PALETTES_BY_THEME.items():
        for covered, revealed in group:
            assert all(re.fullmatch(r'#[0-9a-f]{6}', color) for color in (covered, revealed))
            assert (relative_luminance(covered) < relative_luminance(revealed)) == (theme == 'light')


@pytest.mark.parametrize('sampler', [sample_predefined_palette, sample_surface_palette])
def test_seeded_sampling_and_primary_roles(sampler):
    first_rng, second_rng = Random(42), Random(42)
    first = [sampler(first_rng) for _ in range(20)]
    assert first == [sampler(second_rng) for _ in range(20)]
    for palette in first:
        if palette is not None:
            assert set(palette.model_dump(exclude_none=True)) == {'covered', 'revealed'}
            for style in ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'):
                palette.validate_style(style)


class SelectionRandom(Random):
    def __init__(self, mode, theme='light', index=0):
        super().__init__(0)
        self.mode, self.theme, self.index = mode, theme, index
        self.choice_calls = 0

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        if tuple(population) == tuple(COLOR_MODE_WEIGHTS):
            assert tuple(weights) == tuple(COLOR_MODE_WEIGHTS.values())
            return [self.mode]
        assert tuple(population) == tuple(COLOR_THEME_WEIGHTS)
        assert tuple(weights) == tuple(COLOR_THEME_WEIGHTS.values())
        return [self.theme]

    def choice(self, population):
        self.choice_calls += 1
        assert population == SURFACE_PALETTES_BY_THEME[self.theme]
        return population[self.index]


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_uniform_choice_and_shared_perturbation(monkeypatch, theme):
    calls = []
    def perturb(pair, rng):
        calls.append((pair, rng))
        return ('#123456', '#abcdef')
    monkeypatch.setattr('synthetic_scenes.sampling.minesweeper.color_sampling.perturb_palette', perturb)
    for index, pair in enumerate(SURFACE_PALETTES_BY_THEME[theme]):
        rng = SelectionRandom('predefined', theme, index)
        result = sample_surface_palette(rng)
        assert (result.covered, result.revealed) == ('#123456', '#abcdef')
        assert calls[-1] == (pair, rng)
        assert rng.choice_calls == 1
    assert len(calls) == len(SURFACE_PALETTES_BY_THEME[theme])


def test_predefined_uses_one_shared_production_perturbation():
    from synthetic_scenes.sampling.minesweeper.color_perturbation import _apply_perturbation

    class PerturbingRandom(SelectionRandom):
        def __init__(self):
            super().__init__('predefined', 'light', 12)
            self.decisions = 0
            self.parameters = iter((15.0, 1.1, -0.03))

        def random(self):
            self.decisions += 1
            return 0.0

        def uniform(self, lower, upper):
            value = next(self.parameters)
            assert lower <= value <= upper
            return value

    rng = PerturbingRandom()
    pair = SURFACE_PALETTES_BY_THEME['light'][12]
    result = sample_surface_palette(rng)
    assert (result.covered, result.revealed) == tuple(
        _apply_perturbation(color, 15.0, 1.1, -0.03) for color in pair
    )
    assert rng.choice_calls == rng.decisions == 1
    with pytest.raises(StopIteration):
        next(rng.parameters)


@pytest.mark.parametrize('hue', [-20, 0, 20])
@pytest.mark.parametrize('saturation', [0.8, 1.0, 1.2])
@pytest.mark.parametrize('lightness', [-0.05, 0.0, 0.05])
def test_representative_perturbations_preserve_primary_order(hue, saturation, lightness):
    from synthetic_scenes.sampling.minesweeper.color_perturbation import _apply_perturbation

    for theme, pairs in SURFACE_PALETTES_BY_THEME.items():
        for pair in pairs:
            covered, revealed = (
                _apply_perturbation(color, hue, saturation, lightness) for color in pair
            )
            difference = relative_luminance(revealed) - relative_luminance(covered)
            assert difference > 0 if theme == 'light' else difference < 0


def test_default_skips_pair_and_perturbation(monkeypatch):
    def unexpected(*args):
        raise AssertionError('default mode must not perturb colors')
    monkeypatch.setattr('synthetic_scenes.sampling.minesweeper.color_sampling.perturb_palette', unexpected)
    rng = SelectionRandom('default')
    assert sample_surface_palette(rng) is None
    assert rng.choice_calls == 0


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampling_does_not_change_default_renderer(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    baseline, baseline_metadata = render_board(game, style=style)
    sample_surface_palette(Random(42))
    after, after_metadata = render_board(game, style=style)
    assert baseline.tobytes() == after.tobytes()
    assert baseline_metadata == after_metadata
    assert 'palette_override' not in after_metadata['style_parameters']


class ModeRandom(Random):
    """Select a mode explicitly while retaining seeded draws within that mode."""

    def __init__(self, mode):
        super().__init__(42)
        self.mode = mode

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        if tuple(population) == tuple(COLOR_MODE_WEIGHTS):
            return [self.mode]
        return super().choices(population, weights=weights, cum_weights=cum_weights, k=k)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_default_mode_preserves_every_builtin_theme(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import STYLES, render_board
    import numpy as np

    game = generate_game(rows=2, columns=4, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY, CellState.HIDDEN]])
    for theme in STYLES[style].THEMES:
        baseline, baseline_metadata = render_board(game, style=style, theme=theme, visible_cells=cells)
        override = sample_surface_palette(ModeRandom('default'))
        actual, actual_metadata = render_board(
            game, style=style, theme=theme, visible_cells=cells, palette_override=override,
        )
        assert actual.tobytes() == baseline.tobytes()
        assert actual_metadata == baseline_metadata
        assert 'palette_override' not in actual_metadata['style_parameters']


def test_seeded_sampling_mode_sequence_is_reproducible():
    class RecordingRandom(Random):
        def __init__(self, seed):
            super().__init__(seed)
            self.modes = []

        def choices(self, population, weights=None, *, cum_weights=None, k=1):
            result = super().choices(population, weights=weights, cum_weights=cum_weights, k=k)
            if tuple(population) == tuple(COLOR_MODE_WEIGHTS):
                self.modes.append(result[0])
            return result

    first_rng, second_rng = RecordingRandom(987), RecordingRandom(987)
    first = [sample_surface_palette(first_rng) for _ in range(30)]
    second = [sample_surface_palette(second_rng) for _ in range(30)]
    assert first == second
    assert first_rng.modes == second_rng.modes
    assert set(first_rng.modes) == set(COLOR_MODE_WEIGHTS)
    assert all((palette is None) == (mode == 'default')
               for mode, palette in zip(first_rng.modes, first))


def test_rgb_mixing_and_endpoints():
    assert mix_rgb('#123456', '#abcdef', 0) == '#123456'
    assert mix_rgb('#123456', '#abcdef', 1) == '#abcdef'
    assert mix_rgb('#000000', '#ffffff', 0.5) == '#808080'
    assert mix_rgb('#010203', '#000000', 0.5) == '#000102'
    with pytest.raises(ValueError):
        mix_rgb('#000000', '#ffffff', 1.1)
    with pytest.raises(ValueError):
        mix_rgb('#bad', '#ffffff', 0.5)


def test_renderer_and_validated_mixing_share_encoded_rounding():
    from synthetic_scenes.minesweeper.drawing import mix

    for source, target, strength in (
        ("#010203", "#000000", .5),
        ("#123456", "#abcdef", .35),
        ("#000000", "#ffffff", 1.0),
    ):
        assert mix(source, target, strength) == mix_rgb(source, target, strength)
    # The drawing helper historically also accepts bare hex and extra channels.
    assert mix("01020304", "00000000", .5) == "#00010202"
    with pytest.raises(ValueError):
        mix_rgb("010203", "000000", .5)
