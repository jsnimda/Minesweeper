"""Mine color sampling, structural helpers and renderer compatibility."""
from random import Random
import re

import pytest

from synthetic_scenes.minesweeper.color_sampling import contrast_ratio, mix_rgb, relative_luminance, limit_foreground_luminance
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS
from synthetic_scenes.minesweeper.mine_color_sampling import (
    MINE_COLOR_MODE_WEIGHTS, DARK_CONVENTIONAL_MINE_COLORS, LIGHT_CONVENTIONAL_MINE_COLORS,
    MINE_MIN_CONTRAST, MINE_DESIGNS, mine_color_is_valid, sample_mine_color, structural_mine_spans,
)
from synthetic_scenes.minesweeper.mine_colors import (
    CONVENTIONAL_MINE_COLORS, MINE_DECORATIVE_MIX, mine_decorative_color, shaded_mine_colors, flower_petal_edge, legacy_metal_colors,
)


def test_decorative_and_structural_derivations():
    assert mine_decorative_color('#000000') == '#666666'
    assert mine_decorative_color('#ffffff') == '#999999'  # Gear center remains contrast-based.
    assert shaded_mine_colors('#808080') == ('#999999', '#808080', '#666666')
    assert flower_petal_edge('#808080') == '#646464'
    assert contrast_ratio('#000000', '#ffffff') == 21



def test_conventional_sources_and_structural_analysis():
    assert MINE_COLOR_MODE_WEIGHTS == {'conventional': .5, 'custom': .5}
    assert len(CONVENTIONAL_MINE_COLORS) == len({color.lower() for color in CONVENTIONAL_MINE_COLORS}) == 8
    assert len(DARK_CONVENTIONAL_MINE_COLORS) == 6 and len(LIGHT_CONVENTIONAL_MINE_COLORS) == 4
    assert MINE_MIN_CONTRAST == 2.5
    assert len(structural_mine_spans('#777777', design='shaded')) == 2
    assert len(structural_mine_spans('#777777', style='windows7')) == 3
    assert not mine_color_is_valid('#999999', ((1, 1),), design='shaded')


class FixedRandom:
    def __init__(self, mode, index=0):
        self.mode, self.index = mode, index
        self.choices_count = 0
        self.choice_count = 0
    def choices(self, population, weights=None, *, k=1):
        assert tuple(population) == tuple(MINE_COLOR_MODE_WEIGHTS)
        assert tuple(weights) == tuple(MINE_COLOR_MODE_WEIGHTS.values())
        self.choices_count += 1
        return [self.mode]
    def choice(self, population):
        self.population = population
        self.choice_count += 1
        return population[self.index]
    def random(self):
        return 0.9


@pytest.mark.parametrize('background,mode,inventory,group', [
    ('#ffffff', 'conventional', DARK_CONVENTIONAL_MINE_COLORS, 'dark'),
    ('#000000', 'conventional', LIGHT_CONVENTIONAL_MINE_COLORS, 'light'),
    ('#ffffff', 'custom', DARK_COLORS, 'dark'),
    ('#000000', 'custom', LIGHT_COLORS, 'light'),
])
def test_mine_sampling_selects_and_limits_once(background, mode, inventory, group):
    for index, source in enumerate(inventory):
        rng = FixedRandom(mode, index)
        assert sample_mine_color(background, rng) == limit_foreground_luminance(source, group)
        assert rng.population is inventory and rng.choices_count == rng.choice_count == 1


def test_mine_perturbation_precedes_limiting(monkeypatch):
    from synthetic_scenes.minesweeper import mine_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append((color, rng)) or '#ffffff')
    rng = FixedRandom('custom')
    assert sample_mine_color('#ffffff', rng) == limit_foreground_luminance('#ffffff', 'dark')
    assert calls == [(DARK_COLORS[0], rng)]


def test_mine_reproducibility_and_valid_rgb():
    for background in ('#ffffff', '#000000', '#898989'):
        first, second = Random(23), Random(23)
        for _ in range(20):
            color = sample_mine_color(background, first)
            assert color == sample_mine_color(background, second)
            assert re.fullmatch(r'#[0-9a-f]{6}', color)


@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'outline', 'gear'])
def test_independent_geometry_explicit_body_roles(design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import independent_symbols
    from synthetic_scenes.minesweeper.drawing import color

    parts, _ = independent_symbols._mine_geometry(design, 5 / 96, '#447799')
    colors = [paint.getColor() for _, paint in parts]
    body = color('#447799')
    glint = color(mix_rgb('#447799', '#ffffff', MINE_DECORATIVE_MIX))
    gear_center = color(mine_decorative_color('#447799'))
    if design == 'naval':
        assert all(value == body for value in colors[:-1]) and colors[-1] == glint
    elif design == 'rounded_spikes':
        assert all(value == body for value in colors[:-1]) and colors[-1] == glint
    elif design == 'cartoon_bomb':
        assert colors[:3] == [body] * 3 and colors[-1] == glint
        assert colors[3:5] == [color('#E88C11')] * 2
    elif design == 'outline':
        assert all(value == body for value in colors)
    else:
        assert colors == [body, gear_center]


@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb'])
@pytest.mark.parametrize('body', ['#202020', '#808080', '#eeeeee', '#ffffff'])
def test_independent_glint_mixes_toward_white(design, body):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import independent_symbols
    from synthetic_scenes.minesweeper.drawing import color, mix

    parts, _ = independent_symbols._mine_geometry(design, 5 / 96, body)
    glint = mix(body, '#ffffff', 0.40)
    assert parts[-1][1].getColor() == color(glint)
    if body in ('#202020', '#808080'):
        assert relative_luminance(glint) > relative_luminance(body)
    if body == '#ffffff':
        assert glint == '#ffffff'


def test_circle_legacy_and_independent_glints(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    calls = []
    monkeypatch.setattr(symbols, 'circle', lambda *args: calls.append(args[-1]))
    symbols._google_mine(None, 0, 0, 32, '#808080', independent=True)
    assert calls == ['#808080', mix_rgb('#808080', '#ffffff', MINE_DECORATIVE_MIX)]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, '#808080')
    assert calls == ['#808080', mix_rgb('#808080', '#ffffff', .25)]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, None, independent=True)
    assert calls == ['#414141', '#777777']



@pytest.mark.parametrize('body', ['#202020', '#808080', '#eeeeee', '#ffffff'])
def test_circle_and_shaded_glints_mix_toward_white(body, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    from synthetic_scenes.minesweeper.drawing import mix

    calls = []
    monkeypatch.setattr(symbols, 'circle', lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(symbols, 'polygon', lambda *args: None)

    class Canvas:
        def drawCircle(self, *args):
            pass

    symbols._google_mine(Canvas(), 0, 0, 32, body, independent=True)
    assert calls[-1] == mix(body, '#ffffff', 0.40)
    calls.clear()
    symbols._metal_mine(Canvas(), 0, 0, 32, body, independent=True)
    assert calls[-1] == mix(body, '#ffffff', 0.40)
    calls.clear()
    symbols._metal_mine(Canvas(), 0, 0, 32, None)
    assert calls[-1] == '#ffffff'

@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', MINE_DESIGNS)
def test_mine_renderer_preserves_geometry_and_default(style, design):
    pytest.importorskip('skia')
    import numpy as np
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.REVEALED_EMPTY]])
    options = dict(style=style, mine_design=design, visible_cells=cells, mine_sx=.9,
                   mine_rotation=10, microsoft_elevation=style == 'microsoft')
    baseline, old = render_board(game, **options)
    default, default_metadata = render_board(game, palette_override=None, **options)
    assert default.tobytes() == baseline.tobytes() and default_metadata == old
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#224466')
    image, new = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert new[key] == old[key]
    assert new['style_parameters']['effective_palette']['symbol_overrides']['mine_body'] == '#224466'




def test_ordinary_mine_sampling_does_not_use_legacy_validation(monkeypatch):
    from synthetic_scenes.minesweeper import mine_color_sampling as sampling
    def fail(*args, **kwargs):
        raise AssertionError('ordinary sampling must not validate contrast')
    monkeypatch.setattr(sampling, 'mine_color_is_valid', fail)
    for mode in ('conventional', 'custom'):
        sample_mine_color('#eeeeee', FixedRandom(mode))
