"""Mine color derivation, structural contrast and production compatibility."""

from random import Random

import pytest

from synthetic_scenes.minesweeper.color_sampling import contrast_ratio, mix_rgb, relative_luminance
from synthetic_scenes.minesweeper.contrast import feasible_luminance_ranges, minimum_contrast
from synthetic_scenes.minesweeper.mine_color_sampling import (
    MINE_COLOR_MODE_WEIGHTS, MINE_SATURATION_WEIGHTS, MINE_SATURATION_RANGES,
    MINE_MIN_CONTRAST, MINE_DESIGNS, MineColorSamplingError,
    adapt_mine_color, mine_color_is_valid, sample_conventional_mine_color,
    sample_generated_mine_color, sample_mine_color, structural_mine_spans,
)
from synthetic_scenes.minesweeper.mine_colors import (
    CONVENTIONAL_MINE_COLORS, MINE_DECORATIVE_MIX, SHADED_MINE_LIGHT_MIX,
    SHADED_MINE_DARK_MIX, FLOWER_PETAL_EDGE_MIX, mine_decorative_color,
    shaded_mine_colors, flower_petal_edge, legacy_metal_colors,
)


def test_constants_and_conventional_inventory():
    assert MINE_COLOR_MODE_WEIGHTS == {'conventional': .5, 'generated': .5}
    assert MINE_SATURATION_WEIGHTS == {'neutral': .2, 'muted': .3, 'colorful': .5}
    assert MINE_SATURATION_RANGES == {'neutral': (0, .12), 'muted': (.12, .45), 'colorful': (.45, 1)}
    assert len(CONVENTIONAL_MINE_COLORS) == len({color.lower() for color in CONVENTIONAL_MINE_COLORS}) == 8
    assert MINE_MIN_CONTRAST == 2.5
    assert (MINE_DECORATIVE_MIX, SHADED_MINE_LIGHT_MIX, SHADED_MINE_DARK_MIX, FLOWER_PETAL_EDGE_MIX) == (
        .4, .2, .2, .22,
    )


def test_decorative_and_structural_derivations():
    assert mine_decorative_color('#000000') == '#666666'
    assert mine_decorative_color('#ffffff') == '#999999'
    assert shaded_mine_colors('#808080') == ('#999999', '#808080', '#666666')
    assert flower_petal_edge('#808080') == '#646464'
    assert contrast_ratio('#000000', '#ffffff') == 21


@pytest.mark.parametrize('design', MINE_DESIGNS)
def test_color_adaptation_and_generation(design):
    spans = ((1.0, 1.0),)
    assert adapt_mine_color('#000000', spans, design=design) == '#000000'
    result = adapt_mine_color('#ffffff', spans, design=design)
    assert mine_color_is_valid(result, spans, design=design)
    assert result == adapt_mine_color('#ffffff', spans, design=design)
    first = sample_generated_mine_color(spans, Random(42), design=design, saturation_category='muted')
    assert first == sample_generated_mine_color(spans, Random(42), design=design, saturation_category='muted')
    assert mine_color_is_valid(first, spans, design=design)


def test_shaded_and_flower_validate_structural_derivatives():
    bright = ((1.0, 1.0),)
    assert minimum_contrast('#999999', bright) >= MINE_MIN_CONTRAST
    assert mine_color_is_valid('#999999', bright, design='naval')
    assert not mine_color_is_valid('#999999', bright, design='shaded')
    dark = ((0.0, 0.0),)
    assert minimum_contrast('#626262', dark) >= MINE_MIN_CONTRAST
    assert not mine_color_is_valid('#626262', dark, design='flower')
    assert mine_color_is_valid(adapt_mine_color('#626262', dark, design='flower'), dark, design='flower')


def test_legacy_windows7_uses_its_stronger_gradient():
    body = '#777777'
    spans = ((0.0, 0.0),)
    spikes, gradient = legacy_metal_colors(body)
    assert spikes == '#595959' and gradient == ('#cfcfcf', '#777777', '#414141')
    assert len(structural_mine_spans(body, design='shaded')) == 2
    assert len(structural_mine_spans(body, style='windows7')) == 3
    assert structural_mine_spans(body, style='windows7')[-1][1] > structural_mine_spans(body, design='shaded')[-1][1]
    assert not mine_color_is_valid(body, spans, style='windows7')
    assert mine_color_is_valid('#ffffff', spans, style='windows7')
    adapted = adapt_mine_color(body, spans, style='windows7')
    assert mine_color_is_valid(adapted, spans, style='windows7')
    with pytest.raises(ValueError):
        structural_mine_spans(body)


def test_legacy_windows7_white_background_is_structurally_incompatible():
    spans = ((1.0, 1.0),)
    _, black_gradient = legacy_metal_colors('#000000')
    assert black_gradient[0] == '#a6a6a6'
    assert minimum_contrast(black_gradient[0], spans) < MINE_MIN_CONTRAST
    # The white-mixed stop is componentwise no darker than this one for any
    # body. A brighter-than-white solution is also impossible.
    with pytest.raises(MineColorSamplingError):
        adapt_mine_color('#777777', spans, style='windows7')
    with pytest.raises(MineColorSamplingError):
        sample_generated_mine_color(spans, Random(8), style='windows7')


@pytest.mark.parametrize('category', ['neutral', 'muted', 'colorful'])
@pytest.mark.parametrize('spans', [((1.0, 1.0),), ((0.0, 0.0),)])
def test_generated_saturation_categories_and_surfaces(category, spans):
    color = sample_generated_mine_color(spans, Random(31), design='flower', saturation_category=category)
    assert mine_color_is_valid(color, spans, design='flower')


def test_errors_and_seeded_sampling():
    spans = ((.8, .8),)
    first, second = Random(14), Random(14)
    assert [sample_conventional_mine_color(spans, first, design='naval') for _ in range(4)] == [
        sample_conventional_mine_color(spans, second, design='naval') for _ in range(4)
    ]
    with pytest.raises(MineColorSamplingError):
        sample_generated_mine_color(((0.0, 1.0),), Random(1), design='naval')
    with pytest.raises(ValueError):
        sample_mine_color(spans, Random(1), design='invalid')
    with pytest.raises(ValueError):
        sample_generated_mine_color(spans, Random(1), design='naval', saturation_category='invalid')


def test_no_fixed_hls_candidate():
    # At 2.5:1 the original 0 / 0.4001 fixture admits #646464.
    original = ((0.0, 0.0), (0.4001, 0.4001))
    assert adapt_mine_color('#808080', original, design='outline') == '#646464'
    assert mine_color_is_valid('#646464', original, design='outline')
    # These backgrounds yield [0.1005, 0.101] at 2.5:1, strictly between
    # adjacent grays #595959 and #5a5a5a on the fixed achromatic HLS path.
    spans = ((0.0102, 0.0102), (0.3275, 0.3275), (0.5, 0.5))
    feasible = feasible_luminance_ranges(spans, MINE_MIN_CONTRAST)
    assert len(feasible) == 1
    assert feasible[0] == pytest.approx((0.1005, 0.101))
    assert relative_luminance('#595959') < feasible[0][0]
    assert relative_luminance('#5a5a5a') > feasible[0][1]
    with pytest.raises(MineColorSamplingError):
        adapt_mine_color('#808080', spans, design='outline')


def test_mode_dispatch(monkeypatch):
    from synthetic_scenes.minesweeper import mine_color_sampling as sampling
    monkeypatch.setattr(sampling, 'sample_conventional_mine_color', lambda *args, **kwargs: '#111111')
    monkeypatch.setattr(sampling, 'sample_generated_mine_color', lambda *args, **kwargs: '#eeeeee')
    assert sample_mine_color(((.5, .5),), Random(2), design='naval', mode='conventional') == '#111111'
    assert sample_mine_color(((.5, .5),), Random(2), design='flower', mode='generated') == '#eeeeee'


@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'outline', 'gear'])
def test_independent_geometry_explicit_body_roles(design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import independent_symbols
    from synthetic_scenes.minesweeper.drawing import color

    parts, _ = independent_symbols._mine_geometry(design, 5 / 96, '#447799')
    colors = [paint.getColor() for _, paint in parts]
    body = color('#447799')
    decorative = color(mine_decorative_color('#447799'))
    if design == 'naval':
        assert all(value == body for value in colors[:-1]) and colors[-1] == decorative
    elif design == 'rounded_spikes':
        assert all(value == body for value in colors[:-1]) and colors[-1] == decorative
    elif design == 'cartoon_bomb':
        assert colors[:3] == [body] * 3 and colors[-1] == decorative
        assert colors[3:5] == [color('#E88C11')] * 2
    elif design == 'outline':
        assert all(value == body for value in colors)
    else:
        assert colors == [body, decorative]


def test_circle_legacy_and_independent_glints(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    calls = []
    monkeypatch.setattr(symbols, 'circle', lambda *args: calls.append(args[-1]))
    symbols._google_mine(None, 0, 0, 32, '#808080', independent=True)
    assert calls == ['#808080', mine_decorative_color('#808080')]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, '#808080')
    assert calls == ['#808080', mix_rgb('#808080', '#ffffff', .25)]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, None, independent=True)
    assert calls == ['#414141', '#777777']


def test_generated_retries_are_bounded(monkeypatch):
    from synthetic_scenes.minesweeper import mine_color_sampling as sampling
    calls = []
    def invalid(*args, **kwargs):
        calls.append(1)
        return False
    monkeypatch.setattr(sampling, 'mine_color_is_valid', invalid)
    with pytest.raises(MineColorSamplingError):
        sample_generated_mine_color(((1.0, 1.0),), Random(1), design='naval')
    assert len(calls) == sampling.MINE_COLOR_ATTEMPTS * sampling.MINE_LIGHTNESS_ATTEMPTS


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


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('appearance', ['light', 'dark'])
def test_sampling_on_resolved_style_surfaces(style, appearance):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import revealed_surface_spans
    from synthetic_scenes.minesweeper.palette import BoardPalette

    primary = (BoardPalette(covered='#777777', revealed='#dedede') if appearance == 'light'
               else BoardPalette(covered='#626262', revealed='#2c2c2c'))
    palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = revealed_surface_spans(style, palette)
    color = sample_generated_mine_color(spans, Random(22), design='naval')
    assert mine_color_is_valid(color, spans, design='naval')


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_legacy_design_uses_explicit_style(style):
    # The legacy Windows 7 metal highlight cannot contrast with white.
    spans = ((0.0, 0.0),) if style == 'windows7' else ((1.0, 1.0),)
    color = sample_generated_mine_color(spans, Random(8), style=style)
    assert mine_color_is_valid(color, spans, style=style)
