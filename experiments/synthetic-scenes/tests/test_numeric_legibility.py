"""Numeric geometry and outline sizing, independent of grid-symbol policy."""
import importlib.util

import pytest

from synthetic_scenes.minesweeper import numeric_legibility as legibility
from synthetic_scenes.minesweeper.seven_segment import SevenSegmentGeometry


@pytest.mark.parametrize('scale', [0, .99, 8.01, True, '2', float('nan'), float('inf')])
def test_invalid_control_scale(scale):
    with pytest.raises(ValueError):
        legibility.validate_numeric_scale(scale)


@pytest.mark.parametrize('char,target', [('0',(3,5)), ('1',(1,5)), ('8',(3,5)), ('-',(2,1)), (':',(1.5,3))])
def test_character_targets(char, target):
    assert legibility.minimum_dimensions(char, 5, 3) == target


def test_capture_cannot_replace_native_detail():
    dims = [((2.,4.),None)]
    assert legibility.assess_dimensions('8',dims,(2.,2.))['required_multiplier'] == 1.5
    assert legibility.assess_dimensions('8',dims,(.5,.25))['required_multiplier'] == 5.
    assert legibility.assess_dimensions('1',dims,(1.,1.))['required_multiplier'] == 1.25


def test_colon_checks_individual_marks():
    record = legibility.assess_dimensions(':',[((2.,5.),(.5,1.))],(1.,1.))
    assert not record['minimum_met']
    assert record['required_multiplier'] == 2.
    assert record['characters'][0]['feature_native'] == [.5,1.]


@pytest.mark.parametrize('slant', [-5.,0.,15.])
def test_classic_measurements_scale_with_geometry(slant):
    geometry = SevenSegmentGeometry(width_ratio=.4, thickness_ratio=.16, slant_degrees=slant)
    text = '0123456789-:'
    first = legibility.classic_dimensions(text, 25, 1., geometry)
    second = legibility.classic_dimensions(text, 50, 2., geometry)
    assert len(first) == len(text)
    for (dims, feature), (large, large_feature) in zip(first, second, strict=True):
        assert min(dims) > 0 and feature > 0
        assert large == pytest.approx([2*v for v in dims])
        assert large_feature == pytest.approx(feature*2)
    # Narrow segments must not pass just because the digit's bounding box is large.
    record = legibility.assess_dimensions('8', [((5.,10.),.6)], (1.,1.))
    assert record['required_multiplier'] == pytest.approx(1/.6)


def test_outline_uses_font_size_and_scale_not_hinted_measuretext(monkeypatch):
    class Font:
        def getSize(self): return 8.
        def getScaleX(self): return .75
        def measureText(self, *a, **kw): raise AssertionError('Do not use hinted metrics')
    monkeypatch.setattr(legibility, 'normalized_glyph_bounds', lambda family,bold,glyphs: ((0.,-.7,.5,0.),))
    monkeypatch.setattr(legibility, '_colon_dot_dimensions', lambda family,bold: (.1,.12))
    result = legibility.font_dimensions('8:', Font(), 'Tinos', False)
    assert result[0][0] == pytest.approx((3.,5.6))
    assert result[1][1] == pytest.approx((.6,.96))


@pytest.mark.skipif(importlib.util.find_spec('skia') is None, reason='Skia required for raster tests')
@pytest.mark.usefixtures('prepared_fonts')
@pytest.mark.parametrize('style', ['classic','windows7','microsoft','google','flat','rounded'])
@pytest.mark.parametrize('mixed', [False, True])
def test_enlarged_control_preserves_grid_and_measurement(style, mixed):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.geometry import displayed_elapsed, measure_game_region
    from synthetic_scenes.minesweeper.renderer import render_game_region
    from synthetic_scenes.minesweeper.numeric_appearance import NumericAppearance
    from synthetic_scenes.minesweeper.numeric_typography import NumericTypography
    game = generate_game(rows=5, columns=6, mine_count=4, status='new', seed=42)
    game['elapsed_seconds'] = 65
    appearance = None
    if mixed:
        appearance = NumericAppearance('#FFFFFF','#111111',padding_x=4,padding_y=4,border=True,
            geometry=SevenSegmentGeometry(slant_degrees=15) if style=='classic' else None,
            typography=NumericTypography(font_family='Tinos',size_scale=.75) if style!='classic' else None)
    options = dict(style=style,cell_size=24,zoom=.5,numeric_appearance=appearance,region_padding_scale=1.5)
    native, a = render_game_region(game, **options)
    explicit, b = render_game_region(game, numeric_scale=1., **options)
    assert native.tobytes() == explicit.tobytes() and a == b
    image, c = render_game_region(game, numeric_scale=2., **options)
    assert image.size == measure_game_region(5,6,remaining=4,elapsed=displayed_elapsed(style,65),numeric_scale=2.,**options)
    def size(box): return (box[2]-box[0],box[3]-box[1])
    assert size(a['boxes']['grid']) == size(c['boxes']['grid'])
    for name in ('mine_counter','timer'):
        assert a['numeric_displays'][name]['text'] == c['numeric_displays'][name]['text']
        assert size(c['boxes'][name])[1] > size(a['boxes'][name])[1]
        x,y,r,bottom = c['boxes'][name]
        for ch in c['numeric_displays'][name]['characters']:
            ix,iy,ir,ib = ch['ink_box']
            assert x-1e-6 <= ix < ir <= r+1e-6 and y-1e-6 <= iy < ib <= bottom+1e-6
    # The colon path check uses the actual prepared font outline.
    if style in ('microsoft','rounded'):
        family = 'Tinos' if mixed else ('Arimo' if style=='microsoft' else 'Nunito')
        assert min(legibility._colon_dot_dimensions(family, False)) > 0
