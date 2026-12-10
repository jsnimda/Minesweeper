import pytest

from synthetic_scenes.minesweeper.legibility import fit_symbol, validate_capture_scale


def symbol(design, **kwargs):
    return dict(design=design, base='trapezium', scale=.8, sx=.85, sy=.85,
                rotation=0., dx=0., dy=0., flip=False) | kwargs


def test_circle_small_cell_enlarged_and_large_cell_unchanged():
    options = symbol('circle')
    result = fit_symbol('mine', options, size=8, pitch=8, capture_scale=(1., 1.), elevation=1.)
    assert result['multiplier'] == pytest.approx(5/2.72)
    assert result['native_dimensions'] == pytest.approx([5., 5.])
    assert result['minimum_met'] and result['within_safe_extent']
    large = fit_symbol('mine', options, size=32, pitch=32, capture_scale=(1., 1.), elevation=1.)
    assert large['multiplier'] == 1 and large['minimum_met']
    assert options == symbol('circle')


def test_native_detail_not_replaced_by_upscaling():
    result = fit_symbol('mine', symbol('circle'), size=8, pitch=8, capture_scale=(3., 3.), elevation=1.)
    assert result['native_dimensions'] == pytest.approx([5., 5.])
    assert result['final_dimensions'] == pytest.approx([15., 15.])
    assert result['minimum_met']


def test_downsampling_enlarges_before_capture():
    result = fit_symbol('mine', symbol('circle'), size=32, pitch=32, capture_scale=(.25, .25), elevation=1.)
    assert result['native_dimensions'] == pytest.approx([20., 20.])
    assert result['final_dimensions'] == pytest.approx([5., 5.])
    assert result['minimum_met']


@pytest.mark.parametrize('kind,design', [('flag', d) for d in ('classic', 'triangular', 'rectangular', 'swallowtail', 'waving')]
                         + [('mine', d) for d in ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb')])
def test_impossible_minimum_does_not_overflow(kind, design):
    options = symbol(design, rotation=20., dx=.05, dy=-.05, flip=True,
                     base='trapezium' if design == 'classic' else 'rounded')
    result = fit_symbol(kind, options, size=8, pitch=9, capture_scale=(.3, .4), elevation=.85)
    assert result['multiplier'] >= 1
    assert not result['minimum_met'] and result['within_safe_extent']


@pytest.mark.parametrize('scale', [(0,1), (1,), (float('nan'),1), ('1',1), (True,1)])
def test_invalid_capture_scale(scale):
    with pytest.raises(ValueError):
        validate_capture_scale(scale)


def test_font_measurement_and_native_constraint():
    skia = pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.legibility import fit_font
    factory = lambda pixels: skia.Font(None, pixels)
    original = factory(8*.6)
    result, record = fit_font(factory, size=8, scale=.6, sx=.9, sy=.9, dx=0, dy=0,
                              capture_scale=(2., 2.), elevation=1.)
    assert result.getSize() >= original.getSize()
    assert record['final_dimensions'] == pytest.approx([2*v for v in record['native_dimensions']])
    assert record['within_safe_extent'] or record['multiplier'] == 1.


def test_font_correction_with_measured_bounds(monkeypatch):
    # Exercise the search without Skia; a real-font test above covers the binding.
    import sys
    from types import SimpleNamespace
    from synthetic_scenes.minesweeper.legibility import fit_font
    class Bounds:
        def width(self): return self.w
        def height(self): return self.h
    class Font:
        def __init__(self, pixels): self.pixels = pixels
        def measureText(self, char, *, bounds):
            bounds.w = self.pixels * (.25 if char == '1' else .5)
            bounds.h = self.pixels * .7
    monkeypatch.setitem(sys.modules, 'skia', SimpleNamespace(Rect=Bounds))
    options = dict(scale=.6, sx=1., sy=1., dx=0., dy=0., capture_scale=(1., 1.), elevation=1.)
    font, record = fit_font(Font, size=8, **options)
    assert record['minimum_met'] and record['within_safe_extent']
    assert font.pixels == pytest.approx(5/.7, abs=.04)
    assert record['effective_scale'] == pytest.approx(font.pixels/8)
    _, large = fit_font(Font, size=32, **options)
    assert large['multiplier'] == 1.
    _, limited = fit_font(Font, size=8, **(options | {'capture_scale': (.5, .5)}))
    assert not limited['minimum_met'] and limited['within_safe_extent']
    assert limited['native_dimensions'][1] == pytest.approx(7.2, abs=.06)
