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
                              capture_scale=(2., 2.), elevation=1., minimum_glyph_height=5.)
    assert result.getSize() >= original.getSize()
    assert record['final_dimensions'] == pytest.approx([2*v for v in record['native_dimensions']])
    assert record['within_safe_extent'] or record['multiplier'] == 1.


def test_font_correction_with_measured_bounds(monkeypatch):
    # Oversized small-size metrics are used only for the drawing origin.
    import sys
    from types import SimpleNamespace
    from synthetic_scenes.minesweeper.legibility import fit_font

    class Bounds:
        def left(self): return -self.w / 2
        def right(self): return self.w / 2
        def top(self): return -self.h / 2
        def bottom(self): return self.h / 2

    class Font:
        def __init__(self, pixels): self.pixels = pixels
        def measureText(self, char, *, bounds):
            bounds.w = self.pixels * 1.5
            bounds.h = self.pixels * 1.5

    monkeypatch.setitem(sys.modules, "skia", SimpleNamespace(Rect=Bounds))
    outlines = ((-.125, -.35, .125, .35),) + ((-.25, -.35, .25, .35),) * 8
    options = dict(scale=.6, sx=1., sy=1., dx=0., dy=0., capture_scale=(1., 1.),
                   elevation=1., minimum_glyph_height=5., outline_bounds=outlines)
    font, record = fit_font(Font, size=8, **options)
    assert record["minimum_met"] and record["within_safe_extent"]
    assert font.pixels == pytest.approx(5/.7)
    assert record["effective_scale"] == pytest.approx(font.pixels/8)
    _, large = fit_font(Font, size=32, **options)
    assert large["multiplier"] == 1.
    _, limited = fit_font(Font, size=8, **(options | {"capture_scale": (.5, .5)}))
    assert limited["minimum_met"] and limited["within_safe_extent"]
    assert limited["multiplier"] == record["multiplier"]
    assert limited["final_dimensions"][1] == pytest.approx(2.5)
    _, safe = fit_font(Font, size=12, **(options | {"minimum_glyph_height": 8.}))
    assert safe["effective_scale"] > .9 and safe["minimum_met"]
    assert record["native_dimensions"][0] < 3
    _, narrow = fit_font(Font, size=8, **(options | {"outline_bounds": ((-.04, -.35, .04, .35),) * 9}))
    assert narrow["multiplier"] == record["multiplier"]
    assert narrow["minimum_met"]
    for axis in ("dx", "dy"):
        _, constrained = fit_font(Font, size=8, **(options | {axis: .1, "minimum_glyph_height": 8., "sx": 1.4}))
        assert constrained["within_safe_extent"] and not constrained["minimum_met"]
    _, capped = fit_font(Font, size=32, **(options | {"scale": .05, "minimum_glyph_height": 8.}))
    assert capped["multiplier"] == 4 and not capped["minimum_met"]
    _, upscaled = fit_font(Font, size=8, **(options | {"capture_scale": (2., 2.)}))
    assert upscaled["native_dimensions"] == pytest.approx(record["native_dimensions"])
    _, displaced = fit_font(Font, size=8, **(options | {"dy": .1, "minimum_glyph_height": 8.}))
    assert displaced["native_dimensions"][1] == pytest.approx(5.6)
    _, elevated = fit_font(Font, size=10, **(options | {"elevation": .8}))
    assert elevated["native_dimensions"][1] == pytest.approx(5.)

    # A shifted text metric origin can make the geometric candidate unsafe.
    class ShiftedFont(Font):
        def measureText(self, char, *, bounds):
            super().measureText(char, bounds=bounds)
            bounds.top = lambda: -bounds.h / 2 + self.pixels * .2
            bounds.bottom = lambda: bounds.h / 2 + self.pixels * .2

    _, shifted = fit_font(ShiftedFont, size=8, **options)
    assert 1. < shifted["multiplier"] < record["multiplier"]
    assert shifted["within_safe_extent"] and not shifted["minimum_met"]


def test_normalized_outline_cache_is_per_font_face(monkeypatch):
    import sys
    from types import SimpleNamespace
    from synthetic_scenes.minesweeper import legibility

    calls = []

    class ReferenceFont:
        def __init__(self, bold):
            self.bold = bold

        def setHinting(self, hinting):
            assert hinting == 0

        def setEmbeddedBitmaps(self, enabled):
            assert not enabled

        def unicharToGlyph(self, value):
            return value

        def getPath(self, glyph):
            width = 128. if self.bold else 64.
            return SimpleNamespace(isEmpty=lambda: False, computeTightBounds=lambda: SimpleNamespace(
                left=lambda: 0., top=lambda: -192., right=lambda: width, bottom=lambda: 0.,
            ))

    def font_for(family, pixels, bold):
        calls.append((family, pixels, bold))
        return ReferenceFont(bold)

    monkeypatch.setitem(sys.modules, "skia", SimpleNamespace(FontHinting=SimpleNamespace(kNone=0)))
    monkeypatch.setitem(sys.modules, "synthetic_scenes.minesweeper.drawing", SimpleNamespace(font_for=font_for))
    legibility.normalized_glyph_bounds.cache_clear()
    try:
        regular = legibility.normalized_glyph_bounds("Test face", False)
        assert regular is legibility.normalized_glyph_bounds("Test face", False)
        bold = legibility.normalized_glyph_bounds("Test face", True)
        assert regular == ((0., -.75, .25, 0.),) * 9
        assert bold == ((0., -.75, .5, 0.),) * 9
        assert calls == [("Test face", 256., False), ("Test face", 256., True)]
    finally:
        legibility.normalized_glyph_bounds.cache_clear()


@pytest.mark.usefixtures("prepared_fonts")
def test_native_board_glyphs_independent_of_capture():
    import numpy as np
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    cells = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 14]])
    options = dict(style="microsoft", cell_size=16, font_scale=.4, minimum_glyph_height=8.)
    image, meta = render_visual_board(cells, **options)
    record = meta["style_parameters"]["symbol_legibility"]["font"]
    assert record["minimum_met"] and record["multiplier"] > 1
    for factor in (.25, 2.):
        other, meta = render_visual_board(cells, **options, legibility_capture_scale=(factor, factor))
        assert image.tobytes() == other.tobytes()
        records = meta["style_parameters"]["symbol_legibility"]
        assert records["font"]["effective_scale"] == record["effective_scale"]
        assert records["font"]["minimum_met"]
        assert records["font"]["final_dimensions"][1] == pytest.approx(8 * factor)
    _, unraised = render_visual_board(cells, **options, microsoft_elevation=False)
    plain = unraised["style_parameters"]["symbol_legibility"]["font"]
    assert plain["effective_scale"] == pytest.approx(record["effective_scale"] * .95)
    _, disabled = render_visual_board(cells, legibility_capture_scale=(.5, .5))
    assert set(disabled["style_parameters"]["symbol_legibility"]) == {"flag", "mine"}
