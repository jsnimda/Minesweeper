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


def test_downsampling_preserves_native_fit():
    result = fit_symbol('mine', symbol('circle'), size=32, pitch=32, capture_scale=(.25, .25), elevation=1.)
    assert result['native_dimensions'] == pytest.approx([10.88, 10.88])
    assert result['final_dimensions'] == pytest.approx([2.72, 2.72])
    assert result['minimum_met']


@pytest.mark.parametrize('kind,design', [('flag', d) for d in ('classic', 'triangular', 'rectangular', 'swallowtail', 'waving')]
                         + [('mine', d) for d in ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb')])
def test_impossible_minimum_does_not_overflow(kind, design):
    options = symbol(design, rotation=20., dx=.05, dy=-.05, flip=True,
                     base='trapezium' if design == 'classic' else 'rounded')
    result = fit_symbol(kind, options, size=8, pitch=9, capture_scale=(.3, .4), elevation=.85, minimum=(7, 7))
    assert result['multiplier'] >= 1
    assert not result['minimum_met'] and result['within_safe_extent']


@pytest.mark.parametrize('scale', [(0,1), (1,), (float('nan'),1), ('1',1), (True,1)])
def test_invalid_capture_scale(scale):
    with pytest.raises(ValueError):
        validate_capture_scale(scale)


def test_font_measurement_and_native_constraint():
    skia = pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.legibility import fit_font
    from synthetic_scenes.minesweeper.fonts import make_font
    factory = lambda pixels: make_font(None, pixels)
    original = factory(8*.6)
    result, record = fit_font(factory, size=8, scale=.6, sx=.9, sy=.9, dx=0, dy=0,
                              capture_scale=(2., 2.), elevation=1., minimum_glyph_height=5.)
    assert result.getSize() >= original.getSize()
    assert record['final_dimensions'] == pytest.approx([2*v for v in record['native_dimensions']])
    assert record['within_safe_extent'] or record['multiplier'] == 1.


def test_font_correction_with_measured_bounds():
    from synthetic_scenes.minesweeper.legibility import fit_font

    class Font:
        def __init__(self, pixels):
            self.pixels = pixels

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

    # Translating the outlines changes the drawing origin but not containment.
    translated = tuple((l + .3, t - .2, r + .3, b - .2) for l, t, r, b in outlines)
    _, shifted = fit_font(Font, size=8, **(options | {"outline_bounds": translated}))
    assert shifted["multiplier"] == pytest.approx(record["multiplier"])


def test_normalized_outline_cache_is_per_font_face(monkeypatch):
    import sys
    from types import SimpleNamespace
    from synthetic_scenes.minesweeper import legibility

    calls = []

    class ReferenceFont:
        def __init__(self, bold):
            self.bold = bold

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
    assert "symbol_legibility" not in disabled["style_parameters"]


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("glyph", ["2", "?", "*"])
@pytest.mark.parametrize("transform", [(1., 1., 0., 0.), (1.15, .9, .05, -.05)])
def test_centered_board_outline(glyph, transform):
    import skia
    from synthetic_scenes.minesweeper.drawing import font_for, font_text
    from synthetic_scenes.minesweeper.legibility import fit_font, FONT_GLYPHS

    sx, sy, dx, dy = transform
    font, fit = fit_font(lambda size: font_for("Arimo", size, False),
                         size=10, scale=.72, sx=sx, sy=sy, dx=dx, dy=dy,
                         minimum_glyph_height=8., elevation=1.)
    assert font.isSubpixel() and not font.isBaselineSnap()
    assert FONT_GLYPHS == "12345678?"

    class Canvas:
        def save(self): pass
        def restore(self): pass
        def translate(self, x, y): self.center = (x, y)
        def scale(self, x, y): self.scale_values = (x, y)
        def drawString(self, value, x, y, selected, paint):
            assert value == glyph and selected is font
            self.origin = x, y

    canvas = Canvas()
    canvas.center = (0., 0.)
    canvas.scale_values = (1., 1.)
    font_text(canvas, glyph, 5., 5., font, "#000000", 10, *transform)
    x, y = canvas.origin
    bounds = font.getPath(font.unicharToGlyph(ord(glyph))).computeTightBounds()
    assert canvas.scale_values == (sx, sy)
    assert canvas.center[0] + sx * (x + bounds.centerX()) == pytest.approx(5 + 10 * dx)
    assert canvas.center[1] + sy * (y + bounds.centerY()) == pytest.approx(5 + 10 * dy)
    if glyph == "2" and sx == 1.:
        assert x % 1 and y % 1
        surface = skia.Surface(10, 10)
        surface.getCanvas().clear(0)
        font_text(surface.getCanvas(), glyph, 5., 5., font, "#000000", 10)
        rows = surface.makeImageSnapshot().toarray()[:, :, 3].any(axis=1).nonzero()[0]
        assert rows[0] <= 9 - rows[-1]
    if glyph in FONT_GLYPHS and fit["within_safe_extent"]:
        assert bounds.width() * sx / 2 + abs(10 * dx) <= 4.501
        assert bounds.height() * sy / 2 + abs(10 * dy) <= 4.501


def test_missing_board_outline():
    from synthetic_scenes.minesweeper.fonts import tight_glyph_bounds

    class Font:
        def unicharToGlyph(self, code): return 0

    with pytest.raises(ValueError, match="No outline"):
        tight_glyph_bounds(Font(), "*")


@pytest.mark.parametrize("kind,design", [
    ("flag", d) for d in ("classic", "triangular", "rectangular", "swallowtail", "waving", "google")
] + [("mine", d) for d in ("classic", "circle", "shaded", "flower", "cartoon_bomb")])
@pytest.mark.parametrize("size", [8, 12, 16])
def test_symbol_native_fit(kind, design, size):
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

    policy = LegibilityPolicy.safe()
    target = getattr(policy, f"min_{kind}_size")
    options = symbol(design, sx=.65, sy=.85)
    args = dict(size=size, pitch=size, elevation=1., capture_scale=(1., 1.))
    original = fit_symbol(kind, options, minimum=(1, 1), **args)
    fit = fit_symbol(kind, options, minimum=target, **args)
    native = fit["native_dimensions"]
    assert native == pytest.approx([v * fit["multiplier"] for v in original["native_dimensions"]])
    assert fit["within_safe_extent"]
    assert fit["minimum_met"] == all(v + 1e-7 >= t for v, t in zip(native, target))
    if size == 16:
        assert fit["minimum_met"]
    for scales in ((.25, .5), (2., 3.)):
        args["capture_scale"] = scales
        other = fit_symbol(kind, options, minimum=target, **args)
        assert other.pop("final_dimensions") == pytest.approx([v * min(scales) for v in native])
        assert other == {k: v for k, v in fit.items() if k != "final_dimensions"}


@pytest.mark.parametrize("mine", ["circle", "asterisk"])
def test_compound_states_use_native_fits(mine):
    from synthetic_scenes.minesweeper.renderer import render_visual_board
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

    policy = LegibilityPolicy.safe()
    options = dict(style="windows7", cell_size=10, mine_design=mine, min_flag_size=policy.min_flag_size,
                   min_mine_size=policy.min_mine_size, minimum_glyph_height=policy.min_glyph_height)
    cells = [[10, 11, 12, 13, 14, 15]]
    image, meta = render_visual_board(cells, legibility_capture_scale=(1., 1.), **options)
    other, scaled = render_visual_board(cells, legibility_capture_scale=(.25, .5), **options)
    assert image.tobytes() == other.tobytes()
    records = meta["style_parameters"]["symbol_legibility"]
    assert records["flag"]["minimum_dimensions"] == [5, 7]
    assert records["font"]["minimum_glyph_height"] == 8
    if mine == "asterisk":
        assert "mine" not in records
    else:
        assert records["mine"]["minimum_dimensions"] == [7, 7]
    for kind, record in records.items():
        other_record = scaled["style_parameters"]["symbol_legibility"][kind]
        assert other_record["minimum_met"] == record["minimum_met"]
        assert other_record["native_dimensions"] == record["native_dimensions"]


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])
@pytest.mark.parametrize("size", [8, 64])
@pytest.mark.parametrize("enabled", [set(), {"font"}, {"flag"}, {"mine"}, {"font", "flag", "mine"}])
def test_independent_native_requirements(style, size, enabled):
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    cells = [[1, 14, 10, 11, 12, 13]]
    if style == "windows7":
        cells[0].append(15)
    options = dict(style=style, cell_size=size, mine_design="circle", font_scale=.6,
                   flag_scale=.7, mine_scale=.7)
    original, _ = render_visual_board(cells, **options)
    requirements = dict(minimum_glyph_height=5. if "font" in enabled else None,
                        min_flag_size=(3, 5) if "flag" in enabled else None,
                        min_mine_size=(5, 5) if "mine" in enabled else None)
    image, meta = render_visual_board(cells, **options, **requirements)
    records = meta["style_parameters"].get("symbol_legibility", {})
    assert set(records) == enabled
    if size == 64 or not enabled:
        assert image.tobytes() == original.tobytes()
        assert all(record["multiplier"] == 1 for record in records.values())
    for factor in (.5, 2.):
        captured, other = render_visual_board(cells, **options, **requirements,
                                              legibility_capture_scale=(factor, factor))
        assert captured.tobytes() == image.tobytes()
        for kind, record in records.items():
            scaled = other["style_parameters"]["symbol_legibility"][kind]
            assert scaled.pop("final_dimensions") == pytest.approx([v * factor for v in record["native_dimensions"]])
            assert scaled == {key: value for key, value in record.items() if key != "final_dimensions"}
