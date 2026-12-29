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


def test_downsampling_strengthens_fit():
    result = fit_symbol('mine', symbol('circle'), size=32, pitch=32, capture_scale=(.25, .25), pitch_scale=(.25, .25), elevation=1.)
    assert result['native_dimensions'] == pytest.approx([20., 20.])
    assert result['final_dimensions'] == pytest.approx([5., 5.])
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
    _, generic = fit_font(Font, size=8, **(options | {"capture_scale": (.25, .5)}))
    assert generic["multiplier"] == record["multiplier"]
    assert generic["minimum_stage_dimensions"] == record["native_dimensions"]
    _, horizontal = fit_font(Font, size=8, **(options | {"pitch_scale": (.25, 2.)}))
    assert horizontal["multiplier"] == record["multiplier"]
    assert horizontal["minimum_stage_dimensions"] == pytest.approx([record["native_dimensions"][0] * .25, 5.])
    _, limited = fit_font(Font, size=8, **(options | {"capture_scale": (.5, .5), "pitch_scale": (.5, .5)}))
    assert not limited["minimum_met"] and limited["within_safe_extent"]
    assert limited["multiplier"] > record["multiplier"]
    assert limited["final_dimensions"][1] == pytest.approx(3.6)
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
def test_microsoft_glyphs_use_pitch_and_elevation():
    import numpy as np
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    cells = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 14]])
    options = dict(style="microsoft", cell_size=16, font_scale=.4, minimum_glyph_height=8.)
    image, meta = render_visual_board(cells, **options)
    record = meta["style_parameters"]["symbol_legibility"]["font"]
    assert record["minimum_met"] and record["multiplier"] > 1
    for factor in (.25, 2.):
        other, meta = render_visual_board(cells, **options, legibility_capture_scale=(factor, factor),
                                          legibility_pitch_scale=(factor, factor))
        scaled = meta["style_parameters"]["symbol_legibility"]["font"]
        assert scaled["minimum_met"] == (factor > 1)
        assert (image.tobytes() == other.tobytes()) == (factor > 1)
        assert scaled["final_dimensions"][1] == pytest.approx(scaled["native_dimensions"][1] * factor)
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
        args["capture_scale"] = args["pitch_scale"] = scales
        other = fit_symbol(kind, options, minimum=target, **args)
        resolved = other["native_dimensions"]
        assert other["final_dimensions"] == pytest.approx([v * min(scales) for v in resolved])
        assert other["minimum_stage_dimensions"] == pytest.approx([v * min(1., *scales) for v in resolved])
        assert other["multiplier"] >= fit["multiplier"]
        if min(scales) > 1:
            assert resolved == native


@pytest.mark.parametrize("mine", ["circle", "asterisk"])
def test_compound_states_use_minimum_stage_fits(mine):
    from synthetic_scenes.minesweeper.renderer import render_visual_board
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

    policy = LegibilityPolicy.safe()
    options = dict(style="windows7", cell_size=10, mine_design=mine, min_flag_size=policy.min_flag_size,
                   min_mine_size=policy.min_mine_size, minimum_glyph_height=policy.min_glyph_height)
    cells = [[10, 11, 12, 13, 14, 15]]
    _, meta = render_visual_board(cells, legibility_capture_scale=(1., 1.), **options)
    _, scaled = render_visual_board(cells, legibility_capture_scale=(.25, .5),
                                    legibility_pitch_scale=(.25, .5), **options)
    records = meta["style_parameters"]["symbol_legibility"]
    assert records["flag"]["minimum_dimensions"] == [5, 7]
    assert records["font"]["minimum_glyph_height"] == 8
    if mine == "asterisk":
        assert "mine" not in records
    else:
        assert records["mine"]["minimum_dimensions"] == [7, 7]
    for kind, record in records.items():
        other_record = scaled["style_parameters"]["symbol_legibility"][kind]
        assert not other_record["minimum_met"]
        assert other_record["multiplier"] >= record["multiplier"]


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
                                              legibility_capture_scale=(factor, factor), legibility_pitch_scale=(1., 1.))
        assert captured.tobytes() == image.tobytes()
        for kind, record in records.items():
            scaled = other["style_parameters"]["symbol_legibility"][kind]
            assert scaled.pop("final_dimensions") == pytest.approx([v * factor for v in record["native_dimensions"]])
            assert scaled == {key: value for key, value in record.items() if key != "final_dimensions"}


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("native,target", [(10, 24), (24, 24), (24, 16), (24, 10), (48, 12), (64, 10)])
def test_pitch_capture_fits_at_smallest_stage(native, target):
    from random import Random
    from synthetic_scenes.augmentation import augment_scene
    from synthetic_scenes.minesweeper.renderer import render_visual_board
    from synthetic_scenes.pitch_capture import capture_grid
    from synthetic_scenes.sampling.capture import sample_capture
    from synthetic_scenes.sampling.legibility import apply_board_legibility, sample_legibility
    from synthetic_scenes.sampling.policy import SamplingPolicy

    policy = SamplingPolicy(board={"target_pitch": True}, capture={"resize_probability": 0},
                            legibility={"min_glyph_height": 8., "min_flag_size": (5, 7), "min_mine_size": (7, 7)})
    rng = Random(12)
    capture = sample_capture(rng, policy=policy.capture)
    sampled = {"capture": capture["parameters"], "metadata": {"capture": capture["metadata"]}}
    options = dict(style="classic", cell_size=native, font_scale=.5, mine_design="circle",
                   flag_scale=.6, mine_scale=.75)

    def render(scales):
        apply_board_legibility(options, sample_legibility(policy.legibility), scales, pitch_scale=scales)
        image, board = render_visual_board([[1, 10, 11]], **options)
        return image, {"size": image.size, "boards": [board]}

    image, annotations = render((1., 1.))
    baseline = annotations["boards"][0]["style_parameters"]["symbol_legibility"]
    result, meta, _ = capture_grid(image, annotations, rng=rng, policy=policy, sampled=sampled,
                                   budget={"max_dimension": 512, "max_pixels": 512**2},
                                   rerender=render, target_pitch=target)
    assert result.size == (3 * target, target)
    records = meta["boards"][0]["style_parameters"]["symbol_legibility"]
    for kind, record in records.items():
        resolved = record["native_dimensions"]
        assert record["minimum_stage_dimensions"] == pytest.approx([v * min(1., target/native) for v in resolved])
        assert record["final_dimensions"] == pytest.approx([v * target/native for v in resolved])
        if target >= native:
            assert record["multiplier"] == baseline[kind]["multiplier"]
        else:
            assert record["multiplier"] > baseline[kind]["multiplier"]
    _, augmented = augment_scene(result, meta, resize_factor=.5)
    for kind, record in augmented["boards"][0]["style_parameters"]["symbol_legibility"].items():
        assert record["minimum_stage_dimensions"] == records[kind]["minimum_stage_dimensions"]
        assert record["minimum_met"] == records[kind]["minimum_met"]
        assert record["final_dimensions"] == pytest.approx([v * .5 for v in records[kind]["final_dimensions"]])
    for kind, record in records.items():
        width, height = record["minimum_stage_dimensions"]
        if kind == "font":
            assert record["minimum_met"] == (height >= 8. - 1e-7)
        else:
            minimum_width, minimum_height = record["minimum_dimensions"]
            assert record["minimum_met"] == (width >= minimum_width - 1e-7 and height >= minimum_height - 1e-7)


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("capture", [(.25, .5), (2., 3.)])
def test_generic_capture_excluded_even_with_pitch(capture):
    from synthetic_scenes.minesweeper.renderer import render_visual_board
    from synthetic_scenes.sampling.legibility import apply_board_legibility

    options = dict(cell_size=24, font_scale=.5, mine_design="circle", mine_scale=.75)
    requirements = dict(minimum_glyph_height=7., min_flag_size=(4, 6), min_mine_size=(6, 5))
    pitch = (.5, .75)
    apply_board_legibility(options, requirements, pitch, pitch_scale=pitch)
    image, meta = render_visual_board([[1, 10, 11]], **options)
    apply_board_legibility(options, requirements, capture, pitch_scale=pitch)
    other, scaled = render_visual_board([[1, 10, 11]], **options)
    assert image.tobytes() == other.tobytes()
    for kind, record in scaled["style_parameters"]["symbol_legibility"].items():
        original = meta["style_parameters"]["symbol_legibility"][kind]
        final = capture if kind == "font" else (min(capture),) * 2
        stage = pitch if kind == "font" else (min(pitch),) * 2
        assert record["final_dimensions"] == pytest.approx([v * s for v, s in zip(record["native_dimensions"], final)])
        assert record["minimum_stage_dimensions"] == pytest.approx([v * s for v, s in zip(record["native_dimensions"], stage)])
        assert record["multiplier"] == original["multiplier"]
        assert record["minimum_met"] == original["minimum_met"]


@pytest.mark.parametrize("pitch", [(.4, 2.), (2., .4)])
def test_rotated_symbol_uses_smaller_axis(pitch):
    options = symbol("circle", scale=1., sx=1., sy=1., rotation=10.)
    args = dict(size=24, pitch=24, elevation=1., minimum=(6, 7), capture_scale=(.75, 1.5))
    generic = fit_symbol("mine", options, **args)
    assert generic["multiplier"] == 1.
    assert generic["minimum_stage_dimensions"] == generic["native_dimensions"]
    record = fit_symbol("mine", options, pitch_scale=pitch, **args)
    assert record["multiplier"] == pytest.approx(7 / 4.8)
    assert record["minimum_stage_dimensions"] == pytest.approx([7., 7.])
    assert record["final_dimensions"] == pytest.approx([13.125, 13.125])
    assert record["minimum_met"]


@pytest.mark.usefixtures("prepared_fonts")
def test_omitted_pitch_scale_excludes_generic_capture():
    from synthetic_scenes.augmentation import augment_scene
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    options = dict(cell_size=24, font_scale=.5, minimum_glyph_height=8., min_flag_size=(5, 7),
                   min_mine_size=(7, 7), mine_design="circle", mine_rotation=20.)
    image, board = render_visual_board([[1, 10, 11]], **options)
    other, scaled = render_visual_board([[1, 10, 11]], legibility_capture_scale=(.25, .5), **options)
    assert image.tobytes() == other.tobytes()
    records = board["style_parameters"]["symbol_legibility"]
    for kind, record in scaled["style_parameters"]["symbol_legibility"].items():
        assert record["multiplier"] == records[kind]["multiplier"]
        assert record["minimum_stage_dimensions"] == record["native_dimensions"]
        assert record["minimum_met"] == records[kind]["minimum_met"]
    _, captured = augment_scene(image, {"boards": [board]}, resize_factor=.31)
    sx, sy = captured["augmentations"][0]["actual_scale"]
    assert sx != sy
    for kind, record in captured["boards"][0]["style_parameters"]["symbol_legibility"].items():
        factors = (sx, sy) if kind == "font" else (min(sx, sy),) * 2
        assert record["final_dimensions"] == pytest.approx([v * s for v, s in zip(record["native_dimensions"], factors)])
        assert record["minimum_stage_dimensions"] == records[kind]["minimum_stage_dimensions"]
