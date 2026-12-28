"""Canonical default mappings, relative transforms, and design/base validation."""

import pytest

from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize('design,bases', [
    ('classic', ('trapezium', 'stepped')),
    ('triangular', ('none', 'rounded')),
    ('rectangular', ('none', 'rounded')),
    ('swallowtail', ('none', 'rounded')),
    ('waving', ('none', 'rounded')),
])
def test_flag_base_validation(design, bases):
    for base in ('trapezium', 'stepped', 'none', 'rounded'):
        if base in bases:
            assert GameAppearance(flag_design=design, flag_base=base).flag_base == base
        else:
            with pytest.raises(ValueError):
                GameAppearance(flag_design=design, flag_base=base)


@pytest.mark.parametrize('field,value', [
    ('flag_design', 'outline'), ('mine_design', 'naval'),
    ('mine_design', 'rounded_spikes'), ('mine_design', 'outline'), ('mine_design', 'gear'),
    ('flag_stroke_width', .05), ('mine_stroke_width', .05),
])
def test_obsolete_configuration_is_rejected(field, value):
    with pytest.raises(ValueError):
        GameAppearance.model_validate({field: value})


def _image(draw, **kwargs):
    import skia
    from PIL import Image
    surface = skia.Surface(128, 128)
    surface.getCanvas().clear(skia.ColorTRANSPARENT)
    draw(surface.getCanvas(), 32, 32, 64, **kwargs)
    pixels = surface.makeImageSnapshot().toarray(
        colorType=skia.ColorType.kRGBA_8888_ColorType,
        alphaType=skia.AlphaType.kUnpremul_AlphaType,
    )
    return Image.fromarray(pixels)


@pytest.mark.parametrize('style,design,base,fill,ink', [
    ('classic', 'classic', 'trapezium', '#e02020', '#202020'),
    ('windows7', 'classic', 'trapezium', '#e02020', '#202020'),
    ('microsoft', 'triangular', 'rounded', '#c82738', '#343b44'),
    ('google', 'triangular', 'none', '#ef4136', '#7d2926'),
    ('flat', 'triangular', 'none', '#c82738', '#343b44'),
    ('rounded', 'triangular', 'none', '#c82738', '#343b44'),
])
def test_default_flags_share_canonical_geometry(style, design, base, fill, ink):
    from synthetic_scenes.minesweeper.symbols import draw_flag
    default = _image(draw_flag, style=style)
    explicit = _image(draw_flag, style=style, design=design, base=base, fill=fill, ink=ink)
    assert default.tobytes() == explicit.tobytes()


@pytest.mark.parametrize('style,variant,design,body', [
    ('classic', 'classic', 'classic', '#202020'),
    ('microsoft', 'classic', 'classic', '#49515b'),
    ('flat', 'classic', 'classic', '#202020'),
    ('rounded', 'classic', 'classic', '#202020'),
    ('google', 'classic', 'circle', None),
    ('windows7', 'classic', 'shaded', None),
    ('windows7', 'flower', 'flower', None),
])
def test_default_mines_share_canonical_geometry(style, variant, design, body):
    from synthetic_scenes.minesweeper.symbols import draw_mine
    default = _image(draw_mine, style=style, variant=variant)
    explicit = _image(draw_mine, style=style, design=design, body=body)
    assert default.tobytes() == explicit.tobytes()


@pytest.mark.parametrize('kind', ['flag', 'mine'])
def test_relative_scale_and_pitch_displacement(kind):
    from synthetic_scenes.minesweeper.symbols import draw_flag, draw_mine
    draw = draw_flag if kind == 'flag' else draw_mine
    options = {'style': 'classic', 'design': 'classic'}
    boxes = [_image(draw, scale=scale, **options).getchannel('A').getbbox()
             for scale in (.75, 1.0, 1.25)]
    widths = [box[2] - box[0] for box in boxes]
    assert widths[0] < widths[1] < widths[2]
    original = _image(draw, pitch=80, **options).getchannel('A').getbbox()
    displaced = _image(draw, pitch=80, dx=.1, dy=-.1, **options).getchannel('A').getbbox()
    assert displaced == (original[0] + 8, original[1] - 8, original[2] + 8, original[3] - 8)


def test_transform_orders_scale_rotation_and_pitch_displacement():
    from synthetic_scenes.minesweeper.symbols import _transform

    class RecordingCanvas:
        def __init__(self):
            self.calls = []
        def save(self):
            self.calls.append(('save',))
        def restore(self):
            self.calls.append(('restore',))
        def translate(self, *values):
            self.calls.append(('translate', *values))
        def rotate(self, *values):
            self.calls.append(('rotate', *values))
        def scale(self, *values):
            self.calls.append(('scale', *values))

    canvas = RecordingCanvas()
    with _transform(canvas, 10, 20, 40, 50, 1.25, .8, 1.2, True, .1, -.2, 15):
        pass
    assert canvas.calls == [
        ('save',), ('translate', 35, 30), ('rotate', 15),
        ('scale', -1.0, 1.5), ('translate', -20, -20), ('restore',),
    ]


def test_waving_banner_uses_supplied_quadratic_bounds(monkeypatch):
    from synthetic_scenes.minesweeper import symbols

    class Canvas:
        def save(self): pass
        def restore(self): pass
        def translate(self, *args): pass
        def rotate(self, *args): pass
        def scale(self, *args): pass
        def drawPath(self, path, paint): self.path = path

    monkeypatch.setattr(symbols, 'line', lambda *args: None)
    canvas = Canvas()
    symbols.draw_flag(canvas, 0, 0, 96, 'flat', design='waving')
    bounds = canvas.path.computeTightBounds()
    assert (bounds.left(), bounds.top(), bounds.right(), bounds.bottom()) == pytest.approx(
        (37.44, 16.78, 74.88, 47.54), abs=1e-4)


def test_shaded_mine_geometry_and_draw_order(monkeypatch):
    import math
    from types import SimpleNamespace
    import skia
    from synthetic_scenes.minesweeper import symbols

    gradients = []
    class GradientShader:
        @staticmethod
        def MakeRadial(center, radius, colors, positions):
            gradients.append(('radial', (center.x(), center.y()), radius, colors, positions))
            return skia.GradientShader.MakeRadial(center, radius, colors, positions)
        @staticmethod
        def MakeLinear(points, colors, positions):
            gradients.append(('linear', [(point.x(), point.y()) for point in points], colors, positions))
            return skia.GradientShader.MakeLinear(points, colors, positions)

    monkeypatch.setattr(symbols, 'skia', SimpleNamespace(
        Paint=skia.Paint, Point=skia.Point, Path=skia.Path, Rect=skia.Rect,
        ColorSetARGB=skia.ColorSetARGB, GradientShader=GradientShader,
    ))
    events = []
    monkeypatch.setattr(symbols, 'polygon', lambda canvas, points, fill: events.append(('spike', points, fill)))

    class Canvas:
        def drawCircle(self, x, y, radius, paint): events.append(('body', x, y, radius))
        def save(self): events.append(('save',))
        def restore(self): events.append(('restore',))
        def clipPath(self, *args, **kwargs): events.append(('clip',))
        def translate(self, *args): events.append(('translate', *args))
        def rotate(self, *args): events.append(('rotate', *args))
        def drawOval(self, bounds, paint):
            events.append(('highlight', bounds.left(), bounds.top(), bounds.right(), bounds.bottom()))

    symbols._metal_mine(Canvas(), 0, 0, 96, None)
    assert [event[0] for event in events] == ['spike'] * 8 + [
        'body', 'save', 'clip', 'translate', 'rotate', 'highlight', 'restore']
    assert events[0][1] == [(43, 29), (48, 11), (53, 29)]
    assert all(event[2] == '#65717e' for event in events[:8])
    assert events[2][1][1] == pytest.approx((85, 48))
    assert math.dist(events[4][1][1], (48, 48)) == pytest.approx(37)
    assert events[8] == ('body', 48, 48, 25)
    assert events[11:14] == [('translate', 45, 35), ('rotate', -15), ('highlight', -17, -8, 17, 8)]
    assert gradients[0][0:3] == ('radial', (42, 35.5), 40)
    assert gradients[0][3:] == ([symbols.color(value) for value in
        ('#c9d5df', '#8998a8', '#475564', '#252f3a')], [0., .4, .75, 1.])
    assert gradients[1] == ('linear', [(0, -8), (0, 8)],
        [skia.ColorSetARGB(242, 255, 255, 255), skia.ColorSetARGB(38, 255, 255, 255)], [0., 1.])


def test_default_and_independent_shaded_use_same_custom_palette():
    from synthetic_scenes.minesweeper.symbols import draw_mine
    default = _image(draw_mine, style='windows7', body='#476890')
    independent = _image(draw_mine, style='windows7', design='shaded', body='#476890')
    assert default.tobytes() == independent.tobytes()


def test_symbol_resolution_preserves_default_and_explicit_fallbacks():
    from synthetic_scenes.minesweeper.symbols import resolve_flag, resolve_mine

    default = resolve_flag("microsoft")
    explicit = resolve_flag("microsoft", design="triangular")
    assert default["base"] == "rounded"
    assert explicit["base"] == "none"
    assert default["fill"] != explicit["fill"]
    assert resolve_flag("microsoft", fill="#123456")["fill"] == "#123456"
    assert resolve_mine("windows7", "classic")["design"] == "shaded"
    assert resolve_mine("windows7", "flower")["design"] == "flower"
    assert resolve_mine("windows7", "flower", design="circle")["design"] == "circle"
    assert resolve_mine("google")["body"] is None
    assert resolve_mine("google", design="circle", body="#123456")["body"] == "#123456"
    assert resolve_mine("google")["uses_default_design"] is True
    assert resolve_mine("google", design="circle")["uses_default_design"] is False


@pytest.mark.parametrize("kind,style,options", [
    ("flag", "microsoft", {}),
    ("flag", "microsoft", {"design": "triangular", "fill": "#123456"}),
    ("mine", "windows7", {"variant": "flower"}),
    ("mine", "google", {"design": "circle", "body": "#123456"}),
])
def test_resolved_and_standalone_symbol_drawing_match(kind, style, options):
    import skia
    from synthetic_scenes.minesweeper.symbols import (
        _draw_resolved_flag, _draw_resolved_mine, draw_flag, draw_mine, resolve_flag, resolve_mine,
    )

    standalone = skia.Surface(96, 96)
    resolved = skia.Surface(96, 96)
    for surface in (standalone, resolved):
        surface.getCanvas().clear(skia.ColorWHITE)
    if kind == "flag":
        draw_flag(standalone.getCanvas(), 0, 0, 96, style, **options)
        _draw_resolved_flag(resolved.getCanvas(), 0, 0, 96, **resolve_flag(style, **options))
    else:
        draw_mine(standalone.getCanvas(), 0, 0, 96, style, **options)
        _draw_resolved_mine(resolved.getCanvas(), 0, 0, 96, **resolve_mine(style, **options))
    assert standalone.makeImageSnapshot().toarray().tobytes() == resolved.makeImageSnapshot().toarray().tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_symbol_resolution_occurs_once_per_board(monkeypatch):
    import numpy as np

    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game

    counts = {"flag": 0, "mine": 0}
    original_flag = renderer.resolve_flag
    original_mine = renderer.resolve_mine

    def resolve_flag(*args, **kwargs):
        counts["flag"] += 1
        return original_flag(*args, **kwargs)

    def resolve_mine(*args, **kwargs):
        counts["mine"] += 1
        return original_mine(*args, **kwargs)

    monkeypatch.setattr(renderer, "resolve_flag", resolve_flag)
    monkeypatch.setattr(renderer, "resolve_mine", resolve_mine)
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=2, columns=3, mine_count=0, seed=4)
    cells = np.array([
        [CellState.FLAG, CellState.FLAG, CellState.MINE],
        [CellState.MINE, CellState.WRONG_FLAG, CellState.EXPLODED_MINE],
    ])
    renderer.render_board(game, visible_cells=cells, flag_design="waving", mine_design="circle")
    assert counts == {"flag": 1, "mine": 1}


def test_google_silhouette_and_schema():
    from synthetic_scenes.minesweeper.renderer import render_visual_board
    from synthetic_scenes.minesweeper.symbols import resolve_flag

    appearance = GameAppearance(flag_design="google", mine_design="asterisk", flag_base="none")
    assert GameAppearance.model_validate_json(appearance.model_dump_json()) == appearance
    assert resolve_flag("google")["design"] == "triangular"
    with pytest.raises(ValueError):
        resolve_flag("classic", design="google", base="rounded")
    image, _ = render_visual_board([[10]], cell_size=100, flag_design="google",
                                   palette_override={"flag_fill": "#123456", "flag_ink": "#ffffff"})
    for point in [(50, 30), (36, 60), (25, 83)]:
        assert image.getpixel(point)[:3] == (18, 52, 86)


@pytest.mark.parametrize("change", [
    {"font_family": "Roboto"}, {"bold": False}, {"font_scale": .4},
    {"font_sx": 1.3}, {"font_sy": .7}, {"font_dx": .08}, {"font_dy": -.08},
])
def test_asterisk_uses_digit_typography(change):
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    options = dict(mine_design="asterisk", cell_size=64, font_family="Arimo", bold=True)
    original, _ = render_visual_board([[11]], **options)
    changed, _ = render_visual_board([[11]], **(options | change))
    assert changed.tobytes() != original.tobytes()


@pytest.mark.parametrize("fit", [False, True])
def test_asterisk_ignores_graphical_transforms(fit):
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    options = dict(style="windows7", cell_size=16, mine_design="asterisk", font_scale=.4)
    if fit:
        options.update(legibility_capture_scale=(.5, .5), minimum_glyph_height=8.)
    states = [[11, 12, 13, 15]]
    image, meta = render_visual_board(states, **options)
    moved, _ = render_visual_board(states, **options, mine_scale=.6, mine_rotation=15., mine_flip=True,
                                   mine_sx=.9, mine_sy=1.1, mine_dx=.03, mine_dy=.02)
    assert image.tobytes() == moved.tobytes()
    if fit:
        records = meta["style_parameters"]["symbol_legibility"]
        assert set(records) == {"font", "flag"}
        multiplier = records["font"]["multiplier"]
        assert multiplier > 1
        explicit, _ = render_visual_board(states, style="windows7", cell_size=16,
                                          mine_design="asterisk", font_scale=.4*multiplier,
                                          legibility_capture_scale=(.5, .5))
        assert image.tobytes() == explicit.tobytes()


@pytest.mark.parametrize("design", ["classic", "circle", "shaded", "flower", "cartoon_bomb"])
def test_graphical_mines_ignore_typography(design):
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    options = dict(style="windows7", cell_size=64, mine_design=design, mine_rotation=12.)
    states = [[11, 12, 13, 15]]
    original, _ = render_visual_board(states, **options)
    changed, _ = render_visual_board(states, **options, font_family="Arimo", bold=False,
                                     font_scale=.4, font_sx=.8, font_sy=1.2, font_dx=.08, font_dy=-.08)
    assert changed.tobytes() == original.tobytes()


def test_asterisk_compound_colors_and_order():
    from synthetic_scenes.minesweeper.renderer import render_visual_board

    palette = dict(mine_body="#123456", exploded_fill="#abcefa", wrong_flag_cross="#ff00ff")
    image, _ = render_visual_board([[11, 12, 13]], cell_size=96, mine_design="asterisk",
                                   palette_override=palette)
    for index in range(3):
        cell = image.crop((index*96, 0, (index+1)*96, 96))
        assert any(rgb == (18, 52, 86) for _, rgb in cell.convert("RGB").getcolors(96*96))
    assert image.getpixel((96+12, 12))[:3] == (171, 206, 250)
    assert image.getpixel((2*96+48, 48))[:3] == (255, 0, 255)


def test_symbol_sampling_weights():
    from synthetic_scenes.sampling.constants.appearance.flag import FLAG_DESIGN_WEIGHTS
    from synthetic_scenes.sampling.constants.appearance.mine import MINE_DESIGN_WEIGHTS

    assert FLAG_DESIGN_WEIGHTS == dict(classic=25, triangular=35, rectangular=15, swallowtail=15, waving=10)
    assert MINE_DESIGN_WEIGHTS == dict(classic=40, circle=20, shaded=15, flower=15, cartoon_bomb=10)
