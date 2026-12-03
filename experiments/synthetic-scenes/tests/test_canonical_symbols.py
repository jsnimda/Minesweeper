"""Canonical native mappings, relative transforms, and design/base validation."""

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
def test_native_flags_share_canonical_geometry(style, design, base, fill, ink):
    from synthetic_scenes.minesweeper.symbols import draw_flag
    native = _image(draw_flag, style=style)
    explicit = _image(draw_flag, style=style, design=design, base=base, fill=fill, ink=ink)
    assert native.tobytes() == explicit.tobytes()


@pytest.mark.parametrize('style,variant,design,body', [
    ('classic', 'classic', 'classic', '#202020'),
    ('microsoft', 'classic', 'classic', '#49515b'),
    ('flat', 'classic', 'classic', '#202020'),
    ('rounded', 'classic', 'classic', '#202020'),
    ('google', 'classic', 'circle', None),
    ('windows7', 'classic', 'shaded', None),
    ('windows7', 'flower', 'flower', None),
])
def test_native_mines_share_canonical_geometry(style, variant, design, body):
    from synthetic_scenes.minesweeper.symbols import draw_mine
    native = _image(draw_mine, style=style, variant=variant)
    explicit = _image(draw_mine, style=style, design=design, body=body)
    assert native.tobytes() == explicit.tobytes()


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


def test_native_and_independent_shaded_use_same_custom_palette():
    from synthetic_scenes.minesweeper.symbols import draw_mine
    native = _image(draw_mine, style='windows7', body='#476890')
    independent = _image(draw_mine, style='windows7', design='shaded', body='#476890')
    assert native.tobytes() == independent.tobytes()
