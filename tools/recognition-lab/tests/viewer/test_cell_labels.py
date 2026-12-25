import pytest
import skia

from recognition_lab.viewer.cell_labels import CellLabels, layout


@pytest.mark.parametrize('dpr', [1, 1.5, 2, 3])
@pytest.mark.parametrize('text', ['0%', '1%', '17%', '99%', '100%', '<1%', '>99%'])
def test_adaptive_probability(dpr, text):
    sizes = []
    for width in (80, 29, 24, 20, 12):
        label, = layout(width, 40, dpr, dpr, (('probability', text),))
        sizes.append(label.font.getSize() * dpr)
        left, top, right, bottom = label.bounds
        assert 0 <= left < right <= width
        assert 0 <= top < bottom <= 40
        assert left + right == pytest.approx(width)
        assert top <= 20 <= bottom
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] == pytest.approx(20)
    assert sizes[-1] < sizes[0]


@pytest.mark.parametrize('kinds', ['n', 's', 'p', 'np', 'sp', 'ns', 'nsp'])
def test_slots(kinds):
    labels = {'n': ('name', 'AA'), 's': ('state', 'WF'), 'p': ('probability', '>99%')}
    result = layout(27.25, 43.5, 2, 2, tuple(labels[k] for k in kinds))
    assert [item.text for item in result] == [labels[k][1] for k in kinds]
    bottom = 0
    for item in result:
        left, top, right, end = item.bounds
        assert 0 <= left < right <= 27.25
        assert bottom <= top < end <= 43.5
        bottom = end


def test_tiny_and_narrow():
    labels = (('name', 'AA'), ('state', 'H'), ('probability', '0%'))
    assert not layout(2, 2, 1, 1, labels)
    assert not layout(24, 10, 1, 1, labels)
    assert layout(14, 55, 1, 1, labels[:1])
    assert layout(200, 200, 1, 1, labels[1:2])[0].font.getSize() == 20


def test_fractional_clip_and_absent_labels():
    surface = skia.Surface(64, 64)
    canvas = surface.getCanvas()
    canvas.clear(0)
    canvas.clipRect(skia.Rect.MakeLTRB(0, 0, 25, 64))
    batch = CellLabels(1, 1)
    rect = skia.Rect.MakeLTRB(10.25, 4.5, 39.75, 30.5)
    batch.add(rect, 'state', 'H', opacity=0)
    batch.add(rect, 'name', None)
    hits = []
    batch.add(rect, 'probability', '50%', hit=(hits, None, (0, 0)))
    batch.draw(canvas)
    left, top, right, bottom = hits[0].bounds
    assert left + right == pytest.approx(50)
    assert top < 17.5 < bottom
    pixels = surface.makeImageSnapshot().toarray()
    assert pixels.any()
    assert not pixels[:, 25:].any()
    assert not pixels[31:].any()


@pytest.mark.parametrize('dpr', [1, 1.5, 2, 3])
def test_fractional_transform_and_font_limits(dpr):
    zoom = 1.37
    mag = zoom * dpr
    labels = (('name', 'AA'), ('state', 'FM'), ('probability', '>99%'))
    rect = skia.Rect.MakeXYWH(3.25, 4.5, 38.25, 65.5)
    surface = skia.Surface(320, 320)
    canvas = surface.getCanvas()
    canvas.clear(0)
    canvas.scale(dpr, dpr)
    canvas.translate(.25, .5)
    canvas.scale(zoom, zoom)
    batch = CellLabels(mag, dpr)
    for kind, text in reversed(labels):
        batch.add(rect, kind, text)
    batch.draw(canvas)
    placements = layout(rect.width(), rect.height(), mag, dpr, labels)
    assert len(placements) == 3
    for item in placements:
        assert 3 <= item.font.getSize() * mag <= 20.001
    pixels = surface.makeImageSnapshot().toarray()
    ys, xs = pixels[:, :, 3].nonzero()
    assert xs.min() >= int(rect.left() * mag + .25 * dpr)
    assert xs.max() < rect.right() * mag + .25 * dpr
    assert ys.min() >= int(rect.top() * mag + .5 * dpr)
    assert ys.max() < rect.bottom() * mag + .5 * dpr


@pytest.mark.parametrize('height', [12, 24, 60])
def test_selectable_stack_excludes_name_and_dropped_rows(height):
    rect = skia.Rect.MakeXYWH(3.25, 4.5, 32, height)
    hits = []
    batch = CellLabels(1, 1)
    labels = (('name', 'AA'), ('state', 'H'), ('probability', '0%'))
    for kind, text in labels:
        batch.add(rect, kind, text, hit=None if kind == 'name' else (hits, 'owner', (0, 0)))
    batch.draw(skia.Surface(64, 80).getCanvas())
    hit, = hits
    result = layout(32, height, 1, 1, labels)
    visible = [item for item in result if item.kind != 'name']
    left, top, right, bottom = hit.bounds
    assert top == pytest.approx(rect.top() + visible[0].bounds[1])
    assert bottom == pytest.approx(rect.top() + visible[-1].bounds[3])
    assert rect.left() <= left < right <= rect.right()
    assert rect.top() <= top < bottom <= rect.bottom()
    for item in visible:
        assert left <= rect.left() + item.bounds[0]
        assert right >= rect.left() + item.bounds[2]
    if result[0].kind == 'name':
        assert top >= rect.top() + result[0].bounds[3]


def test_impossible_string_and_missing_probability_recenter():
    name = ('name', 'AA')
    state = ('state', 'H')
    probability = ('probability', '>99%')
    for impossible in [('name', 'W' * 40), ('probability', '100%' * 10)]:
        width = 12
        expected = (state, probability) if impossible[0] == 'name' else (name, state)
        labels = (impossible, state, probability) if impossible[0] == 'name' else (name, state, impossible)
        if impossible[0] == 'name':
            width = 32
        assert layout(width, 40, 1, 1, labels) == layout(width, 40, 1, 1, expected)
    assert [item.kind for item in layout(32, 20, 1, 1, (name, state, probability))] == ['state']


def test_invisible_probability_does_not_promote_coincident_grid():
    rect = skia.Rect.MakeWH(12, 12)
    batch = CellLabels(1, 1)
    hits = []
    for owner in (1, 2):
        batch.add(rect, 'state', 'H', board_id=owner, hit=(hits, owner, (0, 0)))
    batch.add(rect, 'probability', '100%', board_id=1, hit=(hits, 1, (0, 0)))
    batch.draw(skia.Surface(32, 40).getCanvas())
    assert [hit.identity for hit in hits] == [1, 2]
    assert hits[0].bounds == hits[1].bounds


@pytest.mark.parametrize('background', [skia.ColorWHITE, skia.ColorBLACK])
def test_plain_recognition_and_stacked_opacity(background):
    surface = skia.Surface(64, 64)
    canvas = surface.getCanvas()
    rect = skia.Rect.MakeWH(48, 60)
    batch = CellLabels(1, 1)
    batch.add(rect, 'state', 'H', opacity=.5)
    canvas.clear(background)
    batch.draw(canvas)
    plain = surface.makeImageSnapshot().toarray()
    if background == skia.ColorWHITE:
        assert (plain == 255).all()
    else:
        assert 125 <= plain[:, :, :3].max() <= 129
    batch.add(rect, 'probability', '100%')
    canvas.clear(background)
    batch.draw(canvas)
    stacked = surface.makeImageSnapshot().toarray()
    assert stacked[30:, :, :3].max() == 255
    if background == skia.ColorWHITE:
        assert (stacked == 255).all()
    else:
        assert stacked[:30, :, :3].max() <= 129


@pytest.mark.parametrize('dpr', [1, 1.5, 2, 3])
@pytest.mark.parametrize('text', ['H', 'WF'])
def test_original_recognition_size_and_position(dpr, text):
    from recognition_lab.viewer.rendering import label_typeface

    for zoom in (.4, .75, 1.3, 3):
        mag = zoom * dpr
        width, height = 30.25, 36.5
        state = ('state', text)
        original, = layout(width, height, mag, dpr, (state,))
        size = min(height * .62, width * (.42 if len(text) > 1 else .65), 20 / mag)
        font = skia.Font(label_typeface(), size)
        assert original.font.getSize() == font.getSize()
        assert original.x == (width - font.measureText(text)) / 2
        assert original.baseline == height / 2 + size * .36
        for labels in ((('name', 'AA'), state), (state, ('probability', '100%')),
                       (('name', 'AB'), state, ('probability', '>99%'))):
            fixed, = [item for item in layout(width, height, mag, dpr, labels) if item.kind == 'state']
            assert (fixed.x, fixed.baseline, fixed.font.getSize()) == (
                original.x, original.baseline, original.font.getSize())


@pytest.mark.parametrize('kind,text', [('state', 'H'), ('name', 'AB'), ('probability', '100%')])
def test_physical_threshold_and_zoom_out(kind, text):
    labels = ((kind, text),)
    assert not layout(12, 24, .999, 2, labels)
    assert layout(12, 24, 1, 2, labels)
    sizes = [layout(24, 36, mag, 2, labels)[0].font.getSize() * mag for mag in (.5, 1, 2, 4)]
    assert sizes == sorted(sizes)
    assert sizes[0] < sizes[-1] <= 20.001


@pytest.mark.parametrize('text', ['A', 'AA', 'AB', 'WXYZ'])
def test_variable_names_fit_and_center(text):
    for width in (24, 32, 64):
        item, = layout(width, 50, 1, 1, (('name', text),))
        left, top, right, bottom = item.bounds
        assert 0 <= left < right <= width
        assert left + right == pytest.approx(width)
        assert top < 25 < bottom
        assert item.font.getSize() <= min(20, width * (.42 if len(text) > 1 else .65)) + .001


def test_fixed_recognition_raster_in_combined_stack():
    rect = skia.Rect.MakeXYWH(4.25, 3.5, 32.5, 42.75)
    def raster(kinds):
        surface = skia.Surface(128, 128)
        canvas = surface.getCanvas()
        canvas.clear(0)
        canvas.scale(2, 2)
        batch = CellLabels(2, 2)
        for kind, text in kinds:
            batch.add(rect, kind, text, opacity=.4 if kind == 'state' else 1)
        batch.draw(canvas)
        return surface.makeImageSnapshot().toarray()

    state = ('state', 'WF')
    name = ('name', 'AA')
    probability = ('probability', '>99%')
    plain = raster((state,))
    combined = raster((name, state, probability))
    assert (plain[32:65] == combined[32:65]).all()
    assert (combined[:32, :, 3] > 0).any()
    assert (combined[65:, :, 3] > 0).any()
    assert (combined[combined[:, :, 3] > 0, :3] == 255).all()
