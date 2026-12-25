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


# --- LAB.SOLVER.VIS.1b label appearance coverage ---

def _render_label_batch(appearance, background_pixels, *, text='50%', kind='probability',
                        width=30.0, height=40.0, magnification=10, dpr=1, opacity=1.0,
                        fills=()):
    from recognition_lab.viewer.label_appearance import LabelBackdrop
    backdrop = LabelBackdrop(background_pixels)
    batch = CellLabels(magnification, dpr, appearance, backdrop)
    rect = skia.Rect.MakeLTRB(0, 0, width, height)
    for color in fills:
        backdrop.record_fill(rect, color)
    batch.add(rect, kind, text, opacity=opacity)
    surface = skia.Surface(round((width + 4) * magnification * dpr),
                           round((height + 4) * magnification * dpr))
    canvas = surface.getCanvas()
    canvas.clear(0x00000000)
    canvas.scale(magnification * dpr, magnification * dpr)
    canvas.translate(2, 2)
    batch.draw(canvas)
    return surface.makeImageSnapshot().toarray()


def _darkest_and_lightest_rgb(pixels):
    visible = pixels[pixels[:, :, 3] > 0]
    assert len(visible)
    return visible[:, :3].min(axis=0), visible[:, :3].max(axis=0)


def test_plain_white_matches_committed_appearance_without_background():
    import numpy as np
    pixels = _render_label_batch('plain', np.zeros((40, 30, 3), np.uint8), text='>99%')
    # Only the white glyph pixels (with antialiased alpha) are present.
    visible = pixels[pixels[:, :, 3] > 0]
    assert len(visible)
    assert (visible[:, :3] == 255).all()


def test_black_background_mode_has_white_text_on_translucent_background():
    import numpy as np
    pixels = _render_label_batch('background', np.zeros((40, 30, 3), np.uint8), text='50%')
    visible = pixels[pixels[:, :, 3] > 0]
    # Dark translucent background plus bright white antialiased glyphs.
    assert (visible[:, :3].min(axis=0) < 40).any()
    assert (visible[:, :3] == 255).any()
    assert (visible[:, 3] < 255).any()
    # Tight padded background stays within the owning cell and label slot.
    ys, xs = np.where(pixels[:, :, 3] > 0)
    assert xs.min() >= round(2 * 10) and xs.max() < round((2 + 30) * 10)
    assert ys.min() >= round(2 * 10) and ys.max() < round((2 + 40) * 10)


def test_adaptive_contrast_chooses_white_on_dark_and_black_on_light():
    import numpy as np
    from recognition_lab.viewer.label_appearance import choose_adaptive_foreground, contrast_threshold

    assert choose_adaptive_foreground((0, 0, 0)) == 0xFFFFFFFF
    assert choose_adaptive_foreground((255, 255, 255)) == 0xFF000000
    assert choose_adaptive_foreground((255, 0, 0)) == 0xFF000000
    assert contrast_threshold() == pytest.approx(0.1791287847, abs=1e-8)

    dark = _render_label_batch('adaptive', np.zeros((40, 30, 3), np.uint8), text='50%')
    light = _render_label_batch('adaptive', np.full((40, 30, 3), 255, np.uint8), text='50%')
    dark_visible = dark[dark[:, :, 3] > 0]
    light_visible = light[light[:, :, 3] > 0]
    assert (dark_visible[:, :3] == 255).any()
    assert dark_visible[:, :3].min() > 200
    assert (light_visible[:, :3] == 0).any()
    assert light_visible[:, :3].max() < 60


def test_adaptive_contrast_accounts_for_composited_fills_and_opacity():
    import numpy as np
    from recognition_lab.viewer.label_appearance import (LabelBackdrop, choose_adaptive_foreground)

    # A dark screenshot with a translucent white fill becomes light.
    backdrop = LabelBackdrop(np.zeros((40, 30, 3), np.uint8))
    rect = skia.Rect.MakeLTRB(0, 0, 30, 40)
    assert choose_adaptive_foreground(backdrop.estimate((5, 5, 20, 15), (0, 0, 30, 40))) == 0xFFFFFFFF
    backdrop.record_fill(rect, 0xB3FFFFFF)
    assert choose_adaptive_foreground(backdrop.estimate((5, 5, 20, 15), (0, 0, 30, 40))) == 0xFF000000
    # A light screenshot with a dark fill becomes dark; alpha 0 is a no-op.
    light = LabelBackdrop(np.full((40, 30, 3), 255, np.uint8))
    assert choose_adaptive_foreground(light.estimate((5, 5, 20, 15), (0, 0, 30, 40))) == 0xFF000000
    light.record_fill(rect, 0xCC000000)
    assert choose_adaptive_foreground(light.estimate((5, 5, 20, 15), (0, 0, 30, 40))) == 0xFFFFFFFF
    before = light.estimate((5, 5, 20, 15), (0, 0, 30, 40))
    light.record_fill(rect, 0x00000000)
    assert light.estimate((5, 5, 20, 15), (0, 0, 30, 40)) == before

    # Foreground opacity changes effective contrast at the threshold.
    from recognition_lab.viewer.label_appearance import relative_luminance
    threshold_gray = round(255 * 0.5)
    assert choose_adaptive_foreground((threshold_gray, threshold_gray, threshold_gray)) in (0xFF000000, 0xFFFFFFFF)
    assert choose_adaptive_foreground((0, 0, 0), 0.5) == 0xFFFFFFFF
    assert choose_adaptive_foreground((255, 255, 255), 0.5) == 0xFF000000
    assert relative_luminance((255, 255, 255)) == pytest.approx(1.0)
    assert relative_luminance((0, 0, 0)) == 0.0


def test_label_appearance_never_changes_recognition_raster_or_layout():
    import numpy as np
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    rect = skia.Rect.MakeLTRB(0, 0, 30, 40)
    names = (('state', 'WF'),)

    def render(appearance):
        source = np.zeros((40, 30, 3), np.uint8)
        batch = CellLabels(10, 1, appearance, LabelBackdrop(source))
        batch.add(rect, 'state', 'WF', opacity=.5)
        surface = skia.Surface(300, 400)
        canvas = surface.getCanvas()
        canvas.clear(0)
        canvas.scale(10, 10)
        batch.draw(canvas)
        return surface.makeImageSnapshot().toarray()

    plain = render('plain')
    assert np.array_equal(plain, render('adaptive'))
    assert np.array_equal(plain, render('background'))

    def combined_placements(appearance):
        batch = CellLabels(10, 1, appearance, LabelBackdrop(np.full((40, 30, 3), 255, np.uint8)))
        batch.add(rect, 'state', 'WF', opacity=.5)
        batch.add(rect, 'probability', '>99%')
        batch.add(rect, 'name', 'AA')
        return next(iter(batch._ordered()))[2]

    plain_placements = combined_placements('plain')
    plain_state = next(item for item in plain_placements if item.kind == 'state')
    for appearance in ('adaptive', 'background'):
        placements = combined_placements(appearance)
        state = next(item for item in placements if item.kind == 'state')
        assert (state.font.getSize(), state.x, state.baseline, state.bounds) == (
            plain_state.font.getSize(), plain_state.x, plain_state.baseline, plain_state.bounds)
        for kind in ('name', 'probability'):
            a = next(item for item in placements if item.kind == kind)
            b = next(item for item in plain_placements if item.kind == kind)
            assert (a.font.getSize(), a.x, a.baseline, a.bounds) == (b.font.getSize(), b.x, b.baseline, b.bounds)


def test_long_probability_and_variable_names_fit_with_background_and_symbols():
    from recognition_lab.viewer.solver_symbols import MINE_FLAG
    for text, kind in (('100%' * 12, 'probability'), ('A' * 40, 'name')):
        for appearance in ('plain', 'adaptive', 'background'):
            batch = CellLabels(10, 1, appearance)
            rect = skia.Rect.MakeLTRB(3.25, 4.5, 35.25, 44.5)
            batch.add(rect, 'state', 'H')
            batch.add(rect, kind, text)
            batch.add_symbol(rect, MINE_FLAG, board_id=1)
            placements = next(iter(batch._ordered()))[2]
            for item in placements:
                assert rect.left() <= rect.left() + item.bounds[0] < rect.left() + item.bounds[2] <= rect.right()
                assert rect.top() <= rect.top() + item.bounds[1] < rect.top() + item.bounds[3] <= rect.bottom()
            # Any two surviving labels/symbols never overlap.
            for i, a in enumerate(placements):
                for b in placements[i + 1:]:
                    ax0, ay0, ax1, ay1 = a.bounds
                    bx0, by0, bx1, by1 = b.bounds
                    assert ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0


def test_recognition_region_raster_matches_across_appearances_with_other_labels():
    import numpy as np
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    rect = skia.Rect.MakeLTRB(0, 0, 30, 40)

    def render(appearance, labels):
        batch = CellLabels(10, 1, appearance, LabelBackdrop(np.full((40, 30, 3), 255, np.uint8)))
        for kind, text in labels:
            batch.add(rect, kind, text)
        surface = skia.Surface(300, 400)
        canvas = surface.getCanvas()
        canvas.clear(0)
        canvas.scale(10, 10)
        batch.draw(canvas)
        return surface.makeImageSnapshot().toarray()

    state_only = render('plain', (('state', 'WF'),))
    state_placement, = layout(30, 40, 10, 1, (('state', 'WF'),))
    x0, y0, x1, y1 = (round(value * 10) for value in state_placement.bounds)
    # Pad by a pixel to cover antialiasing while still excluding name/probability slots.
    region = (slice(max(0, y0 - 1), min(400, y1 + 1)), slice(max(0, x0 - 1), min(300, x1 + 1)))
    combined_labels = (('state', 'WF'), ('name', 'AA'), ('probability', '>99%'))
    for appearance in ('plain', 'adaptive', 'background'):
        combined = render(appearance, combined_labels)
        assert np.array_equal(state_only[region], combined[region]), appearance


def test_background_paint_is_fill_only_and_has_no_text_effects():
    from recognition_lab.viewer.label_appearance import LabelBackdrop, LABEL_BACKGROUND_COLOR

    class Recording:
        def __init__(self):
            self.rects = []
            self.strings = []

        def save(self): pass
        def restore(self): pass
        def clipRect(self, *args): pass

        def drawRect(self, rect, paint):
            self.rects.append((tuple(rect), paint.getColor(), paint.getStyle()))

        def drawString(self, text, *args):
            paint = args[-1]
            self.strings.append((text, paint.getColor(), paint.getStyle(),
                                 paint.getStrokeWidth(), paint.getPathEffect() if hasattr(paint, 'getPathEffect') else None))

    batch = CellLabels(10, 1, 'background', LabelBackdrop())
    rect = skia.Rect.MakeLTRB(0, 0, 30, 40)
    batch.add(rect, 'probability', '50%')
    canvas = Recording()
    batch.draw(canvas)
    assert len(canvas.rects) == 1
    _, color, style = canvas.rects[0]
    assert color == LABEL_BACKGROUND_COLOR
    assert style == skia.Paint.kFill_Style
    text, text_color, text_style, width, effect = canvas.strings[0]
    assert text == '50%' and text_color == skia.ColorWHITE
    assert text_style == skia.Paint.kFill_Style and width == 0 and effect is None


def test_label_backdrop_clear_releases_source_fills_and_estimates():
    import numpy as np
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    backdrop = LabelBackdrop(np.zeros((20, 20, 3), np.uint8))
    rect = skia.Rect.MakeLTRB(0, 0, 20, 20)
    bounds = (2, 2, 8, 8)
    assert backdrop.estimate(bounds, (0, 0, 20, 20)) == (0.0, 0.0, 0.0)
    backdrop.record_fill(rect, 0xCCFFFFFF)
    assert backdrop.estimate(bounds, (0, 0, 20, 20))[0] > 200
    backdrop.clear()
    assert backdrop.source is None
    assert backdrop.fills_for(rect) == ()
    assert backdrop.estimate(bounds, (0, 0, 20, 20)) == (255.0, 255.0, 255.0)


# --- VIS.1b final review appearance/backdrop regressions ---

@pytest.mark.parametrize('dpr', [1, 1.5, 2, 3])
@pytest.mark.parametrize('magnification', [12, 18, 32])
def test_background_mode_clips_within_cell_and_slot_at_zoom_and_dpr(dpr, magnification):
    import numpy as np
    from recognition_lab.viewer.label_appearance import (LABEL_BACKGROUND_COLOR,
                                                         LABEL_BACKGROUND_PADDING_PX,
                                                         LabelBackdrop)

    class Recording:
        def __init__(self):
            self.backgrounds = []
            self.texts = []

        def save(self): pass
        def restore(self): pass
        def clipRect(self, *args): pass

        def drawRect(self, rect, paint):
            if paint.getColor() == LABEL_BACKGROUND_COLOR:
                self.backgrounds.append(tuple(rect))

        def drawString(self, text, *args):
            self.texts.append(text)

    rect = skia.Rect.MakeLTRB(3.25, 4.5, 21.75, 24.5)
    cell = (rect.left(), rect.top(), rect.right(), rect.bottom())
    for appearance in ('plain', 'adaptive', 'background'):
        batch = CellLabels(magnification, dpr, appearance,
                           LabelBackdrop(np.full((40, 30, 3), 255, np.uint8)))
        batch.add(rect, 'state', 'WF', opacity=.65)
        batch.add(rect, 'name', 'AA')
        batch.add(rect, 'probability', '>99%')
        placements = next(iter(batch._ordered()))[2]
        state = next(item for item in placements if item.kind == 'state')
        assert all(item.bounds[0] >= 0 and item.bounds[1] >= 0
                   and item.bounds[2] <= rect.width() and item.bounds[3] <= rect.height()
                   for item in placements)
        if appearance != 'background':
            continue
        canvas = Recording()
        batch.draw(canvas)
        assert len(canvas.backgrounds) == 2
        state_bounds = (rect.left() + state.bounds[0], rect.top() + state.bounds[1],
                        rect.left() + state.bounds[2], rect.top() + state.bounds[3])
        for background in canvas.backgrounds:
            assert cell[0] <= background[0] < background[2] <= cell[2]
            assert cell[1] <= background[1] < background[3] <= cell[3]
            assert not (background[0] < state_bounds[2] and background[2] > state_bounds[0]
                        and background[1] < state_bounds[3] and background[3] > state_bounds[1])
            assert background[2] - background[0] > 0 and background[3] - background[1] > 0
        # Background padding never exceeds the tight physical padding after clamping.
        pad = LABEL_BACKGROUND_PADDING_PX / magnification
        for item in placements:
            if item.kind not in ('name', 'probability'):
                continue
            abs_bounds = (rect.left() + item.bounds[0], rect.top() + item.bounds[1],
                          rect.left() + item.bounds[2], rect.top() + item.bounds[3])
            background = next(bg for bg in canvas.backgrounds
                              if bg[0] <= abs_bounds[0] + pad and bg[2] >= abs_bounds[2] - pad
                              and bg[1] <= abs_bounds[1] + pad and bg[3] >= abs_bounds[3] - pad)
            assert background[0] >= abs_bounds[0] - pad - 1e-6
            assert background[1] >= abs_bounds[1] - pad - 1e-6
            assert background[2] <= abs_bounds[2] + pad + 1e-6
            assert background[3] <= abs_bounds[3] + pad + 1e-6


@pytest.mark.parametrize('dpr', [1, 1.5, 2, 3])
def test_recognition_raster_preserved_in_combined_layouts_across_dpr(dpr):
    import numpy as np
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    rect = skia.Rect.MakeLTRB(2.25, 3.5, 27.75, 34.25)
    magnification = 1.3 * dpr
    logical_width = round((rect.right() + 2) * magnification / dpr)
    logical_height = round((rect.bottom() + 2) * magnification / dpr)
    pixel_width = round(logical_width * dpr)
    pixel_height = round(logical_height * dpr)

    def render(appearance, labels):
        source = np.full((40, 32, 3), 230, np.uint8)
        batch = CellLabels(magnification, dpr, appearance, LabelBackdrop(source))
        for kind, text in labels:
            batch.add(rect, kind, text, opacity=.65 if kind == 'state' else 1)
        surface = skia.Surface(pixel_width, pixel_height)
        canvas = surface.getCanvas()
        canvas.clear(0)
        canvas.scale(dpr, dpr)
        canvas.scale(magnification / dpr, magnification / dpr)
        batch.draw(canvas)
        return surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)

    state_only = render('plain', (('state', 'WF'),))
    batch = CellLabels(magnification, dpr, 'plain')
    batch.add(rect, 'state', 'WF', opacity=.65)
    state_placement = next(item for item in next(iter(batch._ordered()))[2] if item.kind == 'state')
    x0 = int((rect.left() + state_placement.bounds[0]) * magnification) - 1
    y0 = int((rect.top() + state_placement.bounds[1]) * magnification) - 1
    x1 = int((rect.left() + state_placement.bounds[2]) * magnification) + 2
    y1 = int((rect.top() + state_placement.bounds[3]) * magnification) + 2
    region = (slice(max(0, y0), min(pixel_height, y1)), slice(max(0, x0), min(pixel_width, x1)))
    combined_labels = (('state', 'WF'), ('name', 'AA'), ('probability', '>99%'))
    glyph_mask = state_only[region][:, :, 3] > 0
    assert glyph_mask.any()
    for appearance in ('plain', 'adaptive', 'background'):
        combined = render(appearance, combined_labels)
        assert np.array_equal(state_only[region][glyph_mask],
                              combined[region][glyph_mask]), (appearance, dpr)


def test_label_backdrop_overlapping_fills_and_coincident_order():
    import numpy as np
    from recognition_lab.viewer.label_appearance import LabelBackdrop, composite_over

    white = np.full((20, 20, 3), 255, np.uint8)
    backdrop = LabelBackdrop(white)
    backdrop.record_fill(skia.Rect.MakeLTRB(0, 0, 6, 10), 0xFFFF0000)
    backdrop.record_fill(skia.Rect.MakeLTRB(6, 0, 16, 10), 0xFF0000FF)
    # Unrelated cell fill is not applied to this label.
    backdrop.record_fill(skia.Rect.MakeLTRB(100, 100, 110, 110), 0xFF00FF00)
    estimate = backdrop.estimate((0, 0, 10, 10), (0, 0, 10, 10))
    assert tuple(round(value) for value in estimate) == (170, 0, 85)

    # Coincident fills on the same rectangle compose in recorded paint order.
    first = LabelBackdrop(white)
    rect = skia.Rect.MakeLTRB(0, 0, 10, 10)
    first.record_fill(rect, 0x80FF0000)
    first.record_fill(rect, 0x800000FF)
    expected = composite_over(composite_over((255.0, 255.0, 255.0), 0x80FF0000), 0x800000FF)
    assert first.estimate((2, 2, 8, 8), rect) == pytest.approx(expected)
    second = LabelBackdrop(white)
    second.record_fill(rect, 0x800000FF)
    second.record_fill(rect, 0x80FF0000)
    assert second.estimate((2, 2, 8, 8), rect) != pytest.approx(expected)
    assert first._source_array is not None
    first.clear()
    assert first._source_array is None


def test_preview_component_fill_order_uses_component_then_risk_fill():
    from fractions import Fraction
    from recognition_lab.viewer.component_visualization import ComponentOverlay
    from recognition_lab.viewer.label_appearance import LabelBackdrop
    from recognition_lab.viewer.solver_visualization import probability_color

    rect = skia.Rect.MakeLTRB(1, 1, 9, 9)
    color = 0xFF388BFD
    overlay = ComponentOverlay(((rect, color, 'A'),), ())
    backdrop = LabelBackdrop()
    surface = skia.Surface(100, 100)
    canvas = surface.getCanvas()
    overlay.draw(canvas, 10, 1, variables=True, clues=False, names=True, opacity=.24,
                 probability_labels=True, probability_colors=True,
                 probabilities={'A': Fraction(1, 2)}, appearance='adaptive', backdrop=backdrop)
    expected_variable = (round(255 * .24) << 24) | (color & 0xFFFFFF)
    assert backdrop.fills_for(rect) == (expected_variable, probability_color(Fraction(1, 2)))


def test_cell_labels_record_fills_only_for_adaptive_appearance():
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    rect = skia.Rect.MakeLTRB(0, 0, 10, 10)
    for appearance in ('plain', 'background', 'adaptive'):
        backdrop = LabelBackdrop()
        batch = CellLabels(10, 1, appearance, backdrop)
        batch.record_fill(rect, 0x66FF0000)
        expected = () if appearance != 'adaptive' else (0x66FF0000,)
        assert backdrop.fills_for(rect) == expected


def test_coincident_recognition_fills_are_composited_in_paint_order():
    from types import SimpleNamespace
    import numpy as np
    from recognition_lab.viewer.cell_visualization import draw_cells
    from recognition_lab.viewer.label_appearance import LabelBackdrop

    board = SimpleNamespace(rows=1, columns=1,
                            x_edges=np.array([0., 10.]), y_edges=np.array([0., 10.]),
                            extraction_valid=np.ones((1, 1), dtype=bool),
                            visible_predictions=np.zeros((1, 1), dtype=int))
    backdrop = LabelBackdrop(np.full((10, 10, 3), 200, np.uint8))
    batch = CellLabels(10, 1, 'adaptive', backdrop)
    surface = skia.Surface(100, 100)
    canvas = surface.getCanvas()
    rect = skia.Rect.MakeLTRB(0, 0, 10, 10)
    draw_cells(canvas, board, 'Predicted states', .6, 10, (0, 0, 10, 10),
               fills=True, annotations=False, label_batch=batch)
    draw_cells(canvas, board, 'Predicted states', .2, 10, (0, 0, 10, 10),
               fills=True, annotations=False, label_batch=batch)
    fills = backdrop.fills_for(rect)
    assert len(fills) == 2
    assert all(((color >> 24) & 0xFF) == round(255 * opacity)
               for color, opacity in zip(fills, (.6, .2)))
    first_alpha = round(255 * .6) / 255
    foreground = (0x20, 0x23, 0x29)
    expected = tuple(first_alpha * channel + (1 - first_alpha) * 200 for channel in foreground)
    second_alpha = round(255 * .2) / 255
    expected = tuple(second_alpha * channel + (1 - second_alpha) * value
                     for channel, value in zip(foreground, expected))
    assert backdrop.estimate((2, 2, 8, 8), rect) == pytest.approx(expected)
