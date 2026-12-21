import numpy as np
from recognition_lab.capture.frame import Frame
"""Viewer and worker integration without loading checkpoints or starting a thread."""
from types import SimpleNamespace

from PIL import Image
import pytest

from recognition_lab.inspection.dense_inspection import (BOUNDARIES_MODE, CHANNEL_MODES, OVERVIEW_MODE, PHASE_MODE,
                                                         DenseRequest, channel_image, predict_dense, prediction_montage)
from recognition_lab.viewer.viewport import ViewportTransform
from tests.inspection.test_dense_inspection import fixture


class Label:
    def setText(self, text): self.text = text
    def setToolTip(self, text): self.tip = text
    def clear(self): self.text = ''
    def hide(self): self.visible = False
    def show(self): self.visible = True


class Choice:
    def __init__(self, text): self.text = text
    def currentText(self): return self.text
    def setCurrentText(self, text): self.text = text


class Canvas:
    image_size = None
    transform = ViewportTransform()
    mode = 'fit'
    tracked_dpr = 1.0
    calls = 0

    def width(self): return 400
    def height(self): return 300
    def fit(self): self.mode = 'fit'
    def set_image(self, image):
        self.calls += 1
        self.image = image
        self.image_size = None if image is None else image.size
        self.transform = ViewportTransform()
        self.mode = 'fit'
    def set_transform(self, transform):
        self.transform = transform
        self.mode = 'manual'

    def set_contextual_evidence(self, evidence):
        self.contextual_evidence = evidence


def test_dense_view_modes_and_pixel_inspection():
    from recognition_lab.viewer.content import ViewerContent
    state, pipeline, groups, _, _ = fixture()
    state.dense_prediction = predict_dense(pipeline, DenseRequest.capture(state, pipeline))
    canvas = Canvas()
    session = SimpleNamespace(selection=state, frame=Frame(np.array(Image.new('RGB', (200, 200))), None, 'test'))
    content = ViewerContent(session, canvas, Label(), Label(), Label(), Label())
    def update():
        content.update(mode=mode)

    mode = OVERVIEW_MODE
    update()
    assert canvas.image_size == (136, 196)
    phase_legend = 'Blue = −1, white = 0, red = +1'
    probability_legend = 'Black = 0, white = 1'
    unknown_pixels = ' · Unknown pixels shown unmasked'
    assert content.legend_label.text == f'{phase_legend}; {probability_legend}{unknown_pixels}'
    assert 'Montage pixels' in content.content_label.text and 'Diagnostic re-inference' in content.content_label.text
    update(); assert canvas.calls == 1
    content.update_cursor_status(SimpleNamespace(pixel=(2, 2), rgba=(0, 0, 0, 255), x=2.5, y=2.5))
    assert 'Montage pixels' in content.cursor_status.text and 'Screenshot:' not in content.cursor_status.text
    for mode, legend in ((PHASE_MODE, phase_legend), (BOUNDARIES_MODE, probability_legend)):
        content.update(mode=mode)
        assert canvas.image_size == (92, 132)
        assert 'Montage pixels' in content.content_label.text
        assert content.legend_label.text == legend + unknown_pixels
    mode = CHANNEL_MODES[0]; update()
    assert canvas.image_size == (40, 40) and 'Model-input pixels' in content.content_label.text
    assert content.legend_label.visible and 'Blue' in content.legend_label.text
    transform = ViewportTransform(3, 13, 17)
    canvas.set_transform(transform)
    mode = CHANNEL_MODES[4]; update()
    assert canvas.transform == transform
    source = state.dense_prediction.request.tile.image.getpixel((0, 0))
    assert canvas.image.getpixel((0, 0)) == tuple((value + 128) // 2 for value in source)
    assert content.legend_label.text == probability_legend + unknown_pixels
    content.update_cursor_status(SimpleNamespace(pixel=(10, 10), rgba=(0, 0, 0, 255), x=10.5, y=10.5))
    assert 'Value: 0.500000' in content.cursor_status.text and 'Screenshot:' in content.cursor_status.text
    content.update(mode=mode, in_context=True)
    assert canvas.contextual_evidence.image.getpixel((0, 0)) == (128, 128, 128, 255)
    assert canvas.contextual_evidence.prediction_opacity == 50
    assert content.legend_label.text == probability_legend + unknown_pixels
    assert len(pipeline.phase.inputs) == 1
    state.select(groups['observations'].children[1].id); update()
    assert canvas.image is None and 'Inspect prediction' in content.content_label.text


@pytest.mark.parametrize('obsolete', [None, 'selection', 'away_back', 'snapshot', 'model'])
def test_dense_worker_publication_is_explicit_and_guarded(obsolete):
    from tests.support.recognition import recognition_controller
    state, pipeline, groups, _, _ = fixture()
    pending = []
    logs = []
    content_mode = Choice('Source image')
    operations = SimpleNamespace(active=False, current_job=1,
                                 start_worker=lambda fn, done, **kwargs: pending.append((fn, done, kwargs)))
    controller = recognition_controller(
        SimpleNamespace(selection=state), pipeline, operations,
        log_event=lambda *args: logs.append(args), show_prediction=lambda: content_mode.setCurrentText(OVERVIEW_MODE))
    controller.run_dense_inspection()
    assert len(pending) == 1 and not pipeline.phase.inputs and state.dense_prediction is None
    fn, done, options = pending[0]
    assert options['operation'] == 'dense inspection'
    value = fn()
    if obsolete in ('selection', 'away_back'):
        previous = state.selected
        state.select(groups['observations'].children[0].id)
        if obsolete == 'away_back': state.select(previous)
    elif obsolete == 'snapshot': state.replace(state.snapshot.result)
    elif obsolete == 'model': pipeline.phase_id += 1
    done(value)
    if obsolete:
        assert state.dense_prediction is None and content_mode.text == 'Source image'
        assert 'ignored' in logs[-1][2]
    else:
        assert state.dense_prediction is value and content_mode.text == OVERVIEW_MODE
        assert 'host bytes' in logs[-1][2]


@pytest.mark.parametrize('mode,indices', [(PHASE_MODE, range(4)), (BOUNDARIES_MODE, range(5, 9))])
def test_group_montage_matches_single_channel_colors_and_order(mode, indices):
    fields = np.broadcast_to(np.linspace(-1, 1, 9)[:, None, None], (9, 16, 24))
    montage = prediction_montage(fields, mode)
    assert montage.size == (60, 84)
    for position, index in enumerate(indices):
        x = 4 + position % 2 * 28
        y = 24 + position // 2 * 40
        assert montage.crop((x, y, x + 24, y + 16)).tobytes() == channel_image(fields, index).tobytes()


@pytest.mark.parametrize('channel, value, raw, blended', [
    (0, -1, (0, 0, 255), (60, 90, 115)),
    (4, .5, (128, 128, 128), (92, 122, 83)),
    (7, 1, (255, 255, 255), (123, 153, 115)),
])
def test_prediction_rgb_blending(channel, value, raw, blended):
    fields = np.full((9, 1, 1), value, dtype=np.float32)
    background = Image.new('RGB', (1, 1), (80, 120, 69))
    for opacity, expected in ((0, (80, 120, 69)), (25, blended), (100, raw)):
        image = channel_image(fields, channel, background=background, opacity=opacity)
        assert image.getpixel((0, 0)) == expected


@pytest.mark.parametrize('mode, indices, side', [
    (OVERVIEW_MODE, range(9), 3), (PHASE_MODE, range(4), 2), (BOUNDARIES_MODE, range(5, 9), 2),
])
@pytest.mark.parametrize('opacity', [0, 50, 100])
def test_montage_blends_only_native_panels(mode, indices, side, opacity):
    fields = np.broadcast_to(np.linspace(-1, 1, 9)[:, None, None], (9, 16, 24))
    background = Image.new('RGB', (24, 16), (17, 79, 201))
    background.putpixel((23, 15), (255, 0, 0))
    expected = prediction_montage(fields, mode)
    for position, channel in enumerate(indices):
        x = 4 + position % side * 28
        y = 24 + position // side * 40
        expected.paste(Image.blend(background, channel_image(fields, channel), opacity / 100), (x, y))
    result = prediction_montage(fields, mode, background=background, opacity=opacity)
    assert result.tobytes() == expected.tobytes()
