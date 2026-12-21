from threading import Event

import numpy as np
import pytest

from recognition_lab.inspection.dense_inspection import CHANNEL_MODES, OVERVIEW_MODE, DensePrediction
from recognition_lab.recognition import controller
from tests.integration.test_capture_continuation import window
from tests.integration.test_recognition_history import setup_dense
from tests.support.observations import nodes
from tests.support.operations import deliver


@pytest.fixture
def preview(window, tmp_path, monkeypatch):
    recorder, context = setup_dense(window, tmp_path)
    window.refresh_snapshot()
    requests = []

    def predict(pipeline, request):
        requests.append(request)
        width, height = request.tile.image.size
        return DensePrediction(request, np.zeros((9, height, width), dtype=np.float32), 1.)

    monkeypatch.setattr(controller, 'predict_dense', predict)
    return requests, recorder.repository.store, context


def select_observation(window, index):
    state = window.session.selection
    identity = nodes(state.snapshot)['observations'].children[index].id
    state.select(identity)
    window.refresh_selection()
    return identity


def test_preview_coalesces_channels_and_stays_out_of_history(app, window, preview):
    requests, store, context = preview
    before = store.children(context.id)
    app.processEvents()
    assert not requests and not window.operations.active

    window.content_mode.setCurrentText(OVERVIEW_MODE)
    window.content_mode.setCurrentText(CHANNEL_MODES[0])
    assert 'Loading prediction' in window.content_label.text()
    app.processEvents()
    assert window.operations.operation.label == controller.DENSE_PREVIEW_OPERATION
    window.content_mode.setCurrentText(CHANNEL_MODES[1])
    deliver(app, window.operations)
    result = window.session.selection.dense_prediction
    assert len(requests) == 1 and result.request is requests[0]
    assert window.content_mode.currentText() == CHANNEL_MODES[1]
    window.content_mode.setCurrentText(CHANNEL_MODES[4])
    app.processEvents()
    assert window.session.selection.dense_prediction is result and len(requests) == 1
    assert store.children(context.id) == before

    window.actions['dense'].trigger()
    deliver(app, window.operations)
    execution, = [entry for entry in store.children(context.id) if entry not in before]
    artifact, = store.output_artifacts(execution.id)
    assert artifact.artifact_type == 'dense_inspection'
    assert len(requests) == 2 and window.content_mode.currentText() == OVERVIEW_MODE


def test_preview_defers_and_rechecks_latest_selection_after_stale_completion(app, window, preview, monkeypatch):
    requests, _, _ = preview
    state = window.session.selection
    published_at_start = []
    window.operations.started.connect(lambda _: published_at_start.append(state.dense_prediction))
    preview_gate = Event()
    predict = controller.predict_dense

    def gated_prediction(pipeline, request):
        value = predict(pipeline, request)
        assert preview_gate.wait(5)
        return value

    monkeypatch.setattr(controller, 'predict_dense', gated_prediction)
    worker_gate = Event()
    window.operations.start_worker(lambda: worker_gate.wait(5), lambda _: None, operation='busy fixture')

    try:
        window.content_mode.setCurrentText(CHANNEL_MODES[2])
        select_observation(window, 0)
        first = select_observation(window, 1)
        app.processEvents()
        assert not requests and 'Waiting to load prediction' in window.content_label.text()
    finally:
        worker_gate.set()
    try:
        assert window.operations.worker.wait(5000)
        app.processEvents()
        app.processEvents()
        worker = window.operations.worker
        assert worker is not None and window.operations.operation.label == controller.DENSE_PREVIEW_OPERATION
        select_observation(window, 0)
        latest = select_observation(window, 1)
        assert latest == first
    finally:
        preview_gate.set()
    assert worker.wait(5000)
    app.processEvents()
    app.processEvents()
    if window.operations.active:
        deliver(app, window.operations)
    assert requests[0].identity == first
    assert published_at_start == [None, None, None]
    assert len(requests) == 2 and requests[-1].identity == latest
    assert state.dense_prediction.request is requests[-1]
    assert window.content_mode.currentText() == CHANNEL_MODES[2]


def test_preview_unavailable_and_failed_requests_do_not_loop(app, window, preview, monkeypatch):
    requests, store, context = preview
    before = store.children(context.id)
    select_observation(window, 2)
    window.content_mode.setCurrentText(OVERVIEW_MODE)
    app.processEvents()
    assert not requests and not window.operations.active
    assert 'did not undergo model inference' in window.content_label.text()

    def fail(pipeline, request):
        requests.append(request)
        raise ValueError('diagnostic failure')

    monkeypatch.setattr(controller, 'predict_dense', fail)
    select_observation(window, 0)
    app.processEvents()
    deliver(app, window.operations)
    assert 'Prediction failed' in window.content_label.text()
    assert 'diagnostic failure' in window.content_label.text()
    window.content_mode.setCurrentText(CHANNEL_MODES[2])
    app.processEvents()
    assert len(requests) == 1 and not window.operations.active
    assert store.children(context.id) == before


def test_pending_preview_rechecks_history_and_live_mode(app, window, preview):
    requests, _, context = preview
    window.content_mode.setCurrentText(OVERVIEW_MODE)
    window.content_mode.setCurrentText('Source image')
    app.processEvents()
    assert not requests and not window.operations.active

    window.content_mode.setCurrentText(OVERVIEW_MODE)
    window.history_viewer.select(context.id)
    assert window.history_viewer.active
    app.processEvents()
    assert not requests and not window.operations.active
    window.history_viewer.return_to_live()
    app.processEvents()
    deliver(app, window.operations)
    assert len(requests) == 1
