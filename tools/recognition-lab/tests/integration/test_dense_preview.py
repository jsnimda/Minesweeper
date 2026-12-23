from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QLabel, QMenu, QSlider, QToolButton

from grid_geometry.recognition.boundary_evidence import BoundaryLatticeEvidence
from grid_geometry.recognition.lattice_consensus import LatticeConsensus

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


def select_mode(window, mode):
    actions = window.geometry_evidence_actions
    if mode in actions:
        actions[mode].trigger()
        return
    if not actions['Model output'].isEnabled():
        return
    actions['Model output'].trigger()
    window.prediction_view_actions[mode].trigger()


def test_preview_coalesces_channels_and_stays_out_of_history(app, window, preview):
    requests, store, context = preview
    before = store.children(context.id)
    app.processEvents()
    assert not requests and not window.operations.active

    select_mode(window, OVERVIEW_MODE)
    select_mode(window, CHANNEL_MODES[0])
    assert 'Loading prediction' in window.content_label.text()
    assert window.prediction_retry.isHidden()
    app.processEvents()
    assert window.operations.operation.label == controller.DENSE_PREVIEW_OPERATION
    select_mode(window, CHANNEL_MODES[1])
    deliver(app, window.operations)
    result = window.session.selection.dense_prediction
    assert window.prediction_retry.isHidden()
    assert len(requests) == 1 and result.request is requests[0]
    assert window.active_content_mode() == CHANNEL_MODES[1]
    select_mode(window, CHANNEL_MODES[4])
    app.processEvents()
    assert window.session.selection.dense_prediction is result and len(requests) == 1
    assert store.children(context.id) == before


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
        select_mode(window, CHANNEL_MODES[2])
        window.geometry_presentation_actions['In context'].trigger()
        select_observation(window, 0)
        first = select_observation(window, 1)
        app.processEvents()
        assert not requests and 'Waiting to load prediction' in window.content_label.text()
        assert window.prediction_retry.isHidden()
        assert window.canvas.contextual_evidence.image is None
    finally:
        worker_gate.set()
    try:
        assert window.operations.worker.wait(5000)
        app.processEvents()
        app.processEvents()
        worker = window.operations.worker
        assert worker is not None and window.operations.operation.label == controller.DENSE_PREVIEW_OPERATION
        select_observation(window, 2)
        assert window.active_content_mode() == 'Source image'
        latest = select_observation(window, 1)
        assert latest == first and window.active_content_mode() == CHANNEL_MODES[2]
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
    assert window.active_content_mode() == CHANNEL_MODES[2]
    assert window.canvas.contextual_evidence.tile is requests[-1].tile


def window_landmarks(canvas):
    x, y = canvas.window_origin()
    return tuple(canvas.transform.panned(x, y).to_viewport(*point)
                 for point in ((0.25, 1.5), (23.75, 2.25), (4.5, 17.125)))


def test_description_height_follows_text_during_manual_navigation_and_fit(app, window, preview):
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = preview
    before = store.children(context.id)
    window.resize(1600, 850)
    window.show()
    app.processEvents()
    canvas = window.canvas
    label = window.content_label
    assert window.prediction_retry.isHidden() and window.legend_label.isHidden()
    assert label.sizePolicy().hasHeightForWidth()

    short = label.text()
    multiline = f'{short}\nSecond line'
    wrapped = 'Description that wraps at the available width. ' * 30
    font = label.fontMetrics()
    compact_height = font.height() + 4
    toolbars = (window.viewer_toolbar, window.secondary_viewer_toolbar, window.prediction_viewer_toolbar)
    toolbar_bottom = max(toolbar.geometry().bottom() + 1 for toolbar in toolbars if toolbar.isVisible())
    assert canvas.y() - toolbar_bottom == compact_height
    assert label.y() == toolbar_bottom and label.height() == compact_height

    transform = ViewportTransform(2.37, 11.14, -17.21)
    canvas.set_transform(transform)
    location = window_landmarks(canvas)
    for description in (multiline, wrapped, short):
        label.setText(description)
        app.processEvents()
        required = label.heightForWidth(label.width())
        assert canvas.y() - toolbar_bottom == label.height() == required
        if description == multiline:
            assert required == compact_height + font.lineSpacing()
        elif description == wrapped:
            assert required > compact_height + font.lineSpacing()
        else:
            assert required == compact_height
        assert canvas.transform.scale == transform.scale
        assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))

    canvas.fit()
    initial_fit = canvas.transform
    label.setText(wrapped)
    app.processEvents()
    assert canvas.mode == 'fit' and canvas.transform != initial_fit
    assert canvas.transform == ViewportTransform.fit(*canvas.image_size, canvas.width(), canvas.height())
    label.setText(short)
    app.processEvents()
    assert canvas.mode == 'fit' and canvas.transform == initial_fit
    assert not requests and not window.operations.active
    assert store.children(context.id) == before


def test_preview_unavailable_and_failed_requests_do_not_loop(app, window, contextual_preview, monkeypatch):
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = contextual_preview
    before = store.children(context.id)
    window.resize(1600, 850)
    window.show()
    select_observation(window, 2)
    select_mode(window, OVERVIEW_MODE)
    app.processEvents()
    assert not requests and not window.operations.active
    assert window.active_content_mode() == 'Source image'
    assert not window.geometry_evidence_actions['Model output'].isEnabled()
    assert window.prediction_retry.isHidden()

    predict = controller.predict_dense

    def fail(pipeline, request):
        requests.append(request)
        raise ValueError('diagnostic failure')

    monkeypatch.setattr(controller, 'predict_dense', fail)
    select_observation(window, 0)
    select_mode(window, OVERVIEW_MODE)
    app.processEvents()
    deliver(app, window.operations)
    assert 'Prediction failed' in window.content_label.text()
    assert 'diagnostic failure' in window.content_label.text()
    select_mode(window, CHANNEL_MODES[2])
    window.geometry_presentation_actions['In context'].trigger()
    app.processEvents()
    assert 'Prediction failed' in window.content_label.text()
    assert window.canvas.contextual_evidence.image is None
    assert len(requests) == 1 and not window.operations.active
    assert store.children(context.id) == before

    retry = window.prediction_retry
    assert retry.isVisible() and retry.isEnabled()
    assert retry.width() >= retry.sizeHint().width()
    assert retry.height() >= retry.sizeHint().height()
    assert retry.visibleRegion().boundingRect() == retry.rect()
    channel = window.active_content_mode()
    window.secondary_viewer_toolbar.widgetForAction(window.evidence_opacity).findChild(QSlider).setValue(73)
    transform = ViewportTransform(2.37, 11.14, -17.21)
    canvas = window.canvas
    canvas.set_transform(transform)

    location = window_landmarks(canvas)

    retry.click()
    assert retry.isHidden()
    window.viewer_layout.activate()
    label = window.content_label
    assert label.height() == label.heightForWidth(label.width())
    assert canvas.y() == label.geometry().bottom() + 1
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
    retry.click()
    window._retry_dense_preview()
    deliver(app, window.operations)
    assert not retry.isHidden() and retry.isEnabled()
    app.processEvents()
    assert len(requests) == 2

    monkeypatch.setattr(controller, 'predict_dense', predict)
    retry.click()
    deliver(app, window.operations)
    assert len(requests) == 3 and window.active_content_mode() == channel
    assert window.session.selection.dense_prediction.request is requests[-1]
    assert retry.isHidden()
    assert window.geometry_presentation_actions['In context'].isChecked()
    assert window.evidence_opacity.value == 73
    assert canvas.transform.scale == transform.scale and np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
    assert store.children(context.id) == before


@pytest.mark.parametrize('change', ['observation', 'model', 'source', 'geometry', 'history'])
def test_retry_is_bound_to_current_prediction_view(app, window, preview, monkeypatch, change):
    _, _, context = preview
    requests = []

    def fail(pipeline, request):
        requests.append(request)
        raise ValueError('diagnostic failure')

    monkeypatch.setattr(controller, 'predict_dense', fail)
    select_mode(window, CHANNEL_MODES[0])
    app.processEvents()
    deliver(app, window.operations)
    assert not window.prediction_retry.isHidden()

    if change == 'observation':
        select_observation(window, 1)
    elif change == 'model':
        window.pipeline.phase_id += 1
        window.update_action_states()
    elif change == 'source':
        select_mode(window, 'Source image')
    elif change == 'geometry':
        window.actions['geometry_viewer'].trigger()
    else:
        window.history_viewer.select(context.id)

    assert window.prediction_retry.isHidden()
    window._retry_dense_preview()
    assert not window.operations.active
    assert len(requests) == 1


def test_pending_preview_rechecks_history_and_live_mode(app, window, preview):
    requests, _, context = preview
    select_mode(window, OVERVIEW_MODE)
    select_mode(window, 'Source image')
    app.processEvents()
    assert not requests and not window.operations.active

    select_mode(window, OVERVIEW_MODE)
    window.history_viewer.select(context.id)
    assert window.history_viewer.active
    assert not window.actions['geometry_viewer'].isEnabled()
    assert window.secondary_viewer_toolbar.isHidden()
    app.processEvents()
    assert not requests and not window.operations.active
    window.history_viewer.return_to_live()
    assert window.geometry_viewer_active()
    assert window.active_content_mode() == OVERVIEW_MODE
    app.processEvents()
    deliver(app, window.operations)
    assert len(requests) == 1

    window.actions['geometry_viewer'].trigger()
    window.history_viewer.select(context.id)
    window.history_viewer.return_to_live()
    assert not window.geometry_viewer_active()
    assert window.secondary_viewer_toolbar.isHidden()
    assert window.viewer_content.kind == 'source'


def test_geometry_follows_actual_tree_selection_and_respects_manual_deactivation(app, window, preview):
    from tests.integration.test_multigrid_viewer import find_result_item

    requests, _, _ = preview
    state = window.session.selection
    action = window.actions['geometry_viewer']
    evidence_actions = window.geometry_evidence_actions

    def select(identity):
        window.result_tree.setCurrentItem(find_result_item(window.result_tree, identity))

    result = state.snapshot.result
    grid = result.grids[0]
    lattice = LatticeConsensus(32., 32., 10., 20., (0, 1), (), False)
    compact = replace(grid.compact_result, lattice_evidence=BoundaryLatticeEvidence((), lattice))
    grid = replace(grid, compact_result=compact)
    state.replace(replace(result, grids=[grid]))
    state.select(nodes(state.snapshot)['preliminary'].children[0].id)
    window.refresh_snapshot()

    assert action.isChecked() and window.active_content_mode() == 'Source image'
    action.trigger()
    assert not action.isChecked() and window.secondary_viewer_toolbar.isHidden()
    window.refresh_snapshot()
    window.refresh_selection()
    window.redraw()
    assert not action.isChecked() and action.isEnabled()

    select(state.snapshot.geometry_id(0))
    assert action.isChecked() and all(not button.isEnabled() for mode, button in evidence_actions.items() if mode != 'Source image')
    evidence = nodes(state.snapshot)
    for kind in ('preliminary', 'plan', 'observations', 'lattice', 'validation'):
        action.trigger()
        select(evidence[kind].id)
        assert action.isChecked() and window.active_content_mode() == 'Source image'

    select(evidence['preliminary'].children[1].id)
    assert evidence_actions['Model input'].isEnabled()
    assert evidence_actions['Known mask'].isEnabled()
    assert evidence_actions['Model output'].isEnabled()
    select_mode(window, 'Model input')
    assert window.viewer_content.kind == 'context'
    select(evidence['observations'].children[2].id)
    assert window.active_content_mode() == 'Model input'
    assert evidence_actions['Known mask'].isEnabled() and not evidence_actions['Model output'].isEnabled()
    select(evidence['observations'].children[0].id)
    select_mode(window, CHANNEL_MODES[2])
    select(evidence['observations'].children[2].id)
    assert window.active_content_mode() == 'Source image'
    select(state.snapshot.detection_id(0))
    assert not action.isChecked() and not action.isEnabled()
    assert window.viewer_content.kind == 'source'
    app.processEvents()
    assert not requests


def test_geometry_and_cell_tools_are_optional_and_cell_tool_takes_priority(app, window):
    from recognition_lab.viewer.viewport import ViewportTransform
    from tests.integration.test_capture_continuation import initialized

    initialized(window)
    state = window.session.selection
    geometry = window.actions['geometry_viewer']
    cells = window.actions['select_cells']
    retained = state.refresh_cells
    geometry_button = next(button for button in window.viewer_toolbar.findChildren(QToolButton)
                           if button.defaultAction() is geometry)
    cell_button = next(button for button in window.viewer_toolbar.findChildren(QToolButton)
                       if button.defaultAction() is cells)
    assert not geometry_button.autoRaise() and not cell_button.autoRaise()
    assert geometry.isChecked() and geometry_button.isChecked()

    window.resize(1650, 900)
    window.show()
    app.processEvents()
    toolbar = window.viewer_toolbar

    def positions():
        toolbar.layout().activate()
        assert geometry_button.isVisible() and cell_button.isVisible()
        return geometry_button.x(), cell_button.x()

    initial_positions = positions()
    canvas = window.canvas
    canvas.set_transform(ViewportTransform(3, 11, 17))
    source_landmarks = window_landmarks(canvas)
    cells.trigger()
    assert positions() == initial_positions
    assert cells.isChecked() and not geometry.isChecked()
    assert cell_button.isChecked() and not geometry_button.isChecked()
    # Detection and geometry both refer to the same grid.
    for identity in (state.snapshot.detection_id(0), state.snapshot.geometry_id(0)):
        state.select(identity)
        window.refresh_selection()
    assert cells.isChecked() and geometry.isEnabled() and not geometry.isChecked()
    assert state.refresh_cells == retained

    geometry.trigger()
    assert positions() == initial_positions
    assert geometry.isChecked() and not cells.isChecked()
    assert geometry_button.isChecked() and not cell_button.isChecked()
    cells.setEnabled(False)
    assert not cell_button.isEnabled()
    assert window.active_content_mode() == 'Source image'
    geometry.trigger()
    assert positions() == initial_positions
    window.refresh_selection()
    app.processEvents()
    assert canvas.transform.scale == 3
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(source_landmarks))
    assert not geometry.isChecked() and not cells.isChecked()
    assert window.secondary_viewer_toolbar.isHidden() and state.refresh_cells == retained
    assert window.viewer_content.kind == 'source' and window.active_content_mode() == 'Source image'
    canvas.fit()
    cells.setEnabled(True)
    cells.trigger()
    app.processEvents()
    assert canvas.mode == 'fit'
    assert canvas.transform == ViewportTransform.fit(*canvas.image_size, canvas.width(), canvas.height())
    cells.trigger()
    app.processEvents()
    assert canvas.mode == 'fit' and window.secondary_viewer_toolbar.isHidden()
    assert canvas.transform == ViewportTransform.fit(*canvas.image_size, canvas.width(), canvas.height())


def test_geometry_retains_model_input_without_original_model(app, window, preview):
    requests, _, _ = preview
    evidence_actions = window.geometry_evidence_actions
    select_mode(window, CHANNEL_MODES[0])
    window.pipeline.phase_id += 1
    window.update_action_states()
    assert window.active_content_mode() == 'Source image'
    assert window.viewer_content.kind == 'source'
    assert not evidence_actions['Model output'].isEnabled()
    assert window.prediction_retry.isHidden()
    select_mode(window, 'Known mask')
    assert window.viewer_content.kind == 'context'
    app.processEvents()
    assert not requests


def test_prediction_toolbar_layout_and_flat_selection(app, window, preview):
    window.resize(1600, 850)
    window.show()
    app.processEvents()
    evidence = window.geometry_evidence_actions
    assert window.geometry_evidence.checkedAction() is evidence['Source image']
    assert [action.text() for action in evidence.values()] == [
        'Source image', 'Model input', 'Known mask', 'Model output',
    ]
    bar = window.prediction_viewer_toolbar
    views = window.prediction_view_actions
    primary = window.viewer_toolbar.geometry()
    secondary = window.secondary_viewer_toolbar
    controls = [secondary.widgetForAction(action) for action in (
        window.geometry_presentation_separator, *window.geometry_presentation_actions.values(),
        window.evidence_opacity_separator, window.dim_background, window.evidence_opacity,
    )]
    positions = [control.geometry() for control in controls]
    assert all(control.isVisible() for control in controls)
    assert bar.isHidden()
    evidence['Model output'].trigger()
    app.processEvents()
    assert bar.isVisible()
    assert [control.geometry() for control in controls] == positions
    assert window.viewer_toolbar.geometry() == primary
    assert bar.y() > window.secondary_viewer_toolbar.y()
    assert bar.geometry().bottom() < window.canvas.mapTo(bar.parentWidget(), window.canvas.rect().topLeft()).y()
    assert window.active_content_mode() == OVERVIEW_MODE
    assert [action.text() if not action.isSeparator() else '|' for action in bar.actions()] == [
        'Overview', '|', 'Cos X', 'Sin X', 'Cos Y', 'Sin Y', 'Occupancy',
        'Left boundary', 'Right boundary', 'Top boundary', 'Bottom boundary',
    ]
    assert window.prediction_views.actions() == list(views.values())
    for mode in CHANNEL_MODES:
        action = views[mode]
        action.trigger()
        assert action.data() == window.active_content_mode() == mode
        assert [view for view in views.values() if view.isChecked()] == [action]
        assert bar.widgetForAction(action).isChecked()
    select_observation(window, 1)
    assert window.active_content_mode() == CHANNEL_MODES[-1]

    output_height = window.canvas.height()
    for mode in ('Model input', 'Known mask', 'Source image'):
        evidence[mode].trigger()
        app.processEvents()
        assert bar.isHidden()
        assert window.canvas.height() > output_height
        assert [control.geometry() for control in controls] == positions
        assert window.viewer_toolbar.geometry() == primary
    evidence['Model output'].trigger()
    assert window.active_content_mode() == CHANNEL_MODES[-1]


@pytest.fixture
def contextual_preview(window, preview):
    from recognition_lab.capture.frame import Frame

    result = window.session.result
    window.session.replace_frame(Frame(np.zeros((200, 200, 3), dtype=np.uint8), None, 'test'))
    state = window.session.selection
    state.replace(result)
    state.select(nodes(state.snapshot)['preliminary'].children[0].id)
    window.refresh_snapshot()
    return preview


def test_context_controls_navigation_and_history_restore(window, contextual_preview):
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, _, context = contextual_preview
    canvas = window.canvas
    isolated, contextual = window.geometry_presentation_actions.values()
    assert contextual.isChecked() and isolated.isVisible() and contextual.isVisible()
    assert isolated.isEnabled() and contextual.isEnabled()

    isolated.trigger()
    select_mode(window, 'Model input')
    assert isolated.isVisible() and contextual.isVisible()
    isolated_transform = ViewportTransform(2, 11, 17)
    canvas.set_transform(isolated_transform)
    select_mode(window, 'Source image')
    source_transform = ViewportTransform(3, 1, 2)
    canvas.set_transform(source_transform)
    select_mode(window, 'Model input')
    assert canvas.transform == isolated_transform
    contextual.trigger()
    assert contextual.isChecked() and not isolated.isChecked()
    assert canvas.transform == source_transform and canvas.visualization is None

    select_mode(window, 'Source image')
    layer_preferences = window.layers()
    canvas.pointer = source_transform.to_viewport(1.5, 21.5)
    select_mode(window, 'Known mask')
    assert canvas.transform == source_transform and canvas.visualization is None
    assert 'Screenshot: 1.500, 21.500' in window.cursor_status.text()
    assert 'Model input: 5.750, 0.750' in window.cursor_status.text()
    assert 'Unknown' in window.cursor_status.text()
    assert 'In context · Screenshot pixels' in window.content_label.text()
    assert 'In context · Screenshot:' in window.image_status.text()
    original_selection = window.session.selection.selected
    window.viewer_clicked(canvas.pointer)
    assert window.session.selection.selected == original_selection

    evidence = canvas.contextual_evidence
    window.history_viewer.select(context.id)
    assert canvas.contextual_evidence is None and not contextual.isVisible()
    window.history_viewer.return_to_live()
    assert canvas.contextual_evidence is evidence
    assert canvas.transform == source_transform and contextual.isVisible() and contextual.isChecked()
    select_mode(window, 'Source image')
    assert contextual.isVisible() and contextual.isEnabled() and canvas.contextual_evidence is None
    assert canvas.visualization is not None and canvas.transform == source_transform
    assert window.layers() == layer_preferences
    assert not requests


def test_context_prediction_reuses_inference_and_is_isolated_for_overview(app, window, contextual_preview):
    requests, store, context = contextual_preview
    before = store.children(context.id)
    isolated, contextual = window.geometry_presentation_actions.values()
    select_mode(window, CHANNEL_MODES[0])
    contextual.trigger()
    assert 'Loading prediction' in window.content_label.text()
    assert window.prediction_retry.isHidden()
    assert window.canvas.contextual_evidence.image is None
    app.processEvents()
    isolated.trigger()
    contextual.trigger()
    deliver(app, window.operations)
    prediction = window.session.selection.dense_prediction
    assert window.canvas.contextual_evidence.tile is prediction.request.tile
    canvas = window.canvas
    for x, y, expected in ((1.5, 21.5, 'Unknown'), (6.5, 23.5, 'Known'), (75., 25., None)):
        window.viewer_content.update_cursor_status(canvas.inspect_at(*canvas.transform.to_viewport(x, y)))
        status = window.cursor_status.text()
        if expected is None:
            assert 'Model input' not in status and 'Value:' not in status
        else:
            assert expected in status and 'Value: 0.000000' in status

    select_mode(window, OVERVIEW_MODE)
    assert contextual.isVisible() and contextual.isEnabled() and canvas.contextual_evidence is None
    assert contextual.isChecked()
    for channel in (4, 7, 2):
        select_mode(window, CHANNEL_MODES[channel])
        assert contextual.isVisible() and canvas.contextual_evidence.tile is prediction.request.tile

    app.processEvents()
    assert len(requests) == 1 and window.session.selection.dense_prediction is prediction
    assert store.children(context.id) == before
    select_observation(window, 1)
    assert contextual.isChecked() and canvas.contextual_evidence.image is None
    app.processEvents()
    deliver(app, window.operations)
    assert len(requests) == 2 and canvas.contextual_evidence.tile is requests[-1].tile


def test_prediction_row_preserves_contextual_viewport(app, window, contextual_preview):
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = contextual_preview
    records = store.children(context.id)
    window.resize(1600, 850)
    window.show()
    select_mode(window, CHANNEL_MODES[2])
    window.geometry_presentation_actions['In context'].trigger()
    app.processEvents()
    deliver(app, window.operations)
    canvas = window.canvas
    canvas.set_transform(ViewportTransform(2.375, 11.125, -17.25))

    location = window_landmarks(canvas)
    prediction = window.session.selection.dense_prediction
    for evidence in ('Known mask', 'Model output', 'Known mask', 'Model output'):
        window.geometry_evidence_actions[evidence].trigger()
        app.processEvents()
        assert window.prediction_viewer_toolbar.isHidden() == (evidence == 'Known mask')
        assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
        assert window.session.selection.dense_prediction is prediction
    assert window.active_content_mode() == CHANNEL_MODES[2]
    window.geometry_presentation_actions['Isolated'].trigger()
    app.processEvents()
    canvas.set_transform(ViewportTransform(4.125, -20.25, -18.625))
    isolated_location = window_landmarks(canvas)
    window.explorer_dock.hide()
    window.resize(1320, 760)
    app.processEvents()
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(isolated_location))

    window.geometry_presentation_actions['In context'].trigger()
    app.processEvents()
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
    select_mode(window, 'Source image')
    app.processEvents()
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
    select_mode(window, 'Known mask')
    window.explorer_dock.show()
    app.processEvents()
    assert np.asarray(window_landmarks(canvas)) == pytest.approx(np.asarray(location))
    assert len(requests) == 1
    assert store.children(context.id) == records


def test_legacy_opacity_setting_loads_as_contextual(window):
    from recognition_lab.app.main_window import MainWindow

    window.app_settings.setValue('viewer/prediction_opacity', 41)
    window.app_settings.sync()
    restored = MainWindow()
    try:
        assert restored.evidence_opacity.value == 41
        assert restored._active_opacity(OVERVIEW_MODE) == 100
        assert not restored.app_settings.contains('viewer/isolated_opacity')
    finally:
        restored.close()


def test_evidence_opacity_is_independent_and_presentation_only(app, window, contextual_preview, monkeypatch):
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = contextual_preview
    records = store.children(context.id)
    bar = window.secondary_viewer_toolbar
    action = window.evidence_opacity
    separator = window.evidence_opacity_separator
    control = bar.widgetForAction(action)
    slider = control.findChild(QSlider)
    presets = control.findChild(QToolButton)
    key = 'viewer/prediction_opacity'
    assert (slider.minimum(), slider.maximum(), slider.value()) == (0, 100, 50)
    isolated_key = 'viewer/isolated_opacity'
    assert not any(window.app_settings.contains(k) for k in (key, isolated_key))
    assert [item.text() for item in presets.menu().actions()] == ['0%', '25%', '50%', '75%', '100%']
    width = presets.width()
    control.resize(control.sizeHint().width() + 200, control.sizeHint().height())
    control.layout().activate()
    assert slider.x() - control.findChild(QLabel).geometry().right() <= control.layout().spacing() + 1
    source = window.canvas.source_image
    assert action.isVisible() and separator.isVisible()
    assert action.isEnabled() and slider.isEnabled()
    actions = bar.actions()
    assert actions.index(window.geometry_presentation_actions['In context']) < actions.index(separator)
    assert actions.index(separator) < actions.index(window.dim_background) < actions.index(action)
    assert slider.toolTip() == slider.statusTip() == action.toolTip()

    window.geometry_presentation_actions['Isolated'].trigger()
    assert slider.value() == 100 and presets.text() == '100%'
    presets.menu().actions()[3].trigger()
    assert slider.value() == 75 and window.app_settings.value(isolated_key, type=int) == 75
    assert window.canvas.source_image is source
    select_mode(window, CHANNEL_MODES[0])
    assert action.isVisible() and separator.isVisible()
    assert action.isEnabled() and slider.isEnabled()
    slider.setValue(60)
    assert not requests and 'Loading prediction' in window.content_label.text()
    app.processEvents()
    deliver(app, window.operations)
    canvas = window.canvas
    state = window.session.selection
    selected, prediction = state.selected, state.dense_prediction
    tile = prediction.request.tile
    transform = ViewportTransform(2.37, 11.14, -17.21)
    canvas.set_transform(transform)
    slider.setValue(0)
    assert canvas.transform == transform and canvas.mode == 'manual'
    assert canvas.image_size == tile.image.size
    assert canvas.source_image.tobytes() == tile.image.convert('RGBA').tobytes()
    assert state.selected == selected and state.dense_prediction is prediction
    assert window.active_content_mode() == CHANNEL_MODES[0]

    window.geometry_presentation_actions['In context'].trigger()
    canvas.set_transform(transform)
    evidence = canvas.contextual_evidence
    assert evidence.evidence_opacity == 50
    settings_writes = []
    set_value = window.app_settings.setValue
    def record_write(key, value):
        settings_writes.append((key, value))
        set_value(key, value)
    monkeypatch.setattr(window.app_settings, 'setValue', record_write)
    menu = QMenu(window)
    menu.addAction(action)
    overflow_slider = menu.findChild(QSlider)
    overflow_presets = menu.findChild(QToolButton)
    assert overflow_slider.value() == 50 and not settings_writes
    overflow_presets.menu().actions()[1].trigger()
    assert slider.value() == evidence.evidence_opacity == 25
    assert presets.text() == overflow_presets.text() == '25%'
    overflow_slider.setValue(73)
    assert slider.value() == 73 and presets.text() == overflow_presets.text() == '73%'
    assert presets.width() == width
    assert settings_writes == [(key, 25), (key, 73)]
    assert canvas.contextual_evidence is evidence and evidence.evidence_opacity == 73
    assert canvas.transform == transform and state.selected == selected
    assert state.dense_prediction is prediction and window.active_content_mode() == CHANNEL_MODES[0]
    app.processEvents()
    assert len(requests) == 1 and store.children(context.id) == records

    window.history_viewer.select(context.id)
    assert not action.isVisible() and not separator.isVisible()
    assert not window.geometry_presentation_separator.isVisible()
    assert not any(item.isVisible() for item in window.geometry_presentation_actions.values())
    assert canvas.contextual_evidence is None
    window.history_viewer.return_to_live()
    assert action.isVisible() and canvas.contextual_evidence is evidence
    assert slider.value() == 73 and canvas.transform == transform
    isolated, contextual = window.geometry_presentation_actions.values()
    presentation_separator = window.geometry_presentation_separator
    for mode in ('Source image', 'Model input', 'Known mask', OVERVIEW_MODE, *CHANNEL_MODES):
        controls = (isolated, contextual, presentation_separator, window.dim_background, action, separator)
        assert all(item.isVisible() and item.isEnabled() for item in controls)
        select_mode(window, mode)
        assert slider.isEnabled() and overflow_slider.isEnabled()
        assert contextual.isChecked() and not isolated.isChecked()
        assert slider.value() == overflow_slider.value() == (0 if mode == OVERVIEW_MODE else 73)
        if mode == OVERVIEW_MODE:
            assert canvas.contextual_evidence is None
            assert window.viewer_content.kind == 'prediction_overview'
    assert canvas.contextual_evidence.evidence_opacity == 73
    app.processEvents()
    assert len(requests) == 1 and store.children(context.id) == records
    assert settings_writes == [(key, 25), (key, 73)]
    window.app_settings.sync()
    restored = MainWindow()
    try:
        assert restored.evidence_opacity.value == 73
        assert restored._active_opacity(OVERVIEW_MODE) == 0
        assert not restored.evidence_opacity.isVisible()
    finally:
        restored.close()


@pytest.mark.parametrize('mode', ['Model input', 'Known mask'])
def test_observation_evidence_opacity_updates_in_place(app, window, contextual_preview, mode):
    from recognition_lab.inspection.observation_view import mask_image
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = contextual_preview
    records = store.children(context.id)
    layers = window.layers()
    state = window.session.selection
    selected = state.selected
    tile = state.snapshot.prepared(selected)
    expected = tile.image if mode == 'Model input' else mask_image(tile)
    expected_pixels = expected.convert('RGBA').tobytes()
    opacity = window.evidence_opacity
    slider = window.secondary_viewer_toolbar.widgetForAction(opacity).findChild(QSlider)
    canvas = window.canvas
    isolated, contextual = window.geometry_presentation_actions.values()

    isolated.trigger()
    select_mode(window, mode)
    assert isolated.isChecked() and opacity.isEnabled()
    assert canvas.source_image.tobytes() == expected_pixels
    contextual.trigger()
    assert opacity.isEnabled()
    evidence = canvas.contextual_evidence
    assert evidence.tile is tile and evidence.evidence_opacity == 50
    transform = ViewportTransform(2.37, 11.14, -17.21)
    canvas.set_transform(transform)
    for value in (0, 100, 50, 27):
        slider.setValue(value)
        assert canvas.contextual_evidence is evidence
        assert evidence.evidence_opacity == value
        assert canvas.transform == transform and canvas.mode == 'manual'
        assert state.selected == selected and window.active_content_mode() == mode
        assert contextual.isChecked() and window.layers() == layers

    isolated.trigger()
    assert opacity.isEnabled() and slider.value() == 100
    slider.setValue(0)
    assert canvas.source_image.tobytes() == expected_pixels
    contextual.trigger()
    assert canvas.contextual_evidence.evidence_opacity == 27
    app.processEvents()
    assert not requests and store.children(context.id) == records


def test_direct_switch_to_cells_cancels_preview(app, window, preview, monkeypatch):
    from recognition_lab.recognition import state as selection_state
    from tests.support.cells import board, publish, recognition

    requests, _, _ = preview
    state = window.session.selection
    result = state.snapshot.result
    # The retained-evidence fixture has rejected geometry. Supply an eligible
    # cell result to exercise the two tools without running a cell model.
    monkeypatch.setattr(selection_state, 'cell_requirements', lambda *args: [])
    publish(state, recognition(window.session.frame.image, result, result.grids[0], board()))
    window.refresh_selection()
    cells = window.actions['select_cells']
    geometry = window.actions['geometry_viewer']
    select_mode(window, OVERVIEW_MODE)
    assert window._dense_preview_timer.isActive() and cells.isEnabled()

    cells.trigger()
    assert cells.isChecked() and not geometry.isChecked()
    assert not window.secondary_viewer_toolbar.isHidden()
    assert all(action.isVisible() for action in window.cell_tool_controls)
    assert not any(action.isVisible() for action in (
        *window.geometry_presentation_actions.values(), window.geometry_presentation_separator,
        window.evidence_opacity, window.evidence_opacity_separator,
    ))
    assert not window._dense_preview_timer.isActive()
    app.processEvents()
    assert not requests and not window.operations.active

    state.clear_cell_result(state.geometry_id())
    window.refresh_selection()
    assert not cells.isChecked() and window.secondary_viewer_toolbar.isHidden()
    state.select(state.snapshot.geometry_id(0))
    window.refresh_selection()
    assert geometry.isChecked() and window.active_content_mode() == 'Source image'
    select_observation(window, 0)
    assert window.active_content_mode() == OVERVIEW_MODE
    assert window._dense_preview_timer.isActive()


@pytest.mark.parametrize('tool', ['normal', 'cells', 'isolated'])
def test_history_preserves_live_state_and_viewport_center(app, window, contextual_preview, tool):
    from recognition_lab.viewer.viewport import ViewportTransform
    from tests.integration.test_capture_continuation import initialized

    _, _, context = contextual_preview
    if tool == 'isolated':
        window.geometry_presentation_actions['Isolated'].trigger()
        select_mode(window, CHANNEL_MODES[7])
    else:
        window.pipeline.phase_id = 2
        initialized(window)
        window.actions['select_cells' if tool == 'cells' else 'geometry_viewer'].trigger()

    window.resize(1600, 850)
    window.show()
    app.processEvents()
    if window.operations.active:
        deliver(app, window.operations)
    canvas = window.canvas
    canvas.set_transform(ViewportTransform(3, 11, 17))
    overlays = window.actions['show_overlays']
    overlays.setChecked(False)

    def center():
        return canvas.transform.to_image(canvas.width() / 2, canvas.height() / 2)

    def live_state():
        state = window.session.selection
        return (state.selected, state.selected_cell, state.refresh_cells,
                window.geometry_viewer_active(), window.actions['select_cells'].isChecked(),
                window.active_content_mode(), window.prediction_views.checkedAction().data(),
                window.prediction_viewer_toolbar.isHidden(), window.layers())

    original = live_state()
    location = center()
    window.history_viewer.select(context.id)
    assert window.prediction_viewer_toolbar.isHidden()
    assert window.secondary_viewer_toolbar.isHidden()
    assert canvas.visualization is None and canvas.contextual_evidence is None
    assert not window.actions['select_cells'].isEnabled() and not window.result_tree.isEnabled()
    window.viewer_clicked((20, 20))
    window.resize(1680, 930)
    app.processEvents()
    window.history_viewer.return_to_live()
    app.processEvents()
    assert live_state() == original
    assert canvas.transform.scale == 3 and center() == pytest.approx(location)
    assert (canvas.visualization is None) == (tool == 'isolated')
    assert not window.show_overlays.isChecked() and not canvas.overlays_visible
    window.show_overlays.setChecked(True)
    assert overlays.isChecked() and canvas.overlays_visible


@pytest.mark.parametrize('mode', ['Model input', 'Known mask', CHANNEL_MODES[0]])
def test_preferred_evidence_restores_after_repeated_fallback(app, window, contextual_preview, mode):
    requests, store, context = contextual_preview
    records = store.children(context.id)
    state = window.session.selection
    geometry = window.actions['geometry_viewer']
    evidence = window.geometry_evidence_actions
    select_mode(window, mode)

    for identity in (state.snapshot.geometry_id(0), nodes(state.snapshot)['observations'].id,
                     state.snapshot.detection_id(0)):
        state.select(identity)
        window.refresh_selection()
        window.redraw()
        assert evidence['Source image'].isChecked()
        assert window.active_content_mode() == 'Source image'

    select_observation(window, 1)
    assert window.active_content_mode() == mode
    assert window.canvas.contextual_evidence is not None
    geometry.trigger()
    window.redraw()
    assert not geometry.isChecked()
    geometry.trigger()
    assert window.active_content_mode() == mode

    app.processEvents()
    if window.operations.active:
        deliver(app, window.operations)
    assert len(requests) == int(mode in CHANNEL_MODES)
    assert store.children(context.id) == records

    state.select(state.snapshot.geometry_id(0))
    window.refresh_selection()
    assert evidence['Source image'].isChecked()
    evidence['Source image'].trigger()
    select_observation(window, 0)
    app.processEvents()
    assert window.active_content_mode() == 'Source image'
    assert len(requests) == int(mode in CHANNEL_MODES)


def test_dim_background_persists_and_updates_context_in_place(app, window, contextual_preview):
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.viewer.viewport import ViewportTransform

    requests, store, context = contextual_preview
    records = store.children(context.id)
    canvas = window.canvas
    canvas.set_transform(ViewportTransform(2, 11, 17))
    transform = canvas.transform
    pixels = canvas.source_image
    dim = window.dim_background
    assert not dim.isChecked()
    menu = QMenu(window)
    menu.addAction(dim)
    assert menu.actions() == [dim]
    isolated, contextual = window.geometry_presentation_actions.values()
    isolated.trigger()
    menu.actions()[0].trigger()
    slider = window.secondary_viewer_toolbar.widgetForAction(window.evidence_opacity).findChild(QSlider)
    slider.setValue(27)
    contextual.trigger()
    slider.setValue(34)
    isolated.trigger()
    assert window.secondary_viewer_toolbar.widgetForAction(dim).isChecked()
    assert canvas.transform == transform and canvas.source_image is pixels
    select_mode(window, 'Known mask')
    assert canvas.contextual_evidence is None
    pixels = canvas.source_image
    dim.trigger()
    assert canvas.source_image is pixels
    contextual.trigger()
    evidence = canvas.contextual_evidence
    assert evidence.evidence_opacity == 34 and not evidence.dim_background
    assert canvas.transform == transform
    dim.trigger()
    assert canvas.contextual_evidence is evidence and evidence.dim_background
    assert evidence.evidence_opacity == 34 and canvas.transform == transform
    isolated.trigger()
    app.processEvents()
    assert not requests and store.children(context.id) == records

    window.app_settings.sync()
    restored = MainWindow()
    try:
        assert restored.geometry_presentation_actions['Isolated'].isChecked()
        assert restored.dim_background.isChecked()
        assert restored.evidence_opacity.value == 27
    finally:
        restored.close()


def test_historical_dense_presentation_uses_exact_artifact(app, window, preview, tmp_path, monkeypatch):
    from PIL import Image

    from recognition_lab.execution import Lifecycle
    from recognition_lab.history.result_snapshots import DenseInspectionSnapshot
    from recognition_lab.inspection.dense_inspection import CHANNEL_NAMES, DenseRequest, channel_image, prediction_overview
    from recognition_lab.viewer.pixel_inspection import inspect_pixel
    from recognition_lab.viewer.viewport import ViewportTransform

    _, store, _ = preview
    from tests.support.observations import example
    path = tmp_path / 'dense-source.png'
    source = Image.fromarray(np.arange(200 * 200 * 3, dtype=np.uint8).reshape(200, 200, 3))
    source.save(path)
    result, _, _ = example(source)
    result.geometry_provenance = window.session.result.geometry_provenance
    predictions = []
    context_ids = []
    executions = []
    recorder = window.history_recorder
    for index, observation in enumerate((0, 1, 0)):
        if index in (0, 2):
            window.load_image(path)
            context_ids.append(recorder.current_context.id)
        selection = window.session.selection
        selection.replace(result)
        select_observation(window, observation)
        window.refresh_snapshot()
        request = DenseRequest.capture(selection, window.pipeline)
        tile = request.tile
        width, height = tile.image.size
        fields = np.linspace(-1, 1, 9 * height * width, dtype=np.float32).reshape(9, height, width)
        fields += index / 32
        predictions.append(DensePrediction(request, fields, 12.5))
        transform = tile.crop_transform
        snapshot = DenseInspectionSnapshot(
            request.identity.kind, request.identity.index, request.identity.subindex,
            CHANNEL_NAMES, fields.shape, fields.dtype.str, fields.tobytes(), tile.known_mask.tobytes(),
            tuple(tile.box), tuple(tile.requested_box), tuple(transform.source_size),
            tuple(transform.resized_size), tuple(transform.canvas_size), tuple(transform.offset),
            request.provenance.model_id, request.provenance.resolved_device, 12.5)
        execution = store.create_execution(context_ids[-1], 'dense inspection')
        store.add_input(execution.id, recorder.image_for_frame(window.session.frame).id)
        store.transition(execution.id, Lifecycle.RUNNING)
        recorder.repository.record_result_payload(context_ids[-1], 'dense_inspection', snapshot,
                                                  producer_id=execution.id)
        store.transition(execution.id, Lifecycle.COMPLETED)
        executions.append(execution)

    calls = []

    def predict(_, request):
        calls.append(request)
        return DensePrediction(request, predictions[-1].fields, 12.5)

    monkeypatch.setattr(controller, 'predict_dense', predict)
    select_mode(window, CHANNEL_MODES[0])
    app.processEvents()
    deliver(app, window.operations)

    live = window.session.selection
    live_prediction = live.dense_prediction
    live_identity = live.selected
    contextual = window.geometry_presentation_actions['In context']
    isolated = window.geometry_presentation_actions['Isolated']
    contextual.trigger()
    select_mode(window, CHANNEL_MODES[0])
    original_overlay = window.canvas.contextual_evidence
    live_content = window.active_content_mode()
    before = tuple(store.children(context_id) for context_id in context_ids)
    decoded = []
    decode_fields = DenseInspectionSnapshot.fields

    def track(snapshot):
        decoded.append(snapshot)
        return decode_fields(snapshot)

    monkeypatch.setattr(DenseInspectionSnapshot, 'fields', track)
    viewer = window.history_viewer
    viewer.select(context_ids[0])
    assert viewer.dense is None
    assert not window.geometry_evidence_actions['Model output'].isEnabled()

    artifact_ids = []
    image_ids = []
    for execution, prediction in zip(executions, predictions, strict=True):
        viewer.select(execution.id)
        selected = viewer.presentation.selected
        assert selected.kind == 'dense'
        artifact_ids.append(selected.snapshot[-1])
        image_ids.append(selected.snapshot[0])
        snapshot = viewer.dense.snapshot
        assert snapshot.selection_subindex == prediction.request.identity.subindex
        assert snapshot.model_id == 7 and snapshot.device == 'cpu'
        assert snapshot.origin.value == 'diagnostic_reinference'
        assert viewer.dense.fields.dtype == prediction.fields.dtype
        np.testing.assert_array_equal(viewer.dense.fields, prediction.fields)
        np.testing.assert_array_equal(viewer.dense.tile.known_mask, prediction.request.tile.known_mask)

    assert len(set(artifact_ids)) == 3 and len(decoded) == 3
    assert image_ids[0] == image_ids[1] != image_ids[2]
    assert viewer.dense.snapshot.channel_names == tuple(mode.removeprefix('Prediction: ') for mode in CHANNEL_MODES)

    canvas = window.canvas
    select_mode(window, CHANNEL_MODES[0])
    evidence = canvas.contextual_evidence
    assert evidence.destination == pytest.approx(original_overlay.destination)
    np.testing.assert_array_equal(np.asarray(evidence.image), np.asarray(original_overlay.image))
    np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., :3], np.asarray(Image.open(path)))
    for x, y in ((1.5, 21.5), (6.5, 23.5), (75., 25.)):
        inspection = inspect_pixel(canvas.source_image, x, y)
        viewer.cursor(inspection)
        history_text = window.cursor_status.text()
        mapped = original_overlay.inspect(x, y)
        if mapped is None:
            assert 'Value:' not in history_text
        else:
            i, j = mapped.pixel
            assert f'Value: {live_prediction.fields[0, j, i]:.6f}' in history_text
            assert ('Known' if live_prediction.request.tile.known_mask[j, i] else 'Unknown') in history_text

    transform = ViewportTransform(2, 11, 17)
    canvas.set_transform(transform)
    window.evidence_opacity._edit_value(73)
    assert evidence.evidence_opacity == 73 and canvas.transform == transform
    window.dim_background.trigger()
    assert evidence.dim_background and canvas.transform == transform
    isolated.trigger()
    for index, mode in enumerate(CHANNEL_MODES):
        select_mode(window, mode)
        np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., :3],
                                      np.asarray(channel_image(live_prediction.fields, index,
                                                               background=live_prediction.request.tile.image,
                                                               opacity=window.evidence_opacity.value)))
    assert window.evidence_opacity.isEnabled()
    select_mode(window, OVERVIEW_MODE)
    for opacity in (0, 37, 100):
        window.evidence_opacity._edit_value(opacity)
        np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., :3],
                                      np.asarray(prediction_overview(live_prediction.fields,
                                                                     background=live_prediction.request.tile.image,
                                                                     opacity=opacity)))
    select_mode(window, 'Model input')
    np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., :3],
                                  np.asarray(live_prediction.request.tile.image))
    contextual.trigger()
    input_evidence = canvas.contextual_evidence
    assert input_evidence.destination == pytest.approx(original_overlay.destination)
    x0, y0, x1, y1 = live_prediction.request.tile.box
    np.testing.assert_array_equal(np.asarray(input_evidence.image)[..., :3],
                                  np.asarray(live_prediction.request.tile.image)[:y1-y0, :x1-x0])
    isolated.trigger()
    select_mode(window, 'Known mask')
    np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., 0],
                                  live_prediction.request.tile.known_mask * 255)
    contextual.trigger()
    assert canvas.contextual_evidence.destination == pytest.approx(original_overlay.destination)
    assert canvas.transform == transform
    assert window.geometry_evidence_actions['Model input'].isEnabled()
    selected = viewer.presentation.selected
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    viewer.refresh()
    assert viewer.presentation.selected == selected and len(decoded) == 3
    assert window.prediction_retry.isHidden() and not window.prediction_retry.isEnabled()
    window._schedule_dense_preview()
    window._request_dense_preview()
    window._retry_dense_preview()
    app.processEvents()
    assert len(calls) == 1 and not window.operations.active
    assert tuple(store.children(context_id) for context_id in context_ids) == before

    viewer.return_to_live()
    assert live.dense_prediction is live_prediction and live.selected == live_identity
    assert window.active_content_mode() == live_content and contextual.isChecked()
    assert canvas.contextual_evidence.tile is live_prediction.request.tile

    window.pipeline.phase = None
    live.replace(None)
    viewer.select(executions[-1].id)
    assert viewer.dense.model_input is not None
    payloads = window.history_recorder.repository._payloads
    assert image_ids[-1] in payloads
    source_payload = payloads.pop(image_ids[-1])
    viewer.refresh()
    assert viewer.dense.model_input is None
    assert not window.geometry_evidence_actions['Model input'].isEnabled()
    assert window.geometry_evidence_actions['Known mask'].isEnabled()
    select_mode(window, CHANNEL_MODES[0])
    assert not window.evidence_opacity.isEnabled()
    np.testing.assert_array_equal(np.asarray(canvas.source_image)[..., :3],
                                  channel_image(live_prediction.fields, 0))
    payloads[image_ids[-1]] = source_payload
    viewer.refresh()
    assert viewer.dense.model_input is not None
    payloads.pop(artifact_ids[-1])
    viewer.refresh()
    assert viewer.dense is None and not window.geometry_evidence_actions['Model output'].isEnabled()
    assert window.active_content_mode() == 'Source image' and canvas.contextual_evidence is None
    viewer.return_to_live()
