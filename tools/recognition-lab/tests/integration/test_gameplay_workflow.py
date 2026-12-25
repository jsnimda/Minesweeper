from types import SimpleNamespace
from fractions import Fraction

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QThread, QTimer
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency

from recognition_lab import gameplay_execution
from recognition_lab.app import gameplay_controller, main_window as ui
from recognition_lab.capture.frame import CaptureProvenance, Frame, FrameMetadata
from recognition_lab.gameplay_execution import VerifiedPrimaryMapping
from recognition_lab.recognition.results import DesktopMapping
from recognition_lab.solver_controller import SolverResult
from recognition_lab.viewer.viewport import ViewportTransform
from tests.integration.test_capture_continuation import window
from cell_recognition.labels import VISIBLE_CLASSES
from tests.support.cells import board as display_board
from tests.support.cells import grids_result, publish, recognition
from tests.support.qt import hold_single_shots, wait_until


qt_single_shot = QTimer.singleShot


def board(states):
    x, y = np.array([2., 6., 10., 14.]), np.array([2., 6., 10.])
    rectangles = np.array([[[x[c], y[r], x[c + 1], y[r + 1]] for c in range(3)] for r in range(2)])
    prediction = SimpleNamespace(rows=2, columns=3, x_edges=x, y_edges=y, source_rectangles=rectangles,
                                 extraction_valid=np.ones((2, 3), dtype=bool),
                                 visible_predictions=np.array([[VISIBLE_CLASSES.index(v) for v in row] for row in states]))
    display = display_board()
    for name in ("cell_images", "visible_probabilities", "confidence", "surface_probabilities", "content_probabilities", "invalid_mass"):
        setattr(prediction, name, getattr(display, name))
    return prediction


@pytest.fixture
def game(app, window, monkeypatch):
    # Keep callbacks deferred on the GUI thread without paying gameplay delays.
    monkeypatch.setattr(gameplay_controller, 'QTimer', SimpleNamespace(
        singleShot=lambda delay, callback: qt_single_shot(0, window, callback)))
    # All capture, activation and mouse operations are fakes.
    monkeypatch.setattr("recognition_lab.app.gameplay_controller._requires_game_activation", lambda: False)
    states = [['hidden', 'hidden', 'hidden'], ['one', 'hidden', 'hidden']]
    pixels = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3).copy()
    mapping = DesktopMapping(0, 0, 16, 12, 16, 12)
    provenance = CaptureProvenance('MSS', (0, 0, 16, 12), None, True)
    frame = Frame(pixels.copy(), mapping, 'mock', provenance)
    window.set_frame(frame)
    window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    prediction = board(states)
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    selection = window.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    value = recognition(frame.image, result, result.grids[0], prediction)
    publish(selection, value)
    selection.select_cell(1, 2)
    request = window.solver_controller.make_request(selection.geometry_id(), value)
    analysis = BoardAnalysis(((0, 1),), (), (), AnalysisStatus.COMPLETE, Consistency.UNKNOWN,
                             (), 0, 0, (), method=AnalysisMethod.BASIC)
    window.solver_controller._results[request.identity] = SolverResult(request, analysis, 0)
    calls = []
    def capture(*args):
        calls.append(args)
        return Frame(pixels.copy(), mapping, 'mock', provenance, FrameMetadata('full-screen capture', capture_duration_ms=42.0))
    def recognize(image, result, grid):
        return recognition(image, result, grid, board(states))
    class Mouse:
        def __init__(self): self.clicks = []; self.moves = []; self.target = None
        def position(self): return (5, 6)
        def moveTo(self, *args, **kwargs):
            self.target = args
            if kwargs.get('_pause') is False: self.moves.append((args, kwargs))
        def mouseDown(self, **kwargs): self._held = kwargs
        def mouseUp(self, **kwargs): self.click(**kwargs)
        def click(self, **kwargs):
            kwargs = dict(kwargs, x=self.target[0], y=self.target[1])
            self.clicks.append(kwargs)
            column = int((kwargs['x'] - 2) // 4)
            states[0][column] = 'revealed_empty'
            pixels[3, 3 + 4 * column] ^= 255
    mouse = Mouse()
    monkeypatch.setattr(ui, 'capture_frame', capture)
    monkeypatch.setattr(window.pipeline, 'recognize_cells', recognize)
    monkeypatch.setattr(window, 'verified_primary_mapping', lambda: VerifiedPrimaryMapping(16, 12, True))
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    window.gameplay_controller.mouse = mouse
    window.refresh_selection()
    return SimpleNamespace(window=window, states=states, pixels=pixels, capture=calls, mouse=mouse,
                           warnings=warnings, result=result, initial=value)


def wait_for_gameplay(window):
    wait_until(lambda: not window.gameplay_controller.active, 'gameplay to finish')


def test_complete_gameplay_refreshes_and_analyzes_once(app, game, monkeypatch):
    window = game.window
    requested, delivered = [], []

    def schedule(delay, callback):
        requested.append(delay)

        def run():
            delivered.append((delay, QThread.currentThread()))
            callback()

        qt_single_shot(0, window, run)

    monkeypatch.setattr(gameplay_controller, 'QTimer', SimpleNamespace(singleShot=schedule))
    game.window.preferences_controller.values['auto_run_recognition'] = True
    automatic_requests = []
    monkeypatch.setattr(game.window, '_schedule_acquired_recognition', automatic_requests.append)
    window.canvas.set_transform(ViewportTransform(2, 8, -3))
    assert window.actions['play_next_step'].isEnabled()
    window.actions['play_next_step'].trigger()
    try:
        assert requested == [250] and not delivered
        assert window.gameplay_controller.active and window.capture_in_progress
        assert not game.capture and not game.mouse.clicks
        wait_for_gameplay(window)
    finally:
        window.gameplay_controller.cancel()
    assert requested == [250, 100, 0, 0]
    assert delivered == [(delay, app.thread()) for delay in requested]
    assert len(game.mouse.clicks) == 1 and len(game.capture) == 1
    inspector = window.inspector_controller.image_inspector
    inspector.copy_report()
    from PySide6.QtWidgets import QApplication
    assert 'Duration (ms): 42.0' in QApplication.clipboard().text()
    assert window.session.frame.metadata.capture_duration_ms == 42.0
    assert all(call == ('MSS', dict(left=0, top=0, width=16, height=12), None, True)
               for call in game.capture)
    assert window.session.result.carried_geometry and window.session.result is not game.result
    assert window.session.selection.cell_result is not game.initial
    assert window.session.selection.selected_cell == (1, 2)
    assert window.solver_controller.current_result is not None
    assert window.canvas.transform == ViewportTransform(2, 8, -3)
    assert window.active_content_mode() == 'Source image'
    assert not game.warnings and not window.gameplay_controller.active
    log = window.session_log.text()
    assert 'actions: 1 completed, 0 skipped, 1 planned' in log
    assert 'stage durations may overlap; screen capture includes final recapture' in log
    for text in ('Screen capture: 1 /', 'Mouse execution: 1 /',
                 'Final recapture: 1 /', 'Final recognition: 1 /', 'Final solver analysis: 1 /', 'total: 1 /'):
        assert text in log
    assert not automatic_requests


def test_changed_mapping_rejected_before_click(app, game, monkeypatch):
    calls = 0
    def calibration():
        nonlocal calls
        calls += 1
        if calls > 1:
            raise ValueError('calibration lost')
        return VerifiedPrimaryMapping(16, 12, True)
    monkeypatch.setattr(game.window, 'verified_primary_mapping', calibration)
    game.window.gameplay_controller.start()
    wait_for_gameplay(game.window)
    assert not game.mouse.clicks and game.warnings


def set_analysis(window, *, safe=(), unresolved=(), probabilities=None,
                 consistency=Consistency.UNKNOWN, method=AnalysisMethod.BASIC):
    selection = window.session.selection
    value = selection.cell_result
    request = window.solver_controller.make_request(selection.geometry_id(), value)
    analysis = BoardAnalysis(safe, (), unresolved, AnalysisStatus.COMPLETE, consistency,
                             (), 0, 0, (), method=method, probabilities=probabilities)
    window.solver_controller._results[request.identity] = SolverResult(request, analysis, 0)
    window.refresh_selection()


def test_repeated_steps_require_another_user_action(app, game, monkeypatch):
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: None)
    window = game.window
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.mouse.clicks) == 1
    set_analysis(window, safe=((0, 2),))
    assert len(game.mouse.clicks) == 1
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.mouse.clicks) == 2 and not game.warnings
    summaries = [entry for entry in window.session_log.entries if '| gameplay | completed;' in entry]
    assert len(summaries) == 2
    assert all('actions: 1 completed, 0 skipped, 1 planned' in entry and 'Screen capture: 1 /' in entry
               for entry in summaries)


def test_guess_executes_only_lowest_known_risk(app, game):
    window = game.window
    set_analysis(window, unresolved=((0, 1), (0, 2)),
                 probabilities=(((0, 1), Fraction(1, 3)), ((0, 2), Fraction(1, 2))),
                 consistency=Consistency.CONSISTENT, method=AnalysisMethod.LOCAL_PROBABILITY)
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.mouse.clicks) == 1 and game.mouse.clicks[0]['x'] == 8


def test_batch_reveals_all_planned_safe_cells(app, game):
    window = game.window
    set_analysis(window, safe=((0, 1), (0, 2)))
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.mouse.clicks) == 2 and not game.warnings
    assert len(game.capture) == 1
    assert 'actions: 2 completed, 0 skipped, 2 planned' in window.session_log.text()


def test_stale_scheduled_callback_does_not_capture_or_click(app, game, monkeypatch):
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    original = game.window.session.result
    game.window.gameplay_controller.start()
    game.window.solver_controller.revision += 1
    pending.pop(0)()
    assert not game.capture and not game.mouse.clicks and game.warnings
    assert not game.window.gameplay_controller.active
    assert game.window.session.result is original and original.carried_mine_count is None
    assert game.window.gameplay_controller._decision is game.window.gameplay_controller._mine_count is None


def test_mouse_failure_invalidates_prior_analysis(app, game):
    def fail(**kwargs):
        raise RuntimeError('fake click failure')
    game.mouse.click = fail
    game.window.actions['play_next_step'].trigger()
    wait_for_gameplay(game.window)
    assert game.warnings and game.window.solver_controller.current_result is None
    assert game.window.session.selection.cell_result is None
    assert 'failed: RuntimeError: fake click failure' in game.window.session_log.text()
    assert 'Mouse execution: 1 /' in game.window.session_log.text()


def test_worker_failure_after_click_stops_and_clears_analysis(app, game, monkeypatch):
    original = game.window.pipeline.recognize_cells
    def recognize(image, result, grid):
        if game.mouse.clicks:
            raise RuntimeError('fake recognition failure')
        return original(image, result, grid)
    monkeypatch.setattr(game.window.pipeline, 'recognize_cells', recognize)
    game.window.actions['play_next_step'].trigger()
    wait_for_gameplay(game.window)
    assert len(game.mouse.clicks) == 1 and game.warnings
    assert game.window.solver_controller.current_result is None
    assert game.window.session.selection.cell_result is None


def test_cancellation_invalidates_scheduled_capture(game, monkeypatch):
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    game.window.gameplay_controller.start()
    game.window.gameplay_controller.cancel()
    pending.pop(0)()
    assert not game.capture and not game.mouse.clicks and game.warnings
    assert not game.window.gameplay_controller.active
    log = game.window.session_log.text()
    assert 'cancelled; actions: 0 completed, 0 skipped, 1 planned' in log
    assert 'Scheduled waiting: 1 /' in log and 'Screen capture: 0 /' in log
    assert game.mouse.moves == [((5, 6), {'duration': 0, '_pause': False})]


def test_configuration_hidden_and_disabled_during_gameplay(app, game, monkeypatch):
    window = game.window
    window.show()
    window.actions['configuration'].trigger()
    monkeypatch.setattr(window.gameplay_controller, '_schedule', lambda *args: None)
    window.gameplay_controller.start()
    try:
        assert window.gameplay_controller.active
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        assert not window.configuration_dialog.isEnabled()
        assert not window.actions['configuration'].isEnabled()
    finally:
        window.gameplay_controller._finish(None)
    assert window.isVisible() and window.configuration_dialog.isVisible()
    assert window.configuration_dialog.isEnabled() and window.actions['configuration'].isEnabled()


def test_cancellation_after_executor_finishes_during_final_refresh(app, game, monkeypatch):
    controller = game.window.gameplay_controller
    schedule = controller._schedule
    pending = []
    def defer_final_refresh(fn, delay=0):
        if fn == controller._refresh:
            pending.append(fn)
        else:
            schedule(fn, delay)
    monkeypatch.setattr(controller, '_schedule', defer_final_refresh)
    controller.start()
    wait_until(lambda: pending or not controller.active, 'final refresh to be scheduled')
    assert pending and controller.active and controller.executor.report.finished
    assert len(controller.executor.report.completed) == 1
    controller.cancel()
    log = game.window.session_log.text()
    assert 'cancelled; actions: 1 completed, 0 skipped, 1 planned' in log
    assert 'failed: Gameplay cancelled' not in log
    assert 'stage durations may overlap; screen capture includes final recapture' in log
    assert not controller.active and len(game.capture) == 0


def test_gameplay_readiness_automatically_validates_primary_mapping(app, game, monkeypatch):
    import sys
    from recognition_lab.capture.coordinate_verification import DisplayConfiguration, ScreenInfo
    window = game.window
    display = DisplayConfiguration(1, (ScreenInfo(1, 'primary', (0, 0, 16, 12), 1.0),))
    monkeypatch.setattr(window, '_display_configuration', lambda: display)
    monkeypatch.setitem(sys.modules, 'pyautogui', SimpleNamespace(size=lambda: (16, 12)))
    # Restore the actual validator in place of the fixture's mapping stub.
    monkeypatch.setattr(window, 'verified_primary_mapping', ui.MainWindow.verified_primary_mapping.__get__(window))
    window.update_action_states()
    assert window.actions['play_next_step'].isEnabled()
    mapping = window.verified_primary_mapping()
    assert (mapping.width, mapping.height, mapping.coordinates_verified) == (16, 12, True)
    monkeypatch.setitem(sys.modules, 'pyautogui', SimpleNamespace(size=lambda: (32, 24)))
    window.update_action_states()
    assert not window.actions['play_next_step'].isEnabled()
    assert 'dimensions differ' in window.actions['play_next_step'].toolTip()


def test_mouse_position_is_read_only_diagnostic(app, game, monkeypatch):
    import sys
    from PySide6 import QtGui
    window = game.window
    monkeypatch.setitem(sys.modules, 'pyautogui', SimpleNamespace(position=lambda: SimpleNamespace(x=4, y=5)))
    monkeypatch.setattr(QtGui, 'QCursor', SimpleNamespace(pos=lambda: SimpleNamespace(x=lambda: 2, y=lambda: 3)))
    messages = []
    monkeypatch.setattr(ui.QMessageBox, 'information', lambda *args: messages.append(args))
    window.mouse_position()
    assert messages[0][1:] == ('Mouse position', 'Qt: 2, 3\nMouse: 4, 5')
    assert not hasattr(window, 'coordinate_verification')
    assert not hasattr(window, '_coordinate_timer')


def test_batch_has_one_delayed_capture_recognition_and_analysis(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller as gameplay
    window = game.window
    recognition_calls, analysis_calls, delays = [], [], []
    recognize, analyze = window.pipeline.recognize_cells, gameplay._analyze_request
    def record_recognition(*args, **kwargs):
        recognition_calls.append(True)
        return recognize(*args, **kwargs)
    def record_analysis(request):
        analysis_calls.append(True)
        return analyze(request)
    monkeypatch.setattr(window.pipeline, 'recognize_cells', record_recognition)
    monkeypatch.setattr(gameplay, '_analyze_request', record_analysis)
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: (delays.append(delay), callback()))
    window.show()
    window.layer_widgets['boundaries'].setChecked(False)
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.capture) == len(recognition_calls) == len(analysis_calls) == 1
    assert delays.count(250) == 1 and delays.count(100) == 1 and set(delays) <= {0, 100, 250}
    assert window.isVisible() and not window.layer_widgets['boundaries'].isChecked()
    assert window.session.selection.selected_cell == (1, 2)


def test_cancellation_during_batch_stops_remaining_clicks(app, game):
    from threading import Event
    window = game.window
    set_analysis(window, safe=((0, 1), (0, 2)))
    entered, release = Event(), Event()
    original = game.mouse.click
    def blocked_click(**kwargs):
        original(**kwargs)
        entered.set()
        # Wake the GUI loop while the worker is still blocked at the gate.
        QCoreApplication.postEvent(window, QEvent(QEvent.Type.User))
        assert release.wait(5)
    game.mouse.click = blocked_click
    window.gameplay_controller.start()
    try:
        wait_until(entered.is_set, 'mouse worker to reach its gate')
        window.gameplay_controller.cancel()
    finally:
        release.set()
    if window.operations.active:
        from tests.support.operations import deliver
        deliver(app, window.operations)
    assert len(game.mouse.clicks) == 1 and not game.capture
    assert not window.gameplay_controller.active
    assert 'cancelled; actions: 1 completed, 0 skipped, 2 planned' in window.session_log.text()


def test_final_capture_failure_restores_window_and_invalidates(app, game, monkeypatch):
    window = game.window
    window.show()
    def fail(*args):
        raise RuntimeError('fake capture failure')
    monkeypatch.setattr(ui, 'capture_frame', fail)
    original = window.session.result
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert len(game.mouse.clicks) == 1 and game.warnings and window.isVisible()
    assert window.session.result is original and original.carried_mine_count is None
    assert window.gameplay_controller._mine_count is window.gameplay_controller.result is None
    assert window.session.selection.cell_result is None
    assert window.solver_controller.current_result is None
    assert game.mouse.moves == [((5, 6), {'duration': 0, '_pause': False})]


def test_cursor_and_focus_restored_after_capture(app, game, monkeypatch):
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: None)
    window = game.window
    window.show()
    events = []
    def position():
        events.append(('position', window.isVisible()))
        return (5, 6)
    def capture(*args):
        events.append(('capture', window.isVisible()))
        return Frame(game.pixels.copy(), window.session.frame.mapping, 'mock', window.session.frame.capture)
    def move(*args, **kwargs):
        game.mouse.target = args
        events.append(('move', args, kwargs))
    monkeypatch.setattr(game.mouse, 'position', position)
    monkeypatch.setattr(game.mouse, 'moveTo', move)
    monkeypatch.setattr(ui, 'capture_frame', capture)
    monkeypatch.setattr(window, 'raise_', lambda: events.append(('raise', window.isVisible())))
    monkeypatch.setattr(window, 'activateWindow', lambda: events.append(('activate', window.isVisible())))
    window.gameplay_controller.start()
    wait_for_gameplay(window)
    assert events == [('position', True), ('move', (8.0, 4.0), {'duration': 0}), ('capture', False), ('raise', True), ('activate', True),
                      ('move', (5, 6), {'duration': 0, '_pause': False})]
    assert window.solver_controller.current_result is not None


def test_cursor_restore_failure_does_not_invalidate_success(app, game, monkeypatch):
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: None)
    window = game.window
    original_move = game.mouse.moveTo
    def fail(*args, **kwargs):
        if kwargs.get('_pause') is False:
            raise RuntimeError('fake fail-safe')
        original_move(*args, **kwargs)
    monkeypatch.setattr(game.mouse, 'moveTo', fail)
    window.gameplay_controller.start()
    wait_for_gameplay(window)
    assert window.solver_controller.current_result is not None
    assert window.session.selection.cell_result is not None and not game.warnings
    assert 'Cursor restoration failed: RuntimeError: fake fail-safe' in window.session_log.text()
    assert 'gameplay | completed;' in window.session_log.text()


def test_capture_delay_is_configurable_without_invalidating_analysis(app, game, monkeypatch):
    window = game.window
    delay = window.solver_dashboard.capture_delay
    assert (delay.minimum(), delay.maximum(), delay.value()) == (0, 10000, 100)
    current = window.solver_controller.current_result
    revision = window.solver_controller.revision
    delay.setValue(735)
    assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    delays = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda ms, callback: (delays.append(ms), callback()))
    window.actions['play_next_step'].trigger()
    wait_for_gameplay(window)
    assert delays.count(735) == 1 and len(game.capture) == 1


def test_manual_refresh_without_solver_result_or_cell_recognition(app, game, monkeypatch):
    game.window.preferences_controller.values['auto_run_recognition'] = True
    automatic_requests = []
    monkeypatch.setattr(game.window, '_schedule_acquired_recognition', automatic_requests.append)
    from recognition_lab.app import gameplay_controller as gameplay
    window = game.window
    window.show()
    app.processEvents()
    window.canvas.set_transform(ViewportTransform(2, 8, -3))
    window.layer_widgets['boundaries'].setChecked(False)
    selection = window.session.selection
    selection.clear_cell_result(selection.geometry_id())
    window.solver_controller._results.clear()
    window.refresh_selection()
    assert not window.actions['play_next_step'].isEnabled()
    assert window.actions['recapture_analyze'].isEnabled()
    assert selection.cell_result is None
    calls, delays = [], []
    recognize, analyze = window.pipeline.recognize_cells, gameplay._analyze_request
    def record_recognition(*args, **kwargs):
        calls.append('recognition')
        return recognize(*args, **kwargs)
    def record_analysis(request):
        calls.append('analysis')
        return analyze(request)
    monkeypatch.setattr(window.pipeline, 'recognize_cells', record_recognition)
    monkeypatch.setattr(gameplay, '_analyze_request', record_analysis)
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda ms, callback: (delays.append(ms), callback()))
    window.solver_dashboard.capture_delay.setValue(0)
    before_size = (window.canvas.width(), window.canvas.height())
    before_center = window.canvas.transform.to_image(before_size[0] / 2, before_size[1] / 2)
    assert window.canvas.image_size == (16, 12)
    window.actions['recapture_analyze'].trigger()
    wait_for_gameplay(window)
    assert not game.mouse.clicks and len(game.capture) == 1
    assert calls == ['recognition', 'analysis'] and 0 in delays
    assert selection.cell_result is not None and window.solver_controller.current_result is not None
    assert window.session.result.carried_geometry and window.isVisible()
    after_size = (window.canvas.width(), window.canvas.height())
    assert after_size == before_size
    assert window.canvas.transform == ViewportTransform(2, 8, -3)
    assert window.canvas.transform.to_image(after_size[0] / 2, after_size[1] / 2) == before_center
    assert window.canvas.image_size == (16, 12)
    assert not window.layer_widgets['boundaries'].isChecked()
    assert game.mouse.moves == [((5, 6), {'duration': 0, '_pause': False})]
    assert not automatic_requests


def test_manual_refresh_prerequisites_and_cancellation(app, game, monkeypatch):
    window = game.window
    window.pipeline.cell = None
    window.update_action_states()
    assert not window.actions['recapture_analyze'].isEnabled()
    window.pipeline.cell = object()
    window.update_action_states()
    assert window.actions['recapture_analyze'].isEnabled()
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, fn: pending.append((delay, fn)))
    window.solver_dashboard.capture_delay.setValue(10000)
    window.actions['recapture_analyze'].trigger()
    assert pending[0][0] == 10000 and window.gameplay_controller.active
    assert not window.actions['recapture_analyze'].isEnabled()
    window.gameplay_controller.cancel()
    pending[0][1]()
    assert not game.capture and not game.mouse.clicks and not window.gameplay_controller.active
    assert game.mouse.moves == [((5, 6), {'duration': 0, '_pause': False})]


def test_mouse_hold_setting_is_captured_without_invalidating_analysis(game, monkeypatch):
    window = game.window
    hold = window.solver_dashboard.mouse_hold
    assert (hold.minimum(), hold.maximum(), hold.value()) == (0, 1000, 20)
    current, revision = window.solver_controller.current_result, window.solver_controller.revision
    hold.setValue(37)
    assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    pending = hold_single_shots(monkeypatch, gameplay_controller.QTimer)
    controller = window.gameplay_controller
    window.actions['play_next_step'].trigger()
    try:
        assert controller.active and len(pending) == 1
        assert (controller.executor.hold_ms, controller.executor.pre_click_ms) == (37, 0)
        assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    finally:
        controller.cancel()


def test_pre_click_setting_is_captured_without_invalidating_analysis(game, monkeypatch):
    window = game.window
    delay = window.solver_dashboard.pre_click_delay
    assert (delay.minimum(), delay.maximum(), delay.value()) == (0, 1000, 0)
    current, revision = window.solver_controller.current_result, window.solver_controller.revision
    delay.setValue(43)
    assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    pending = hold_single_shots(monkeypatch, gameplay_controller.QTimer)
    controller = window.gameplay_controller
    window.actions['play_next_step'].trigger()
    try:
        assert controller.active and len(pending) == 1
        assert (controller.executor.hold_ms, controller.executor.pre_click_ms) == (20, 43)
        assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    finally:
        controller.cancel()


def test_initial_delay_is_configurable_and_cancelable_before_batch(app, game, monkeypatch):
    window = game.window
    window.show()
    delay = window.solver_dashboard.initial_delay
    assert (delay.minimum(), delay.maximum(), delay.value()) == (0, 10000, 250)
    current, revision = window.solver_controller.current_result, window.solver_controller.revision
    delay.setValue(4321)
    assert window.solver_controller.current_result is current and window.solver_controller.revision == revision
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda ms, callback: pending.append((ms, callback, window.isVisible())))
    window.gameplay_controller.start()
    assert len(pending) == 1 and pending[0][0] == 4321 and pending[0][2] is False
    assert window.gameplay_controller.active and not game.mouse.clicks and not game.capture
    window.gameplay_controller.cancel()
    pending[0][1]()
    assert window.isVisible() and not window.gameplay_controller.active
    assert not game.mouse.clicks and not game.capture
    assert 'cancelled; actions: 0 completed' in window.session_log.text()


def test_initial_delay_runs_once_for_multiple_clicks(app, game, monkeypatch):
    window = game.window
    set_analysis(window, safe=((0, 1), (0, 2)))
    window.solver_dashboard.initial_delay.setValue(1234)
    delays = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda ms, callback: (delays.append(ms), callback()))
    window.gameplay_controller.start()
    wait_for_gameplay(window)
    assert delays.count(1234) == 1 and len(game.mouse.clicks) == 2 and len(game.capture) == 1


def test_macos_activation_confirms_before_initial_delay_and_batch(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller as gameplay
    events, pending = [], []
    class Activation:
        def __init__(self, frame, grid, executor):
            events.append(('identify', game.window.isVisible()))
            self.checks = 0
        def start(self): events.append('activate')
        def confirmed(self):
            self.checks += 1
            events.append('confirm')
            return self.checks >= 2
    monkeypatch.setattr(gameplay, '_requires_game_activation', lambda: True)
    monkeypatch.setattr(gameplay, 'MacGameActivation', Activation)
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append((delay, callback)))
    window = game.window
    window.show()
    window.solver_dashboard.initial_delay.setValue(321)
    window.gameplay_controller.start()
    first_delay, first_callback = pending.pop(0)
    assert first_delay == 0
    first_callback()
    assert events == [('identify', False), 'activate', 'confirm']
    delay, callback = pending.pop(0)
    assert delay == 50 and not game.mouse.clicks
    callback()
    delay, callback = pending.pop(0)
    assert delay == 321 and not game.mouse.clicks
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: callback())
    callback()
    wait_for_gameplay(window)
    assert events.count('confirm') == 3
    assert len(game.mouse.clicks) == len(game.capture) == 1 and not game.warnings


def test_macos_activation_timeout_aborts_without_click_or_capture(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller as gameplay
    pending = []
    class Activation:
        def __init__(self, *args): pass
        def start(self): pass
        def confirmed(self): return False
    monkeypatch.setattr(gameplay, '_requires_game_activation', lambda: True)
    monkeypatch.setattr(gameplay, 'MacGameActivation', Activation)
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append((delay, callback)))
    game.window.show()
    game.window.gameplay_controller.start()
    delays = []
    while pending:
        delay, callback = pending.pop(0)
        delays.append(delay)
        callback()
    assert delays == [0] + [50] * 19
    assert not game.mouse.clicks and not game.capture and game.window.isVisible()
    assert not game.window.gameplay_controller.active
    assert 'did not become frontmost' in game.warnings[-1][2]


def test_macos_activation_can_be_cancelled_while_waiting(app, game, monkeypatch):
    from recognition_lab.app import gameplay_controller as gameplay
    pending = []
    class Activation:
        def __init__(self, *args): pass
        def start(self): pass
        def confirmed(self): return False
    monkeypatch.setattr(gameplay, '_requires_game_activation', lambda: True)
    monkeypatch.setattr(gameplay, 'MacGameActivation', Activation)
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append((delay, callback)))
    game.window.gameplay_controller.start()
    pending.pop(0)[1]()
    assert pending[0][0] == 50
    game.window.gameplay_controller.cancel()
    pending.pop(0)[1]()
    assert not game.mouse.clicks and not game.capture and not game.window.gameplay_controller.active


def test_auto_flag_toggle_updates_preview_and_executed_batch(app, game):
    from dataclasses import replace
    from recognition_lab.gameplay_execution import Action
    window = game.window
    selection = window.session.selection
    game.states[0][1] = 'flag'
    game.states[1][1] = 'flag'
    game.initial.board.visible_predictions = board(game.states).visible_predictions
    result = window.solver_controller.current_result
    analysis = replace(result.analysis, safe=((0, 1),), mines=((0, 2),))
    window.solver_controller._results[selection.geometry_id()] = replace(result, analysis=analysis)
    window.refresh_selection()
    checkbox = window.solver_dashboard.auto_flag
    fields = window.solver_dashboard.fields
    assert checkbox.isChecked()
    assert fields['next_step'].text(1) == '2 unflag · 1 flag · 1 reveal'
    revision, retained = window.solver_controller.revision, window.solver_controller.current_result
    checkbox.setChecked(False)
    assert fields['next_step'].text(1) == '1 unflag · 0 flag · 1 reveal'
    assert '1 unflag, 0 flag, 1 reveal' in window.actions['play_next_step'].toolTip()
    assert window.solver_controller.current_result is retained and window.solver_controller.revision == revision
    def click(**kwargs):
        game.mouse.clicks.append(kwargs)
        if kwargs['button'] == 'right':
            game.states[0][1] = 'hidden'
        else:
            game.states[0][1] = 'revealed_empty'
    game.mouse.click = click
    window.gameplay_controller.start()
    assert window.gameplay_controller.executor.actions == (Action('unflag', (0, 1)), Action('reveal', (0, 1)))
    wait_for_gameplay(window)
    assert [click['button'] for click in game.mouse.clicks] == ['right', 'left']
    assert len(game.capture) == 1 and not game.warnings


def test_auto_flag_toggle_updates_readiness_for_mines_only(game):
    from dataclasses import replace
    window = game.window
    selection = window.session.selection
    result = window.solver_controller.current_result
    analysis = replace(result.analysis, safe=(), mines=((0, 1),), unresolved=())
    window.solver_controller._results[selection.geometry_id()] = replace(result, analysis=analysis)
    window.refresh_selection()
    assert window.actions['play_next_step'].isEnabled()
    window.solver_dashboard.auto_flag.setChecked(False)
    assert not window.actions['play_next_step'].isEnabled()
    assert 'executable actions' in window.actions['play_next_step'].toolTip()
    assert 'executable actions' in window.solver_dashboard.fields['readiness'].text(1)
    assert window.solver_controller.current_result is not None


def test_auto_flag_change_during_pending_batch_invalidates_plan(game, monkeypatch):
    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    game.window.gameplay_controller.start()
    game.window.solver_dashboard.auto_flag.setChecked(False)
    pending.pop(0)()
    assert not game.mouse.clicks and not game.capture and game.warnings
    assert 'obsolete' in game.warnings[-1][2]


def test_queued_gameplay_rechecks_new_counter(game, monkeypatch):
    from recognition_lab.recognition.results import Detection
    from tests.support.numeric import numeric_value

    pending = []
    monkeypatch.setattr(gameplay_controller.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    window = game.window
    # A fresh recognition result with an associated counter, initially unread.
    prediction = board(game.states)
    result = grids_result(prediction)
    result.detections.extend([Detection('game_region', .9, (0, 0, 16, 12)),
                              Detection('mine_counter', .9, (0, 0, 2, 2))])
    window.recognition_controller.accept_result(result)
    selection = window.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    image = window.session.frame.image
    publish(selection, recognition(image, result, result.grids[0], prediction))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    set_analysis(window, safe=((0, 1),))
    window.gameplay_controller.start()
    value = numeric_value(image, result, 3, '1')
    value.publish(window.session.frame)
    selection.set_numeric_result(3, value)
    pending.pop(0)()
    assert not game.capture and not game.mouse.clicks
    assert not window.gameplay_controller.active
