from contextlib import nullcontext
from threading import get_ident

import mss
import numpy as np
import pytest

from recognition_lab.app import main_window as ui


@pytest.fixture
def desktop(app, isolate_window_project_root, monkeypatch):
    geometry = app.primaryScreen().geometry()
    monitor = dict(left=geometry.x(), top=geometry.y(),
                   width=geometry.width(), height=geometry.height())
    instances = []
    owner = get_ident()

    class MSS:
        monitors = [monitor.copy(), monitor]

        def __init__(self):
            assert get_ident() == owner
            instances.append(self)
            self.rects = []
            self.closed = False
            self.fail = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def close(self):
            assert get_ident() == owner and not self.closed
            self.closed = True

        def grab(self, rect):
            assert get_ident() == owner and not self.closed
            self.rects.append(rect)
            if self.fail:
                raise RuntimeError('grab failed')
            return np.broadcast_to([10, 20, 30, 255], (rect['height'], rect['width'], 4)).astype(np.uint8)

    monkeypatch.setattr(mss, 'MSS', MSS)
    return monitor, instances


def test_confirm_cancel_restart_and_acquisition(app, desktop, monkeypatch):
    monitor, instances = desktop
    window = ui.MainWindow()
    assert not window.reuse_mss.isChecked()
    region = (5, 6, 20, 10)
    pending = []
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, callback: pending.append(callback))
    monkeypatch.setattr(ui, 'select_region', lambda *args: region)

    def manual(region_selected):
        window.capture(region_selected)
        pending.pop(0)()
        return window.session.frame

    first, second = manual(False), manual(True)
    acquisitions = [m for m in instances if m.rects]
    assert len(acquisitions) == 2 and all(m.closed for m in acquisitions)
    assert not first.capture.reuse_mss and not second.capture.reuse_mss
    assert second.size == (20, 10) and second.metadata.source_type == 'region capture'
    assert second.image[0, 0].tolist() == [30, 20, 10]
    assert second.mapping.origin_x == monitor['left'] + 5

    before = len(instances)
    window.show_configuration()
    window.reuse_mss.setChecked(True)
    window.configuration_dialog.reject()
    assert len(instances) == before and not window.reuse_mss.isChecked()

    window.show_configuration()
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    persistent = instances[-1]
    assert not persistent.closed and len(instances) == before + 1
    assert manual(False).capture.reuse_mss
    assert manual(True).capture.reuse_mss

    gameplay = window.gameplay_controller
    gameplay.frame = second  # Recapture a source previously taken with reuse disabled.
    gameplay.timings = type('Timing', (), {'measure': lambda self, key: nullcontext()})()
    refreshed = gameplay._capture()
    assert refreshed.capture.reuse_mss and refreshed.mapping == second.mapping
    assert len(persistent.rects) == 3

    window.reuse_mss.setChecked(False)
    window.configuration_dialog.close()
    assert window.reuse_mss.isChecked() and not persistent.closed

    window.app_settings.sync()
    window.close()
    window.close()
    assert persistent.closed

    restarted = ui.MainWindow()
    persistent = instances[-1]
    assert restarted.reuse_mss.isChecked() and not persistent.closed
    restarted.reuse_mss.setChecked(False)
    restarted.apply_mss_reuse.click()
    assert persistent.closed
    gameplay = restarted.gameplay_controller
    gameplay.frame = refreshed
    gameplay.timings = window.gameplay_controller.timings
    transient = gameplay._capture()
    assert transient.mapping == refreshed.mapping
    assert not transient.capture.reuse_mss and instances[-1].closed
    restarted.close()


@pytest.mark.parametrize('close_fails', [False, True])
def test_initialization_and_acquisition_failure(desktop, monkeypatch, close_fails):
    monitor, instances = desktop
    window = ui.MainWindow()
    constructor = mss.MSS

    def fail():
        raise RuntimeError('initialization failed')

    monkeypatch.setattr(mss, 'MSS', fail)
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    window.app_settings.sync()
    assert window._mss_instance is None
    window.close()

    window = ui.MainWindow()
    assert window.reuse_mss.isChecked() and window._mss_instance is None
    monkeypatch.setattr(mss, 'MSS', constructor)
    assert not window._acquire_screen('MSS', monitor, (0, 0, 2, 2), True).capture.reuse_mss
    window.reuse_mss.setChecked(False)
    window.apply_mss_reuse.click()
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    persistent = instances[-1]
    close_calls = []

    def close():
        close_calls.append(persistent)
        if close_fails:
            raise RuntimeError('close failed')
        persistent.closed = True

    monkeypatch.setattr(persistent, 'close', close)
    persistent.fail = True
    with pytest.raises(RuntimeError, match='grab failed'):
        window._acquire_screen('MSS', monitor, (0, 0, 2, 2), True)
    assert window._mss_instance is None and window.reuse_mss.isChecked()
    assert persistent.closed is not close_fails
    if close_fails:
        assert 'MSS reuse closure failed: close failed' in window.session_log.text()

    recovered = window._acquire_screen('MSS', monitor, (0, 0, 2, 2), True)
    assert not recovered.capture.reuse_mss and instances[-1].closed
    assert recovered.image[0, 0].tolist() == [30, 20, 10]
    window.reuse_mss.setChecked(False)
    window.apply_mss_reuse.click()
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    assert window._acquire_screen('MSS', monitor, (0, 0, 2, 2), True).capture.reuse_mss
    window.close()
    assert close_calls == [persistent]
