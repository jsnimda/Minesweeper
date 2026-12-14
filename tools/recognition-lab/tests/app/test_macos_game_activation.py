from types import SimpleNamespace

import pytest

from recognition_lab.app.macos_game_activation import MacGameActivation
from recognition_lab.recognition.results import DesktopMapping


def setup_activation(monkeypatch, *, modern=True):
    monkeypatch.setattr('recognition_lab.app.macos_game_activation.os.getpid', lambda: 1)
    rows = []
    quartz = SimpleNamespace(kCGWindowListOptionOnScreenOnly=1, kCGWindowListExcludeDesktopElements=2,
                             kCGNullWindowID=0, kCGWindowLayer='layer', kCGWindowAlpha='alpha',
                             kCGWindowOwnerPID='pid', kCGWindowBounds='bounds', kCGWindowNumber='number',
                             CGWindowListCopyWindowInfo=lambda flags, relative: list(rows))
    events = []
    target = SimpleNamespace(processIdentifier=lambda: 42,
                             activateWithOptions_=lambda options: events.append(('legacy', options)) or True)
    if modern:
        target.activateFromApplication_options_ = lambda source, options: events.append(('modern', source, options)) or True
    local = SimpleNamespace()
    if modern:
        local.yieldActivationToApplication_ = lambda app: events.append(('yield', app))
    current = object()
    front = [SimpleNamespace(processIdentifier=lambda: 42)]
    appkit = SimpleNamespace(NSApplicationActivateIgnoringOtherApps=2,
                             NSApplication=SimpleNamespace(sharedApplication=lambda: local),
                             NSRunningApplication=SimpleNamespace(currentApplication=lambda: current,
                                 runningApplicationWithProcessIdentifier_=lambda pid: target if pid == 42 else None),
                             NSWorkspace=SimpleNamespace(sharedWorkspace=lambda: SimpleNamespace(frontmostApplication=lambda: front[0])))
    def window(number, pid, bounds, layer=0):
        x, y, w, h = bounds
        return {'number': number, 'pid': pid, 'layer': layer, 'bounds': {'X': x, 'Y': y, 'Width': w, 'Height': h}}
    frame = SimpleNamespace(mapping=DesktopMapping(100, 50, 400, 300, 800, 600))
    grid = SimpleNamespace(accepted_geometry=([20, 200, 500], [40, 300, 400]))
    executor = SimpleNamespace(coordinates={1: (140, 100), 2: (200, 200)})
    activation = MacGameActivation(frame, grid, executor, quartz=quartz, appkit=appkit)
    return activation, rows, window, events, target, current, front


def test_identifies_window_from_fractional_board_and_uses_modern_activation(monkeypatch):
    activation, rows, window, events, target, current, front = setup_activation(monkeypatch)
    rows.extend([window(1, 1, (0, 0, 1000, 900)), window(2, 99, (900, 0, 100, 100)),
                 window(3, 42, (90, 60, 400, 300))])
    activation.start()
    assert events == [('yield', target), ('modern', current, 0)]
    assert activation.confirmed()
    front[0] = SimpleNamespace(processIdentifier=lambda: 99)
    assert not activation.confirmed()


def test_legacy_activation_and_displaced_window_are_checked(monkeypatch):
    activation, rows, window, events, *_ = setup_activation(monkeypatch, modern=False)
    rows.append(window(3, 42, (90, 60, 400, 300)))
    activation.start()
    assert events == [('legacy', 2)] and activation.confirmed()
    rows[0] = window(3, 42, (91, 60, 400, 300))
    with pytest.raises(ValueError, match='moved'):
        activation.confirmed()


def test_missing_or_obscured_board_is_rejected(monkeypatch):
    activation, rows, window, *_ = setup_activation(monkeypatch)
    with pytest.raises(ValueError, match='No visible game window'):
        activation.start()
    rows.extend([window(5, 55, (110, 75, 30, 30)), window(3, 42, (90, 60, 400, 300))])
    with pytest.raises(ValueError, match='obscures'):
        activation.start()
