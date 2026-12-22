from types import SimpleNamespace

import numpy as np
import pytest

from recognition_lab.gameplay import GameplayPlan
from recognition_lab.gameplay_execution import Action, GameplayExecutor, VerifiedPrimaryMapping
from recognition_lab.recognition.results import DesktopMapping


class FakeBoard:
    rows = 1
    columns = 4
    extraction_valid = np.ones((1, 4), dtype=bool)
    source_rectangles = np.array([[[0, 0, 20, 20], [20, 0, 40, 20],
                                   [40, 0, 60, 20], [60, 0, 80, 20]]], dtype=float)


class FakeDesktop:
    def __init__(self):
        self.clicks = []
        self.PAUSE = .1
        self.FAILSAFE = True
        self.after = None
        self.position = None

    def moveTo(self, x, y, **kwargs):
        self.position = (x, y)

    def click(self, **kwargs):
        assert self.PAUSE == 0 and self.FAILSAFE
        self.clicks.append(dict(kwargs, x=self.position[0], y=self.position[1]))
        if self.after:
            self.after()


def executor(plan, desktop, *, board=None, mapping=None, primary=None):
    return GameplayExecutor(plan, board or FakeBoard(), mapping or DesktopMapping(10, 20, 40, 10, 80, 20),
                            primary or VerifiedPrimaryMapping(100, 100, True), mouse=desktop)


def test_order_deduplication_and_fractional_mapping():
    desktop = FakeDesktop()
    value = executor(GameplayPlan(((0, 0), (0, 2), (0, 2)), ((0, 1), (0, 1)),
                                  ((0, 2), (0, 3), (0, 3))), desktop)
    assert value.actions == (Action('unflag', (0, 2)), Action('reveal', (0, 2)),
                             Action('reveal', (0, 3)), Action('flag', (0, 1)), Action('unflag', (0, 0)))
    report = value.execute()
    assert [(c['x'], c['y'], c['button']) for c in desktop.clicks] == [
        (35, 25, 'right'), (35, 25, 'left'), (45, 25, 'left'), (25, 25, 'right'), (15, 25, 'right')]
    assert report.completed == value.actions and not report.error and report.may_have_changed
    assert tuple(entry.action for entry in report.actions) == value.actions
    assert [entry.index for entry in report.actions] == list(range(5))
    first = report.actions[0]
    assert first.source_position == (50, 10)
    assert first.planned_desktop == first.dispatched_desktop == (35, 25)
    assert first.began and first.status == 'completed' and first.may_have_changed
    assert desktop.PAUSE == .1 and desktop.FAILSAFE


def test_failure_and_cancellation_stop_batch_and_restore_pause():
    desktop = FakeDesktop()
    value = executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop)
    desktop.after = value.cancel
    report = value.execute()
    assert report.cancelled and len(report.completed) == len(desktop.clicks) == 1
    assert desktop.PAUSE == .1
    desktop = FakeDesktop()
    value = executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop)
    def fail():
        raise RuntimeError('mouse failed')
    desktop.after = fail
    report = value.execute()
    assert report.failed == Action('reveal', (0, 0)) and 'mouse failed' in report.error
    assert report.may_have_changed and not report.completed and len(desktop.clicks) == 1
    failed, remaining = report.actions
    assert failed.began and failed.status == 'failed' and failed.may_have_changed
    assert failed.error == report.error and failed.dispatched_desktop == (15, 25)
    assert not remaining.began and remaining.status == 'not_attempted'
    assert not remaining.may_have_changed and remaining.dispatched_desktop is None
    assert report.skipped == ()
    assert desktop.PAUSE == .1


def test_cancel_before_batch():
    desktop = FakeDesktop()
    value = executor(GameplayPlan((), (), ((0, 0),)), desktop)
    value.cancel()
    assert value.execute().cancelled and not desktop.clicks


@pytest.mark.parametrize('primary,mapping', [
    (VerifiedPrimaryMapping(100, 100, False), DesktopMapping(10, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(-1, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(80, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(10, 20, 0, 10, 80, 20)),
])
def test_unsupported_mapping_rejected_before_execution(primary, mapping):
    desktop = FakeDesktop()
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, primary=primary, mapping=mapping)
    assert not desktop.clicks


def test_invalid_geometry_and_extraction_are_rejected():
    desktop = FakeDesktop()
    b = SimpleNamespace(rows=1, columns=1, extraction_valid=np.array([[False]]),
                        source_rectangles=np.array([[[0, 0, 20, 20]]]))
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, board=b)
    b.extraction_valid[0, 0] = True
    b.source_rectangles[0, 0] = [0, 0, 81, 20]
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, board=b)


def test_hold_uses_down_wait_up_for_both_buttons(monkeypatch):
    from recognition_lab import gameplay_execution
    events = []
    class Mouse:
        PAUSE = .2
        FAILSAFE = True
        def moveTo(self, x, y, **kwargs): pass
        def mouseDown(self, **kwargs):
            assert self.PAUSE == 0 and self.FAILSAFE
            events.append(('down', kwargs['button']))
        def mouseUp(self, **kwargs):
            assert self.PAUSE == 0 and self.FAILSAFE
            events.append(('up', kwargs['button']))
        def click(self, **kwargs):
            pytest.fail('hold must not use click')
    mouse = Mouse()
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: events.append(('sleep', seconds)))
    value = GameplayExecutor(GameplayPlan((), ((0, 1),), ((0, 0),)), FakeBoard(),
                             DesktopMapping(10, 20, 40, 10, 80, 20),
                             VerifiedPrimaryMapping(100, 100, True), mouse=mouse, hold_ms=35)
    assert len(value.execute().completed) == 2
    assert events == [('down', 'left'), ('sleep', .035), ('up', 'left'),
                      ('down', 'right'), ('sleep', .035), ('up', 'right')]
    assert mouse.PAUSE == .2 and mouse.FAILSAFE


def test_zero_hold_uses_click_without_sleep(monkeypatch):
    from recognition_lab import gameplay_execution
    desktop = FakeDesktop()
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: pytest.fail('unexpected sleep'))
    value = executor(GameplayPlan((), (), ((0, 0),)), desktop)
    assert len(value.execute().completed) == len(desktop.clicks) == 1


@pytest.mark.parametrize('failure', ['sleep', 'down', 'cancel'])
def test_hold_releases_button_on_failure_or_cancellation(monkeypatch, failure):
    from recognition_lab import gameplay_execution
    events = []
    class Mouse:
        def moveTo(self, x, y, **kwargs): pass
        def mouseDown(self, **kwargs):
            events.append('down')
            if failure == 'down':
                raise RuntimeError('down failed')
        def mouseUp(self, **kwargs):
            events.append('up')
    value = GameplayExecutor(GameplayPlan((), (), ((0, 0), (0, 1))), FakeBoard(),
                             DesktopMapping(10, 20, 40, 10, 80, 20),
                             VerifiedPrimaryMapping(100, 100, True), mouse=Mouse(), hold_ms=20)
    def wait(seconds):
        events.append('sleep')
        if failure == 'sleep':
            raise RuntimeError('wait failed')
        if failure == 'cancel':
            value.cancel()
    monkeypatch.setattr(gameplay_execution, 'sleep', wait)
    report = value.execute()
    assert events == (['down', 'up'] if failure == 'down' else ['down', 'sleep', 'up'])
    if failure == 'cancel':
        assert report.cancelled and len(report.completed) == 1
    else:
        assert report.failed == Action('reveal', (0, 0)) and not report.completed


def test_failsafe_during_hold_releases_without_cursor_motion(monkeypatch):
    from recognition_lab import gameplay_execution
    events = []
    class FailSafeException(Exception):
        pass
    platform = SimpleNamespace(__name__='pyautogui._pyautogui_x11',
                               X=SimpleNamespace(ButtonRelease=5),
                               BUTTON_NAME_MAPPING={'left': 1, 'right': 3},
                               _display=SimpleNamespace(sync=lambda: events.append('sync')),
                               fake_input=lambda display, kind, button: events.append(('release', kind, button)))
    class Mouse:
        __name__ = 'pyautogui'
        FAILSAFE = True
        PAUSE = .1
        platformModule = platform
        def moveTo(self, x, y, **kwargs): pass
        def mouseDown(self, **kwargs):
            assert self.FAILSAFE
            events.append(('down', kwargs['button']))
        def mouseUp(self, **kwargs):
            assert self.FAILSAFE and kwargs == {'button': 'left', '_pause': False}
            events.append('failsafe')
            raise FailSafeException('corner')
        def click(self, **kwargs):
            pytest.fail('no further clicks allowed')
    mouse = Mouse()
    mouse.FailSafeException = FailSafeException
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda _: events.append('hold'))
    value = GameplayExecutor(GameplayPlan((), (), ((0, 0), (0, 1))), FakeBoard(),
                             DesktopMapping(10, 20, 40, 10, 80, 20),
                             VerifiedPrimaryMapping(100, 100, True), mouse=mouse, hold_ms=20)
    report = value.execute()
    assert events == [('down', 'left'), 'hold', 'failsafe', ('release', 5, 1), 'sync']
    assert report.failed == Action('reveal', (0, 0)) and 'FailSafeException' in report.error
    assert not report.completed and mouse.FAILSAFE and mouse.PAUSE == .1


def test_pre_click_move_wait_hold_order_and_zero_delay(monkeypatch):
    from recognition_lab import gameplay_execution
    events = []
    class Mouse:
        def moveTo(self, x, y, **kwargs): events.append(('move', x, y, kwargs))
        def mouseDown(self, **kwargs): events.append(('down', kwargs))
        def mouseUp(self, **kwargs): events.append(('up', kwargs))
        def click(self, **kwargs): events.append(('click', kwargs))
    monkeypatch.setattr(gameplay_execution, 'sleep', lambda seconds: events.append(('sleep', seconds)))
    mapping = DesktopMapping(10, 20, 40, 10, 80, 20)
    primary = VerifiedPrimaryMapping(100, 100, True)
    value = GameplayExecutor(GameplayPlan((), ((0, 1),), ((0, 0),)), FakeBoard(), mapping, primary,
                             mouse=Mouse(), hold_ms=20, pre_click_ms=30)
    assert len(value.execute().completed) == 2
    assert events == [('move', 15, 25, {'duration': 0}), ('sleep', .03), ('down', {'button': 'left'}),
                      ('sleep', .02), ('up', {'button': 'left'}),
                      ('move', 25, 25, {'duration': 0}), ('sleep', .03), ('down', {'button': 'right'}),
                      ('sleep', .02), ('up', {'button': 'right'})]
    events.clear()
    value = GameplayExecutor(GameplayPlan((), (), ((0, 0),)), FakeBoard(), mapping, primary,
                             mouse=Mouse(), hold_ms=0, pre_click_ms=0)
    assert len(value.execute().completed) == 1
    assert events == [('move', 15, 25, {'duration': 0}), ('click', {'button': 'left'})]


def test_cancel_during_pre_click_wait_does_not_press(monkeypatch):
    from recognition_lab import gameplay_execution
    events = []
    class Mouse:
        def moveTo(self, x, y, **kwargs): events.append('move')
        def mouseDown(self, **kwargs): events.append('down')
        def mouseUp(self, **kwargs): events.append('up')
    value = GameplayExecutor(GameplayPlan((), (), ((0, 0), (0, 1))), FakeBoard(),
                             DesktopMapping(10, 20, 40, 10, 80, 20),
                             VerifiedPrimaryMapping(100, 100, True), mouse=Mouse(), hold_ms=20, pre_click_ms=10)
    def wait(seconds):
        events.append(('wait', seconds))
        value.cancel()
    monkeypatch.setattr(gameplay_execution, 'sleep', wait)
    report = value.execute()
    assert events == ['move', ('wait', .01)]
    assert report.cancelled and not report.completed and not report.may_have_changed

    cancelled, remaining = report.actions
    assert cancelled.began and cancelled.status == 'cancelled'
    assert cancelled.dispatched_desktop == (15, 25) and not cancelled.may_have_changed
    assert not remaining.began and remaining.status == 'not_attempted'
