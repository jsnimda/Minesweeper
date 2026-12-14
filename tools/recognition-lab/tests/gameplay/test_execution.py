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

    def click(self, **kwargs):
        assert self.PAUSE == 0 and self.FAILSAFE
        self.clicks.append(kwargs)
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
