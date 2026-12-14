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
    def __init__(self, states):
        self.states = dict(enumerate(states))
        self.clicks = []
        self.matches = True
        self.after = None
        self.fail_click = False

    def cell_state(self, cell):
        return self.states[cell[1]]

    def click(self, *, x, y, button):
        self.clicks.append((x, y, button))
        if self.fail_click:
            raise RuntimeError('mouse failed')
        index = int((x - 10) // 10)
        state = self.states[index]
        self.states[index] = ('hidden' if state == 'flag' else 'flag') if button == 'right' else 'revealed'
        if self.after:
            self.after(index, button)


def executor(plan, desktop, *, board=None, mapping=None, primary=None):
    return GameplayExecutor(plan, board or FakeBoard(), mapping or DesktopMapping(10, 20, 40, 10, 80, 20),
                            primary or VerifiedPrimaryMapping(100, 100, True), mouse=desktop)


def run_all(value):
    while not value.report.finished:
        request = value.observation_request
        try:
            state = value.mouse.cell_state(request.action.cell)
        except Exception as exc:
            value.observe(request, compatible=False, error=str(exc))
        else:
            value.observe(request, state, compatible=value.mouse.matches)
    return value.report


def test_order_state_transitions_and_retina_coordinates():
    desktop = FakeDesktop(['flag', 'hidden', 'flag', 'hidden'])
    value = executor(GameplayPlan(((0, 0), (0, 2)), ((0, 1),), ((0, 2), (0, 3))), desktop)
    report = run_all(value)
    assert desktop.clicks == [(15, 25, 'right'), (35, 25, 'right'), (25, 25, 'right'),
                              (35, 25, 'left'), (45, 25, 'left')]
    assert [a.kind for a in report.completed] == ['unflag', 'unflag', 'flag', 'reveal', 'reveal']
    assert not report.skipped and not report.error and report.may_have_changed


def test_flood_revealed_cells_are_skipped():
    desktop = FakeDesktop(['hidden'] * 4)
    desktop.after = lambda index, button: desktop.states.update({1: 'revealed', 2: 'revealed'}) if index == 0 else None
    value = executor(GameplayPlan((), (), ((0, 0), (0, 1), (0, 2), (0, 3))), desktop)
    report = run_all(value)
    assert desktop.clicks == [(15, 25, 'left'), (45, 25, 'left')]
    assert report.skipped == (Action('reveal', (0, 1)), Action('reveal', (0, 2)))


@pytest.mark.parametrize('state', ['question_mark', 'revealed', 'unknown', 'flag'])
def test_unexpected_initial_reveal_state_aborts(state):
    desktop = FakeDesktop([state] * 4)
    report = run_all(executor(GameplayPlan((), (), ((0, 0),)), desktop))
    assert report.failed == Action('reveal', (0, 0)) and not desktop.clicks
    assert not report.may_have_changed


def test_bad_toggle_stops_before_later_clicks():
    desktop = FakeDesktop(['flag', 'hidden', 'hidden', 'hidden'])
    desktop.after = lambda index, button: desktop.states.update({0: 'question_mark'})
    report = run_all(executor(GameplayPlan(((0, 0),), ((0, 1),), ()), desktop))
    assert len(desktop.clicks) == 1 and report.failed == Action('unflag', (0, 0))
    assert report.may_have_changed and 'question_mark' in report.error


@pytest.mark.parametrize('state', ['flag', 'unknown', 'question_mark', 'terminal', 'other'])
def test_unexpected_state_after_flood_stops_execution(state):
    desktop = FakeDesktop(['hidden'] * 4)
    desktop.after = lambda index, button: desktop.states.update({1: state}) if index == 0 else None
    report = run_all(executor(GameplayPlan((), (), ((0, 0), (0, 1), (0, 2))), desktop))
    assert len(desktop.clicks) == 1
    assert report.failed == Action('reveal', (0, 1)) and not report.skipped


def test_observation_failure_stops_execution():
    desktop = FakeDesktop(['hidden'] * 4)
    def fail(cell):
        raise RuntimeError('capture failed')
    desktop.cell_state = fail
    report = run_all(executor(GameplayPlan((), (), ((0, 0),)), desktop))
    assert 'capture failed' in report.error and not desktop.clicks


def test_board_mismatch_and_backend_failure_stop_execution():
    desktop = FakeDesktop(['hidden'] * 4)
    desktop.matches = False
    report = run_all(executor(GameplayPlan((), (), ((0, 0),)), desktop))
    assert not desktop.clicks and 'does not match' in report.error
    desktop.matches = True
    desktop.fail_click = True
    report = run_all(executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop))
    assert len(desktop.clicks) == 1 and report.may_have_changed and 'mouse failed' in report.error


def test_cancellation_between_steps():
    desktop = FakeDesktop(['hidden'] * 4)
    value = executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop)
    request = value.observation_request
    assert not value.observe(request, 'hidden', compatible=True).finished
    after = value.observation_request
    assert value.cancel().cancelled
    with pytest.raises(ValueError, match='Obsolete'):
        value.observe(after, 'revealed', compatible=True)
    assert len(desktop.clicks) == 1


@pytest.mark.parametrize('primary,mapping', [
    (VerifiedPrimaryMapping(100, 100, False), DesktopMapping(10, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(-1, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(80, 20, 40, 10, 80, 20)),
    (VerifiedPrimaryMapping(100, 100, True), DesktopMapping(10, 20, 0, 10, 80, 20)),
])
def test_unsupported_mapping_rejected_before_execution(primary, mapping):
    desktop = FakeDesktop(['hidden'] * 4)
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, primary=primary, mapping=mapping)
    assert not desktop.clicks


def test_invalid_geometry_and_extraction_are_rejected():
    desktop = FakeDesktop(['hidden'] * 4)
    b = SimpleNamespace(rows=1, columns=1, extraction_valid=np.array([[False]]),
                        source_rectangles=np.array([[[0, 0, 20, 20]]]))
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, board=b)
    b.extraction_valid[0, 0] = True
    b.source_rectangles[0, 0] = [0, 0, 81, 20]
    with pytest.raises(ValueError):
        executor(GameplayPlan((), (), ((0, 0),)), desktop, board=b)



def test_observations_are_single_use_and_bound_to_phase_and_executor():
    desktop = FakeDesktop(['hidden'] * 4)
    value = executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop)
    other = executor(GameplayPlan((), (), ((0, 0),)), desktop)
    before = value.observation_request
    assert before.phase == 'before'
    with pytest.raises(ValueError, match='Obsolete'):
        value.observe(other.observation_request, 'hidden', compatible=True)
    value.observe(before, 'hidden', compatible=True)
    after = value.observation_request
    assert after.phase == 'after' and after.action == before.action
    with pytest.raises(ValueError, match='Obsolete'):
        value.observe(before, 'hidden', compatible=True)
    assert len(desktop.clicks) == 1 and not value.report.completed
    value.observe(after, 'revealed', compatible=True)
    assert value.report.completed == (Action('reveal', (0, 0)),)
    with pytest.raises(ValueError, match='Obsolete'):
        value.observe(after, 'revealed', compatible=True)
    assert value.observation_request.action == Action('reveal', (0, 1))


def test_rejects_failed_or_incompatible_after_observation_without_more_clicks():
    for kwargs in ({'compatible': False}, {'compatible': False, 'error': 'capture failed'}):
        desktop = FakeDesktop(['hidden'] * 4)
        value = executor(GameplayPlan((), (), ((0, 0), (0, 1))), desktop)
        value.observe(value.observation_request, 'hidden', compatible=True)
        report = value.observe(value.observation_request, **kwargs)
        assert report.finished and report.failed == Action('reveal', (0, 0))
        assert report.may_have_changed and not report.completed and len(desktop.clicks) == 1


def test_cancellation_before_first_observation_rejects_completion():
    desktop = FakeDesktop(['hidden'] * 4)
    value = executor(GameplayPlan((), (), ((0, 0),)), desktop)
    request = value.observation_request
    value.cancel()
    with pytest.raises(ValueError, match='Obsolete'):
        value.observe(request, 'hidden', compatible=True)
    assert not desktop.clicks and not value.report.may_have_changed
