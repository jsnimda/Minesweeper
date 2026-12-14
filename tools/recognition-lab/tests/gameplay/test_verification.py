from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from cell_recognition.labels import VISIBLE_CLASSES

from recognition_lab.capture.frame import CaptureProvenance, Frame
from recognition_lab.gameplay import GameplayPlan
from recognition_lab.gameplay_execution import GameplayExecutor, VerifiedPrimaryMapping
from recognition_lab.gameplay_verification import GameplayVerifier
from recognition_lab.recognition.results import DesktopMapping
from tests.support.cells import grids_result, recognition


class Mouse:
    def __init__(self):
        self.clicks = []

    def click(self, **kwargs):
        self.clicks.append(kwargs)


def board(states):
    x, y = np.array([2., 6., 10., 14.]), np.array([2., 6., 10.])
    rectangles = np.array([[[x[c], y[r], x[c + 1], y[r + 1]] for c in range(3)] for r in range(2)])
    return SimpleNamespace(rows=2, columns=3, x_edges=x, y_edges=y, source_rectangles=rectangles,
                           extraction_valid=np.ones((2, 3), dtype=bool),
                           visible_predictions=np.array([[VISIBLE_CLASSES.index(v) for v in row] for row in states]))


class Context:
    def __init__(self, plan, states=None):
        self.states = states or [['flag', 'hidden', 'hidden'], ['one', 'hidden', 'hidden']]
        self.board = board(self.states)
        self.result = grids_result(self.board)
        self.grid = self.result.grids[0]
        self.capture = CaptureProvenance('MSS', dict(left=0, top=0, width=16, height=12), None, True)
        self.mapping = DesktopMapping(0, 0, 16, 12, 16, 12)
        image = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3).copy()
        self.frame = Frame(image, self.mapping, 'baseline', self.capture)
        self.mouse = Mouse()
        self.executor = GameplayExecutor(plan, self.board, self.mapping, VerifiedPrimaryMapping(16, 12, True), mouse=self.mouse)
        self.verifier = GameplayVerifier(self.executor, self.frame,
                                         recognition(image, self.result, self.grid, self.board))

    def observe(self, changes=(), *, pixel_changes=None):
        image = self.frame.image.copy()
        for r, c, state in changes:
            self.states[r][c] = state
        if pixel_changes is None:
            pixel_changes = [(r, c) for r, c, _ in changes]
        for r, c in pixel_changes:
            image[3 + 4 * r, 3 + 4 * c] ^= 255
        frame = Frame(image, self.mapping, 'fresh', self.capture)
        prediction = board(self.states)
        value = recognition(image, self.result, self.grid, prediction)
        request = self.executor.observation_request
        state = self.verifier.verify(request, frame, value)
        report = self.executor.observe(request, state, compatible=True)
        self.frame = frame
        return report


def test_flag_unflag_and_reveal_observations_follow_executor():
    ctx = Context(GameplayPlan(((0, 0),), ((0, 1),), ((0, 0),)))
    ctx.observe()
    ctx.observe([(0, 0, 'hidden')])
    ctx.observe()
    ctx.observe([(0, 1, 'flag')])
    ctx.observe()
    report = ctx.observe([(0, 0, 'revealed_empty')])
    assert report.finished and len(report.completed) == 3 and len(ctx.mouse.clicks) == 3


def test_flood_reveal_normalizes_and_skips_newly_revealed_target():
    ctx = Context(GameplayPlan((), (), ((0, 1), (1, 1))))
    ctx.observe()
    ctx.observe([(0, 1, 'revealed_empty'), (1, 1, 'two')])
    report = ctx.observe()
    assert report.finished and len(report.skipped) == 1 and len(ctx.mouse.clicks) == 1


def test_initial_changed_pixels_or_states_rejected():
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    with pytest.raises(ValueError, match='pixels'):
        ctx.observe(pixel_changes=[(1, 2)])
    with pytest.raises(ValueError, match='transition'):
        ctx.observe([(1, 2, 'flag')])
    assert not ctx.mouse.clicks


@pytest.mark.parametrize('changes', [
    [(0, 1, 'revealed_empty'), (1, 0, 'two')],
    [(0, 1, 'revealed_empty'), (1, 2, 'flag')],
    [(0, 1, 'revealed_empty'), (0, 0, 'hidden')],
    [(0, 1, 'mine')], [(0, 1, 'question_mark')],
])
def test_unexpected_transitions_and_terminal_states_rejected(changes):
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    ctx.observe()
    with pytest.raises(ValueError):
        ctx.observe(changes)
    assert len(ctx.mouse.clicks) == 1


def test_changed_pixels_in_unchanged_cell_or_missing_pixel_evidence_rejected():
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    ctx.observe()
    with pytest.raises(ValueError, match='outside permitted'):
        ctx.observe([(0, 1, 'one')], pixel_changes=[(0, 1), (1, 2)])
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    ctx.observe()
    with pytest.raises(ValueError, match='pixel evidence'):
        ctx.observe([(0, 1, 'one')], pixel_changes=[])


def test_moved_board_is_rejected_even_when_predictions_match():
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    image = np.roll(ctx.frame.image, 1, axis=1).copy()
    frame = Frame(image, ctx.mapping, 'moved', ctx.capture)
    with pytest.raises(ValueError, match='pixels'):
        ctx.verifier.verify(ctx.executor.observation_request, frame,
                            recognition(image, ctx.result, ctx.grid, board(ctx.states)))


@pytest.mark.parametrize('problem', ['source', 'model', 'grid', 'carried', 'targeted', 'invalid', 'mapping', 'provenance'])
def test_stale_or_incompatible_observations_are_rejected(problem):
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    image = ctx.frame.image.copy()
    frame = Frame(image, ctx.mapping, 'fresh', ctx.capture)
    prediction = board(ctx.states)
    value = recognition(image, ctx.result, ctx.grid, prediction)
    if problem == 'source':
        value = replace(value, source_image=ctx.frame.image)
    elif problem == 'model':
        value = replace(value, model_id=99)
    elif problem == 'grid':
        value = replace(value, grid=replace(ctx.grid))
    elif problem == 'carried':
        value = replace(value, carried_forward=True)
    elif problem == 'targeted':
        prediction.incremental_workload = SimpleNamespace(targeted=True)
    elif problem == 'invalid':
        prediction.extraction_valid[0, 0] = False
    elif problem == 'mapping':
        frame.mapping = replace(frame.mapping, origin_x=1)
    else:
        frame.capture = replace(frame.capture, high_resolution=False)
    with pytest.raises(ValueError):
        ctx.verifier.verify(ctx.executor.observation_request, frame, value)
    assert not ctx.mouse.clicks


def test_obsolete_token_and_reused_capture_rejected():
    ctx = Context(GameplayPlan((), (), ((0, 1),)))
    old = ctx.executor.observation_request
    ctx.observe()
    with pytest.raises(ValueError, match='Obsolete'):
        ctx.verifier.verify(old, ctx.frame, recognition(ctx.frame.image, ctx.result, ctx.grid, board(ctx.states)))
    with pytest.raises(ValueError, match='fresh'):
        ctx.verifier.verify(ctx.executor.observation_request, ctx.frame,
                            recognition(ctx.frame.image, ctx.result, ctx.grid, board(ctx.states)))
