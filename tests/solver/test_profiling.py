from contextlib import contextmanager

import pytest

from minesweeper.solver.analysis import AnalysisStatus, analyze_board
from minesweeper.solver.board import Board
from minesweeper.solver.components import build_components


class Recorder:
    def __init__(self):
        self.events = []
        self.stack = []

    @contextmanager
    def scope(self, name):
        self.events.append((name, tuple(self.stack)))
        self.stack.append(name)
        try:
            yield
        finally:
            assert self.stack.pop() == name


def names(recorder):
    return [name for name, _ in recorder.events]


def test_deduction_hierarchy_and_equivalent_result():
    board = Board([[-1, 1, -1, -1, 1, -1]])
    recorder = Recorder()
    result = analyze_board(board, scope=recorder.scope)
    assert result == analyze_board(board)
    assert recorder.events == [
        ('Board analysis', ()),
        ('Basic constraint propagation', ('Board analysis',)),
        ('Component decomposition', ('Board analysis',)),
        ('CSP deduction', ('Board analysis',)),
        ('CSP component 1', ('Board analysis', 'CSP deduction')),
        ('CSP component 2', ('Board analysis', 'CSP deduction')),
        ('Final propagation', ('Board analysis',)),
    ]
    assert not recorder.stack


def test_auto_early_basic_return_skips_csp_and_probability():
    board = Board([[0, -1, -1]])
    recorder = Recorder()
    assert analyze_board(board, mode='auto', scope=recorder.scope) == analyze_board(board, mode='auto')
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition']


def test_auto_csp_early_return_skips_counting():
    board = Board([[-1, 3, -1, 3, -1], [-1, -1, -1, -1, 1], [-1, 4, -1, -1, -1]])
    recorder = Recorder()
    result = analyze_board(board, mode='auto', scope=recorder.scope)
    assert result.safe and result == analyze_board(board, mode='auto')
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition',
                               'CSP deduction', 'CSP component 1', 'Final propagation']


@pytest.mark.parametrize(('total', 'expected'), [(None, 'Local probability calculation'),
                                                  (2, 'Global probability calculation')])
def test_probability_scopes_and_component_counting(total, expected):
    board = Board([[-1, 1, -1, -1, 1, -1]], total)
    recorder = Recorder()
    result = analyze_board(board, mode='probability', scope=recorder.scope)
    assert result == analyze_board(board, mode='probability')
    assert recorder.events == [
        ('Board analysis', ()),
        ('Basic constraint propagation', ('Board analysis',)),
        ('Component decomposition', ('Board analysis',)),
        ('Model counting', ('Board analysis',)),
        ('Model counting component 1', ('Board analysis', 'Model counting')),
        ('Model counting component 2', ('Board analysis', 'Model counting')),
        (expected, ('Board analysis',)),
    ]


def test_auto_budget_exhaustion_profiles_both_independent_stages():
    board = Board([[-1, 1, -1]])
    recorder = Recorder()
    result = analyze_board(board, mode='auto', node_budget=0, scope=recorder.scope)
    assert result.status == AnalysisStatus.BUDGET_EXHAUSTED
    assert result == analyze_board(board, mode='auto', node_budget=0)
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition',
                               'CSP deduction', 'CSP component 1', 'Final propagation',
                               'Model counting', 'Model counting component 1', 'Local probability calculation']
    assert result.components[0].nodes == result.counting[0].nodes == 0


def test_contradictions_only_trace_reached_work():
    recorder = Recorder()
    board = Board([[0, -1, 1]])
    assert analyze_board(board, scope=recorder.scope).status == AnalysisStatus.CONTRADICTORY
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation']
    recorder = Recorder()
    board = Board([[-1, -1, 2, -1], [-1, 1, 1, -1], [-1, -1, -1, -1]])
    assert analyze_board(board, scope=recorder.scope).status == AnalysisStatus.CONTRADICTORY
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition',
                               'CSP deduction', 'CSP component 1']
    recorder = Recorder()
    assert analyze_board(board, mode='probability', scope=recorder.scope).status == AnalysisStatus.CONTRADICTORY
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition',
                               'Model counting', 'Model counting component 1']
    assert not recorder.stack


def test_zero_components_and_global_probability_still_has_scope():
    recorder = Recorder()
    board = Board([[-1, -1]], total_mines=1)
    result = analyze_board(board, mode='probability', scope=recorder.scope)
    assert result == analyze_board(board, mode='probability')
    assert names(recorder) == ['Board analysis', 'Basic constraint propagation', 'Component decomposition',
                               'Global probability calculation']


def test_direct_component_scope_and_exception_cleanup():
    recorder = Recorder()
    board = Board([[-1, 1, -1]])
    assert build_components(board, scope=recorder.scope) == build_components(board)
    assert recorder.events == [('Basic constraint propagation', ()), ('Component decomposition', ())]
    recorder = Recorder()
    with pytest.raises(ValueError):
        analyze_board(board, mode='invalid', scope=recorder.scope)
    assert recorder.events == [('Board analysis', ())]
    assert not recorder.stack
