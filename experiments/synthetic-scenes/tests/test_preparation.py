"""Attempt-local preparation contracts, independent of export orchestration."""
from copy import deepcopy

import pytest

from synthetic_scenes import preparation
from synthetic_scenes.render import PlacementError
from synthetic_scenes.source_rejection import SourceRejected


BUDGET = {'max_dimension': 100, 'max_pixels': 10000}


def desktop(windows):
    return {'mode': 'desktop', 'windows': windows, 'screen': {'width': 101, 'height': 100, 'scale': 1},
            'desktop': {}, 'layout_seed': 7}


def window():
    return {'type': 'minesweeper', 'content': {'appearance': {'cell_size': 16, 'zoom': 1}}}


def prepare(scene, **kwargs):
    return preparation.prepare_scene(scene, capture_parameters={'resize_factor': .5},
        minimum_cell_size=kwargs.pop('minimum_cell_size', None), minimum_fit_size=8,
        native_budget=BUDGET, **kwargs)


def test_interleaved_indices_and_plan_reuse(monkeypatch):
    logical = {1: object(), 3: object()}
    plan = {i: {'index': i, 'cell_size': 16} for i in logical}
    def planner(games, size, desktop, seed, scale, *, prepared_games):
        assert [i for i, _ in games] == [1, 3]
        prepared_games.update(logical)
        return plan
    monkeypatch.setattr(preparation, 'plan_game_windows', planner)
    scene = desktop([{'type': 'browser'}, window(), {'type': 'sudoku'}, window()])
    prepared = prepare(scene)
    def render(spec, **kwargs):
        assert spec is scene and kwargs['generated_games'] == logical and kwargs['window_plan'] is plan
        return 'rendered'
    monkeypatch.setattr(preparation, 'render_scene', render)
    assert preparation.render_prepared(prepared) == 'rendered'
    assert prepared.native_size == (101, 100) and prepared.captured_size == (50, 50)
    assert prepared.actual_scale == (50 / 101, .5)


def test_empty_desktop_and_capture_disabled(monkeypatch):
    monkeypatch.setattr(preparation, 'plan_game_windows', lambda games, *a, **k: {})
    prepared = prepare(desktop([{'type': 'browser'}]), minimum_cell_size=8, capture_enabled=False)
    assert prepared.generated_games == {} and prepared.window_plan == {}
    assert prepared.captured_size == prepared.native_size and prepared.actual_scale == (1, 1)


@pytest.mark.parametrize('mode', ['game', 'grid'])
def test_standalone_fit_and_game_reuse(monkeypatch, mode):
    logical = {'board': object(), 'flags': object(), 'elapsed_seconds': 3}
    monkeypatch.setattr(preparation, 'fit_standalone', lambda *args: logical if mode == 'game' else None)
    monkeypatch.setattr(preparation, '_counter', lambda game: 5)
    measurements = []
    def measure(*args, **kwargs):
        measurements.append(kwargs)
        return (40, 30)
    monkeypatch.setattr(preparation, 'measure_content', measure)
    scene = {'mode': mode, 'windows': [window()]}
    result = prepare(scene)
    assert result.native_size == (40, 30)
    assert result.generated_games == ({0: logical} if mode == 'game' else None)
    assert measurements == ([{'remaining': 5, 'elapsed': 3}] if mode == 'game' else [{}])


def test_native_and_capture_budgets_are_distinct(monkeypatch):
    calls = []
    monkeypatch.setattr(preparation, 'fit_standalone', lambda *args: calls.append(args[2]))
    monkeypatch.setattr(preparation, 'measure_content', lambda *args: (80, 80))
    scene = {'mode': 'grid', 'windows': [window()]}
    preparation.prepare_scene(deepcopy(scene), capture_parameters={'resize_factor': 2}, minimum_cell_size=None,
        minimum_fit_size=8, native_budget=BUDGET)
    assert len(calls) == 1
    with pytest.raises(SourceRejected) as error:
        preparation.prepare_scene(deepcopy(scene), capture_parameters={'resize_factor': 2}, minimum_cell_size=None,
            minimum_fit_size=8, native_budget=BUDGET, captured_budget=BUDGET)
    assert len(calls) == 3 and error.value.reason == 'source_budget'


def test_expected_and_unexpected_errors_and_preflight(monkeypatch):
    scene = desktop([window()])
    def fail(*args, **kwargs):
        raise PlacementError('no room')
    monkeypatch.setattr(preparation, 'plan_game_windows', fail)
    with pytest.raises(SourceRejected) as error:
        prepare(scene)
    assert error.value.reason == 'placement' and isinstance(error.value.__cause__, PlacementError)
    def bug(*args, **kwargs):
        raise ValueError('unexpected')
    monkeypatch.setattr(preparation, 'plan_game_windows', bug)
    with pytest.raises(ValueError, match='unexpected'):
        prepare(scene)
    monkeypatch.setattr(preparation, 'plan_game_windows', lambda *a, **k: {0: {'cell_size': 16}})
    with pytest.raises(SourceRejected) as error:
        prepare(scene, minimum_cell_size=8)
    assert error.value.reason == 'effective_cell_size'


def test_deterministic_preparation(monkeypatch):
    monkeypatch.setattr(preparation, 'plan_game_windows', lambda *a, **k: {})
    assert prepare(desktop([])) == prepare(desktop([]))
