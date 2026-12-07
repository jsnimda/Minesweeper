"""Placement fitting policy, exercised with controlled measured windows."""
import pytest

from synthetic_scenes import render


def setup_planner(monkeypatch, dimensions):
    calls = []
    monkeypatch.setattr(render, '_work_area', lambda *args: (0, 0, 100, 100))
    monkeypatch.setattr(render, 'game_from_content', lambda spec: {'elapsed_seconds': 0})
    monkeypatch.setattr(render, '_counter', lambda game: 0)
    def measure(spec, cell, *args, **kwargs):
        calls.append((spec['id'], cell))
        return dimensions(spec['id'], cell)
    monkeypatch.setattr(render, 'measure_content', measure)
    monkeypatch.setattr(render, 'window_size', lambda size, **kwargs: size)
    return calls


def game(index, cell):
    return (index, {'id': index, 'seed': 1, 'appearance': {'cell_size': cell}})


def test_individual_oversize_and_unchanged_windows(monkeypatch):
    calls = setup_planner(monkeypatch, lambda i, cell: (cell * 5, 30) if i == 0 else (20, 20))
    plan = render.plan_game_windows([game(0, 22), game(1, 16)], (100, 100), {'style': 'x'}, 2)
    assert [plan[i]['cell_size'] for i in (0, 1)] == [20, 16]
    assert calls == [(0, 22), (0, 21), (0, 20), (1, 16)]


def test_weighted_shrink_excludes_minimum_and_skips_excess_area(monkeypatch):
    calls = setup_planner(monkeypatch, lambda i, cell: (90, 90) if i == 0 else (cell * 4, 50))
    selections = []
    class Random:
        def __init__(self, seed): pass
        def choices(self, population, weights, k):
            selections.append(([item[0] for item in population], weights))
            return [population[0]]
        def randint(self, *args):
            raise AssertionError('area check should skip arrangements')
    monkeypatch.setattr(render.random, 'Random', Random)
    with pytest.raises(render.PlacementError):
        render.plan_game_windows([game(0, 12), game(1, 14)], (100, 100), {'style': 'x'}, 1)
    assert selections == [([1], [56 * 50]), ([1], [52 * 50])]
    assert calls == [(0, 12), (1, 14), (1, 13), (1, 12)]


def test_rearranges_before_shrinking(monkeypatch):
    calls = setup_planner(monkeypatch, lambda i, cell: (60, 50))
    class Random:
        def __init__(self, seed): self.calls = 0
        def randint(self, low, high):
            self.calls += 1
            # First arrangement puts the first window in the middle, blocking the second.
            # The next places it against the top edge and permits the other below it.
            if self.calls <= 2: return 20 if self.calls == 2 else 0
            if self.calls <= 362: return 0
            return 50 if self.calls == 366 else 0
    monkeypatch.setattr(render.random, 'Random', Random)
    plan = render.plan_game_windows([game(0, 14), game(1, 14)], (100, 100), {'style': 'x'}, 1)
    assert calls == [(0, 14), (1, 14)]
    assert all(entry['cell_size'] == 14 for entry in plan.values())


def test_determinism_nonoverlap_and_impossible_minimum(monkeypatch):
    setup_planner(monkeypatch, lambda i, cell: (45, 45))
    games = [game(i, 12) for i in range(2)]
    first = render.plan_game_windows(games, (100, 100), {'style': 'x'}, 42)
    assert first == render.plan_game_windows(games, (100, 100), {'style': 'x'}, 42)
    boxes = [entry['box'] for entry in first.values()]
    assert all(not render.intersects(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    with pytest.raises(render.PlacementError):
        render.plan_game_windows([game(i, 12) for i in range(5)], (100, 100), {'style': 'x'}, 42)


def test_selection_weights_use_current_window_areas(monkeypatch):
    calls = setup_planner(monkeypatch, lambda i, cell: (80, 80) if i == 0 else (70, 70))
    selections = []
    class Random:
        def __init__(self, seed): pass
        def choices(self, population, weights, k):
            selections.append(([item[0] for item in population], weights))
            return [population[-1]]
        def randint(self, *args):
            raise AssertionError('area check should skip arrangements')
    monkeypatch.setattr(render.random, 'Random', Random)
    with pytest.raises(render.PlacementError):
        render.plan_game_windows([game(0, 13), game(1, 13)], (100, 100), {'style': 'x'}, 3)
    assert selections == [([0, 1], [6400, 4900]), ([0], [6400])]
    assert calls == [(0, 13), (1, 13), (1, 12), (0, 12)]
