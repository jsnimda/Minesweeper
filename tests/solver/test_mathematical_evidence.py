from fractions import Fraction
from math import comb

import pytest

from minesweeper.solver import analysis
from minesweeper.solver.analysis import GlobalWeighting, analyze_board
from minesweeper.solver.board import Board


def check_probabilities(result, unconstrained=()):
    assert result.status == 'complete'
    published = dict(result.probabilities)
    global_inputs = result.global_weighting
    for stat in result.counting:
        assert stat.status == 'complete'
        histogram = dict(stat.counts.by_mines)
        assert tuple(histogram) == tuple(sorted(histogram))
        assert set(stat.variables) <= set(result.partition[stat.partition_index].variables)
        if global_inputs is None:
            assert stat.outside_weights is None
            weights = dict.fromkeys(histogram, 1)
            denominator = stat.model_total
        else:
            weights = dict(stat.outside_weights)
            assert tuple(weights) == tuple(histogram)
            denominator = global_inputs.normalization
            assert sum(n * weights[k] for k, n in histogram.items()) == denominator
        assert denominator > 0
        for cell, buckets in stat.counts.cell_mine_counts:
            tallies = dict(buckets)
            assert tuple(tallies) == tuple(sorted(tallies))
            numerator = sum(tallies.get(k, 0) * weight for k, weight in weights.items())
            assert published[cell] == Fraction(numerator, denominator)

    if global_inputs is None:
        assert all(published[cell] is None for cell in unconstrained)
    else:
        assert global_inputs.unconstrained_count == len(unconstrained)
        if unconstrained:
            shared = Fraction(global_inputs.unconstrained_numerator, global_inputs.normalization)
            assert all(published[cell] == shared for cell in unconstrained)
        else:
            assert global_inputs.unconstrained_numerator is None


@pytest.mark.parametrize('total', [None, 3])
def test_reconstruct_coupled_probabilities(total):
    board = Board([[-1, 1, -1, 1, -1, -1, 1, -1, -1, -1]], total)
    result = analyze_board(board, mode='probability')
    assert [s.counts.by_mines for s in result.counting] == [((1, 1), (2, 1)), ((1, 2),)]
    check_probabilities(result, ((0, 8), (0, 9)))


def test_probability_time_budget_and_zero_numerator():
    board = Board([[-2, 2, -1, -1, 1, -1, 1, -1, -1]], 3)
    result = analyze_board(board, mode='probability')
    assert result.global_weighting == GlobalWeighting(3, 1, 1, 1, 1, 1, 0)
    assert result.mines == ((0, 2), (0, 5))
    assert result.counting[0].outside_weights == ((1, 1), (2, 0))
    check_probabilities(result, ((0, 8),))


def test_empty_variable_tallies():
    result = analyze_board(Board([[-1, 1, -1], [1, -1, -1]]), mode='probability')
    tallies = dict(result.counting[0].counts.cell_mine_counts)
    assert tallies[0, 2] == tallies[1, 2] == ()
    check_probabilities(result)


def test_original_counts_and_large_exact_weights(monkeypatch):
    original = analysis.count_models
    observed = []

    def record(*args):
        result = original(*args)
        observed.append(result.counts)
        return result

    monkeypatch.setattr(analysis, 'count_models', record)
    board = Board([[-1, 1, -1, 1, -1] + [-1] * 80], 41)
    result = analyze_board(board, mode='probability')
    stat, = result.counting
    counts, = observed
    assert stat.counts is counts
    assert dict(stat.outside_weights)[1] == comb(80, 40) > 2**64
    check_probabilities(result, tuple((0, i) for i in range(5, 85)))


def test_reconstruct_without_free_cells_or_without_components():
    result = analyze_board(Board([[-1, 1, -1, 1, -1, -1, 1, -1]], 2), mode='probability')
    check_probabilities(result)
    result = analyze_board(Board([[-1, -1, -1]], 1), mode='probability')
    check_probabilities(result, ((0, 0), (0, 1), (0, 2)))


def test_reconstruct_reduced_component():
    board = Board([[-1, 2, -1, -1], [2, -1, -1, -1], [-1, 2, 3, -1]])
    result = analyze_board(board, mode='auto')
    stat, = result.counting
    assert len(stat.variables) < len(result.partition[stat.partition_index].variables)
    check_probabilities(result)
