from dataclasses import replace

import numpy as np
import pytest
import torch

from cell_recognition.data import collate_boards, NativeBoardDataset, collate_native_boards
from cell_recognition.dataset import BoardDataset
from cell_recognition.evaluation_performance import EvaluationTimings, STAGES
from cell_recognition.evaluation_predictions import PredictionCollector
from cell_recognition.models import IndependentCellCNN, DualHeadCellCNN, BoardContextNet, AdaptiveSurfaceFiLMNet
from cell_recognition.training import evaluate_epoch
from test_training import _board, HIDDEN, EMPTY


@pytest.mark.parametrize('architecture', [IndependentCellCNN, DualHeadCellCNN, BoardContextNet, AdaptiveSurfaceFiLMNet])
def test_single_pass_parity_and_batch_counts(architecture):
    model = architecture()
    boards = [_board('a', [[HIDDEN, EMPTY]]), _board('b', [[HIDDEN]]), _board('c', [[EMPTY]])]
    boards = [replace(b, images=b.images.expand(-1, -1, 32, 32).contiguous()) for b in boards]
    batches = [collate_boards(boards[:2]), collate_boards(boards[2:])]
    factorized = architecture is not IndependentCellCNN
    reference = PredictionCollector(factorized)
    expected = evaluate_epoch(model, batches, device='cpu', detailed_callback=reference)
    collector = PredictionCollector(factorized)
    calls = []
    handle = model.register_forward_hook(lambda *args: calls.append(1))
    timings = EvaluationTimings()
    actual = evaluate_epoch(model, batches, device='cpu', detailed_callback=collector, timings=timings)
    handle.remove()
    assert len(calls) == len(batches)
    assert actual == expected
    for key, value in reference.arrays().items():
        np.testing.assert_array_equal(collector.arrays()[key], value)
    report = timings.report()
    assert report['total']['batches'] == 2
    assert report['total']['boards'] == 3
    assert report['total']['cells'] == 4
    assert report['by_resolution']['32x32'] == report['total']
    assert report['seconds'] == pytest.approx(report['total']['seconds'] + report['outside_batches_seconds'])
    for row in report['batch_records']:
        assert set(row['durations']) == set(STAGES)
        assert all(value >= 0 for value in row['durations'].values())
        assert sum(row['durations'].values()) == pytest.approx(row['seconds'])
    assert report['cells_per_second'] == pytest.approx(4 / report['seconds'])


def test_native_resolution_groups(completed_dataset):
    source = NativeBoardDataset(BoardDataset(completed_dataset[0], 'train'), extraction_mode='adaptive')
    first, second = source[0], source[1]
    # Explicitly vary actual input size while retaining each complete board.
    batches = [collate_native_boards([replace(first, output_height=8, output_width=10)]),
               collate_native_boards([replace(second, output_height=16, output_width=16)])]
    timings = EvaluationTimings()
    metrics = evaluate_epoch(AdaptiveSurfaceFiLMNet(), batches, device='cpu', timings=timings)
    report = timings.report()
    assert report['total']['cells'] == sum(batch.num_cells for batch in batches)
    assert report['total']['boards'] == metrics.num_boards == 2
    assert set(report['by_resolution']) == {'8x10', '16x16'}
    assert all(group['batches'] == 1 for group in report['by_resolution'].values())
    assert report['total']['durations']['preparation'] > 0
