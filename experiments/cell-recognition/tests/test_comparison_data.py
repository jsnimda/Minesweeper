from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from cell_recognition.data import TorchBoardDataset, TorchBoardSample
from cell_recognition.data.comparison import (
    PairCategory, SamplingDiagnostics, SurfaceComparisonDataset, SurfacePairSampler,
)
from cell_recognition.dataset import BoardDataset
from cell_recognition.models import (
    BoardConditionedComparison, DirectRGBComparison, SharedSpatialComparison,
)


def board(states, split="train", columns=1, invalid=()):
    visible = torch.tensor(states)
    n = len(states)
    valid = torch.ones(n, dtype=torch.bool)
    valid[list(invalid)] = False
    metadata = SimpleNamespace(split=split, sample_id="sample", board_id="board",
                               rows=n // columns, columns=columns)
    return TorchBoardSample(
        torch.rand(n, 3, 12, 12), visible, (visible < 9).long(), visible,
        torch.ones_like(valid), valid, torch.arange(n) // columns,
        torch.arange(n) % columns, metadata,
    )


def test_categories_and_context():
    source = board(list(range(16)) + [0, 9, 3, 0], columns=5, invalid=(18, 19))
    sample = SurfacePairSampler(budget=100).sample(source)
    assert len(sample.targets) == 66
    assert sample.board is source and source.extraction_valid[10:16].all()
    expected = {
        (0, 1): 0, (1, 1): 1, (0, 0): 2, (9, 9): 3, (1, 9): 4, (0, 9): 5,
    }
    seen = set()
    for (a, b), category, target in zip(sample.pair_indices.tolist(),
                                        sample.categories.tolist(), sample.targets.tolist()):
        assert a != b and a < 18 and b < 18
        assert source.extraction_valid[a] and source.extraction_valid[b]
        assert source.row_indices[a] * 5 + source.column_indices[a] == a
        seen.add(tuple(sorted((a, b))))
        labels = sorted(v if v in (0, 9) else 1 for v in source.visible[[a, b]].tolist())
        assert expected[tuple(labels)] == category
        assert target == (source.surface[a] == source.surface[b])
    assert len(seen) == 66
    assert set(sample.categories.tolist()) == set(PairCategory)

    a, b = sample.pair_indices.T
    rgb = source.images
    with torch.no_grad():
        assert DirectRGBComparison()(rgb[a], rgb[b]).shape == (66,)
        for model in (SharedSpatialComparison(), BoardConditionedComparison()):
            maps = model.encode_cells(rgb)
            args = ()
            if isinstance(model, BoardConditionedComparison):
                args = (model.encode_board(rgb, source.rows, source.columns, source.extraction_valid),)
            assert model.compare_encoded(maps[a], maps[b], *args).shape == (66,)


def test_allocation_and_diagnostics():
    source = board([0, 1, 9] * 20)
    stats = SamplingDiagnostics()
    stats.update(SurfacePairSampler(60).sample(source))
    assert list(stats.counts.values()) == [18, 4, 4, 4, 18, 12]
    assert stats.positive == stats.negative == 30
    only = SurfacePairSampler(8, [0, 0, 0, 0, 1, 0]).sample(board([1, 9, 9, 0]))
    assert only.categories.tolist() == [4, 4]
    for states in ([9, 9], [0, 1, 2], [0], [10, 11]):
        sample = SurfacePairSampler().sample(board(states))
        stats.update(sample)
        if len(states) > 1 and states[0] != 10:
            assert sample.targets.all() and len(sample.targets) == len(states) * (len(states)-1) // 2
        else:
            assert sample.pair_indices.shape == (0, 2)
    assert (stats.boards, stats.with_pairs, stats.without_pairs) == (5, 3, 2)
    assert (stats.requested, stats.actual, stats.short_boards) == (316, 64, 4)
    assert stats.missing[PairCategory.DIGIT_HIDDEN] == 4
    assert stats.exhausted[PairCategory.HIDDEN_HIDDEN] == 1
    scarce = SurfacePairSampler(10).sample(board([1, 9] + [0] * 10))
    assert scarce.targets.sum() == 5 and (scarce.categories == 4).sum() == 1


def test_only_available_category_disabled():
    sample = SurfacePairSampler(weights=[1, 0, 0, 0, 0, 0]).sample(board([9, 9]))
    stats = SamplingDiagnostics()
    stats.update(sample)
    category = PairCategory.HIDDEN_HIDDEN
    assert sample.capacities[category] == 1
    assert (stats.with_pairs, stats.without_pairs) == (0, 1)
    assert (stats.requested, stats.actual, stats.short_boards) == (64, 0, 1)
    assert stats.counts[category] == stats.missing[category] == stats.exhausted[category] == 0
    assert stats.missing[PairCategory.DIGIT_EMPTY] == 1


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_epoch(split):
    source = board([0, 1, 9] * 20, split)
    first = SurfacePairSampler(seed=42).sample(source)
    again = SurfacePairSampler(seed=42).sample(source)
    later = SurfacePairSampler(seed=42).sample(source, epoch=1)
    for name in ("pair_indices", "categories", "targets"):
        assert torch.equal(getattr(first, name), getattr(again, name))
        if split != "train":
            assert torch.equal(getattr(first, name), getattr(later, name))
    assert torch.equal(first.pair_indices, later.pair_indices) == (split != "train")


def test_large_board():
    sample = SurfacePairSampler().sample(board([9] * 30000))
    assert sample.capacities[3] == 449985000
    assert len(sample.pair_indices.sort(dim=1).values.unique(dim=0)) == 64


def test_adaptive_and_persistent_workers(completed_dataset):
    source = BoardDataset(completed_dataset[0], "train")
    dataset = SurfaceComparisonDataset(source)
    original = TorchBoardDataset(source, extraction_mode="adaptive")[0]
    first = dataset[0]
    assert torch.equal(first.board.images, original.images)
    assert torch.equal(first.board.extraction_valid, original.extraction_valid)
    loader = DataLoader(dataset, batch_size=None, num_workers=1, persistent_workers=True)
    for epoch in (0, 1):
        dataset.set_epoch(epoch)
        expected = [dataset[i] for i in reversed(range(len(dataset)))]
        for sample, reference in zip(loader, reversed(expected), strict=True):
            assert sample.board.metadata.sample_id == reference.board.metadata.sample_id
            assert torch.equal(sample.pair_indices, reference.pair_indices)
    assert not torch.equal(first.pair_indices, dataset[0].pair_indices)
