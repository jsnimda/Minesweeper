from types import SimpleNamespace

import pytest

from cell_recognition.data import CellBudgetBatchSampler, TorchBoardDataset, make_board_loader
from cell_recognition.dataset import BoardDataset, loader


class _MetadataOnlyDataset:
    def __init__(self, sizes):
        self.sizes = sizes

    def __len__(self):
        return len(self.sizes)

    def load_metadata(self, index):
        return SimpleNamespace(rows=1, columns=self.sizes[index])


def test_sampler_plans_with_validated_metadata_only(completed_dataset, monkeypatch):
    root = completed_dataset[0]
    dataset = BoardDataset(root, "train")
    read_json = loader._read_json
    reads = []

    def record_read(path):
        reads.append(path.parent.name)
        return read_json(path)

    def unexpected(*args, **kwargs):
        pytest.fail("Batch planning must only read metadata")

    monkeypatch.setattr(loader, "_read_json", record_read)
    monkeypatch.setattr(loader, "_read_rgb_png", unexpected)
    monkeypatch.setattr(loader, "extract_cells", unexpected)

    sampler = CellBudgetBatchSampler(dataset, cell_budget=50)
    assert sampler.cell_counts == (81, 30)
    assert list(sampler) == [[0], [1]]
    assert len(sampler) == 2
    assert reads == ["000000", "000001"]


def test_greedy_packing_retains_oversized_board_and_remainder():
    sampler = CellBudgetBatchSampler(_MetadataOnlyDataset([5, 2, 3, 11, 4, 3, 1]), cell_budget=7)
    assert list(sampler) == [[0, 1], [2], [3], [4, 5], [6]]
    assert len(sampler) == 5
    sampler.set_epoch(8)
    assert list(sampler) == [[0, 1], [2], [3], [4, 5], [6]]


def test_shuffled_plan_is_reproducible_and_epoch_aware():
    dataset = _MetadataOnlyDataset([1, 2, 7, 3, 8, 1, 4, 5, 10, 6])
    sampler = CellBudgetBatchSampler(dataset, 9, shuffle=True, seed=42)
    other = CellBudgetBatchSampler(dataset, 9, shuffle=True, seed=42)
    first = list(sampler)
    assert first == list(other)
    assert len(first) == len(sampler)
    sampler.set_epoch(1)
    other.set_epoch(1)
    second = list(sampler)
    assert second != first
    assert second == list(other)
    assert len(second) == len(sampler)
    assert sorted(index for batch in second for index in batch) == list(range(len(dataset)))


@pytest.mark.parametrize("budget", [0, -1, 1.5, True])
def test_budget_must_be_a_positive_integer(budget):
    with pytest.raises(ValueError, match="positive integer"):
        CellBudgetBatchSampler(_MetadataOnlyDataset([]), budget)


def test_cell_budget_loader_packs_complete_boards(completed_dataset):
    dataset = TorchBoardDataset(BoardDataset(completed_dataset[0], "train"))
    loader = make_board_loader(dataset, cell_budget=111, shuffle=False)
    packed, = loader
    assert len(loader) == 1
    assert packed.board_offsets.tolist() == [0, 81, 111]
    assert [metadata.sample_id for metadata in packed.metadata] == ["000000", "000001"]


def test_context_evaluation_keeps_oversized_boards_complete(completed_dataset):
    from cell_recognition.models import BoardContextNet
    from cell_recognition.training import evaluate_epoch
    dataset = TorchBoardDataset(BoardDataset(completed_dataset[0], "train"))
    loader = make_board_loader(dataset, cell_budget=20, shuffle=False)
    batches = list(loader)
    assert [batch.board_offsets.tolist() for batch in batches] == [[0, 81], [0, 30]]
    model = BoardContextNet()
    observed = []
    hook = model.register_forward_pre_hook(lambda _model, args: observed.append(args[1].tolist()))
    result = evaluate_epoch(model, batches, device="cpu")
    hook.remove()
    assert observed == [[0, 81], [0, 30]]
    assert result.supervised_cells == 111 and result.num_boards == 2


class _ResolutionMetadataDataset(_MetadataOnlyDataset):
    split = "train"

    def __init__(self, sizes, pitches):
        super().__init__(sizes)
        self.pitches = pitches
        self.reads = []

    def load_metadata(self, index):
        self.reads.append(index)
        metadata = super().load_metadata(index)
        pitch = self.pitches[index]
        metadata.annotation = {"source": {
            "image_size": [100, 100],
            "rendering": {"native_size": [100, 100], "style_parameters": {
                "gap": 0, "pitch_x": pitch, "pitch_y": pitch,
            }},
        }}
        return metadata

    def __getitem__(self, index):
        pytest.fail("Sampler planning must not load images")


def test_adaptive_packing_uses_rounded_resolution_and_soft_budget():
    source = _ResolutionMetadataDataset(
        [5, 4, 2, 11, 3, 1, 2, 1], [10.2, 16, 9.8, 10.4, 16.3, 8.2, 40, 32],
    )
    dataset = TorchBoardDataset(source, extraction_mode="adaptive")
    sampler = CellBudgetBatchSampler(dataset, 7)
    expected = [[0, 2], [3], [1, 4], [5], [6, 7]]
    assert list(sampler) == expected
    assert len(sampler) == len(expected)
    sampler.set_epoch(9)
    assert list(sampler) == expected
    assert sampler.cell_counts == tuple(source.sizes)
    assert source.reads == list(range(len(source)))


def test_adaptive_shuffle_is_reproducible_and_keeps_whole_boards():
    sizes = [1, 2, 4, 3, 8, 1, 4, 5, 10, 6, 3, 2]
    pitches = [10, 16, 10, 32, 16, 10, 32, 10, 32, 16, 10, 32]
    source = _ResolutionMetadataDataset(sizes, pitches)
    dataset = TorchBoardDataset(source, extraction_mode="adaptive")
    sampler = CellBudgetBatchSampler(dataset, 7, shuffle=True, seed=42)
    other = CellBudgetBatchSampler(dataset, 7, shuffle=True, seed=42)
    plans = []
    for epoch in (0, 1, 8, 0):
        sampler.set_epoch(epoch)
        other.set_epoch(epoch)
        plan = list(sampler)
        plans.append(plan)
        assert plan == list(other) == list(sampler)
        assert len(plan) == len(sampler)
        assert sorted(index for batch in plan for index in batch) == list(range(len(source)))
        for batch in plan:
            assert len({pitches[index] for index in batch}) == 1
            assert sum(sizes[index] for index in batch) <= 7 or len(batch) == 1
    assert plans[0] != plans[1]
    assert plans[0] == plans[-1]
    assert source.reads == list(range(len(source))) * 2
    # More than one resolution occurs before the final batch for that resolution.
    resolution_order = [pitches[batch[0]] for batch in plans[0]]
    assert any(resolution_order[i] == resolution_order[k] != resolution_order[j]
               for i in range(len(resolution_order))
               for j in range(i + 1, len(resolution_order))
               for k in range(j + 1, len(resolution_order)))


@pytest.mark.parametrize("shuffle", [False, True])
def test_fixed_adapter_preserves_legacy_packing(shuffle):
    source = _MetadataOnlyDataset([1, 2, 7, 3, 8, 1, 4, 5, 10, 6])
    legacy = CellBudgetBatchSampler(source, 9, shuffle=shuffle)
    fixed = CellBudgetBatchSampler(TorchBoardDataset(source), 9, shuffle=shuffle)
    for epoch in (0, 1, 8):
        legacy.set_epoch(epoch)
        fixed.set_epoch(epoch)
        assert list(fixed) == list(legacy)
        assert len(fixed) == len(legacy)


@pytest.mark.parametrize("shuffle", [False, True])
def test_empty_adaptive_sampler(shuffle):
    dataset = TorchBoardDataset(_MetadataOnlyDataset([]), extraction_mode="adaptive")
    sampler = CellBudgetBatchSampler(dataset, shuffle=shuffle)
    assert list(sampler) == []
    assert len(sampler) == 0
