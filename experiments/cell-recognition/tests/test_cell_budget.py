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
