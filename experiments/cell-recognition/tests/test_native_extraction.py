"""Regression coverage for device extraction and native-board training."""

import numpy as np
import pytest
import torch

from cell_recognition.data import NativeBoardDataset, collate_native_boards, make_board_loader, prepare_native_batch
from cell_recognition.dataset import BoardDataset
from cell_recognition.extraction import extract_cells
from cell_recognition.models import BoardContextNet, DualHeadCellCNN, IndependentCellCNN
from cell_recognition.torch_extraction import extract_cells_torch
from cell_recognition.training import detailed_predictions, evaluate_epoch, make_optimizer, train_epoch


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'mps'])
@pytest.mark.parametrize('x,y,h,w', [
    ([0, 4, 8], [0, 3, 6], 3, 4),
    ([0, 1.25, 8], [0, 2.75, 6], 7, 9),
    ([0, 3.2, 8], [0, 2.3, 6], 1, 1),
    ([-2, 0, 2.4, 8, 10], [-1, 0, 5, 6, 7], 4, 2),
    ([-4, -1], [-4, -1], 2, 2),
])
def test_production_extraction_matches_reference(device, x, y, h, w):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    if device == 'mps' and not torch.backends.mps.is_available(): pytest.skip('MPS unavailable')
    image = np.random.default_rng(382).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    reference = extract_cells(image, x, y, output_height=h, output_width=w)
    result = extract_cells_torch(torch.from_numpy(image).to(device), x, y, output_height=h, output_width=w)
    assert result.images.device.type == device
    np.testing.assert_array_equal(result.valid.cpu().numpy(), reference.valid)
    assert result.source_rectangles.dtype == np.float64
    np.testing.assert_array_equal(result.source_rectangles, reference.source_rectangles)
    actual = result.images.cpu().numpy()
    assert not actual[~reference.valid].any()
    diff = np.abs(actual.astype(np.int16) - reference.images.astype(np.int16))
    assert diff.max(initial=0) <= 1
    if (h, w) == (3, 4): np.testing.assert_array_equal(actual, reference.images)


def test_native_packing_preserves_boards_labels_and_order(completed_dataset):
    source = BoardDataset(completed_dataset[0], 'train')
    dataset = NativeBoardDataset(source)
    batch, = make_board_loader(dataset, cell_budget=111, shuffle=False)
    packed = prepare_native_batch(batch, 'cpu')
    assert packed.board_offsets.tolist() == [0, 81, 111]
    assert packed.board_shapes.tolist() == [[9, 9], [5, 6]]
    assert packed.images.shape == (111, 3, 32, 32)
    assert packed.images.is_contiguous() and packed.images.dtype == torch.float32
    for index in range(2):
        board = source[index]
        interval = packed.board_slice(index)
        np.testing.assert_array_equal(packed.visible[interval].numpy(), board.metadata.visible.ravel())
        np.testing.assert_array_equal(packed.surface[interval].numpy(), board.metadata.surface.ravel())
        np.testing.assert_array_equal(packed.content[interval].numpy(), board.metadata.content.ravel())
        np.testing.assert_array_equal(packed.surface_valid[interval].numpy(), board.metadata.surface_valid.ravel())
        assert packed.extraction_valid[interval].all()
        assert packed.metadata[index].sample_id == board.metadata.sample_id
        np.testing.assert_array_equal(packed.row_indices[interval].numpy(), np.repeat(np.arange(board.metadata.rows), board.metadata.columns))
        np.testing.assert_array_equal(packed.column_indices[interval].numpy(), np.tile(np.arange(board.metadata.columns), board.metadata.rows))
        reference = board.extract().flatten().images
        actual = (packed.images[interval].permute(0, 2, 3, 1) * 255).round().byte().numpy()
        assert np.abs(actual.astype(np.int16) - reference.astype(np.int16)).max() <= 1
    oversized = list(make_board_loader(dataset, cell_budget=20, shuffle=False))
    assert [b.num_cells for b in oversized] == [81, 30]
    assert [prepare_native_batch(b, 'cpu').board_offsets.tolist() for b in oversized] == [[0, 81], [0, 30]]


@pytest.mark.parametrize('architecture', [IndependentCellCNN, DualHeadCellCNN, BoardContextNet])
def test_native_training_validation_detailed_predictions_and_comparison(completed_dataset, architecture):
    from cell_recognition.comparison import ComparisonCollector, compare_predictions
    source = BoardDataset(completed_dataset[0], 'train')
    dataset = NativeBoardDataset(source)
    batch = collate_native_boards([dataset[0], dataset[1]])
    model = architecture()
    observed = []
    if architecture is BoardContextNet:
        model.register_forward_pre_hook(lambda _model, args: observed.append(args[1].tolist()))
    trained = train_epoch(model, [batch], make_optimizer(model), device='cpu')
    assert trained.num_boards == 2 and trained.supervised_cells == 111
    collector = ComparisonCollector()
    model.eval()
    evaluated = evaluate_epoch(model, [batch], device='cpu', predictions_callback=collector)
    details = detailed_predictions(model, batch, device='cpu')
    assert evaluated.num_boards == 2 and details.visible.shape == (111,)
    assert compare_predictions(collector.boards, collector.boards).both_correct == sum(
        (b.predictions == b.targets)[b.valid].sum() for b in collector.boards)
    assert torch.equal(details.visible, torch.from_numpy(np.concatenate([b.predictions for b in collector.boards])).long())
    if observed: assert all(offsets == [0, 81, 111] for offsets in observed)


def test_loader_does_not_extract_before_main_process(completed_dataset, monkeypatch):
    from cell_recognition.data import native
    source = BoardDataset(completed_dataset[0], 'train')
    calls = []
    original = native.extract_cells_torch
    def record(*args, **kwargs):
        calls.append(args[0].device.type)
        return original(*args, **kwargs)
    monkeypatch.setattr(native, 'extract_cells_torch', record)
    loader = make_board_loader(NativeBoardDataset(source), cell_budget=111, shuffle=False, workers=0)
    batch, = loader
    assert not calls
    prepare_native_batch(batch, 'cpu')
    assert calls == ['cpu', 'cpu']
