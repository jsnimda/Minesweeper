from dataclasses import fields, replace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cell_recognition.data import TorchBoardDataset, collate_boards, rgb_cells_to_tensor
from cell_recognition.dataset import BoardDataset, loader
from cell_recognition.labels import SURFACE_IGNORE_INDEX, VISIBLE_CLASSES
from cell_recognition.models import IndependentCellCNN


@pytest.fixture
def torch_boards(completed_dataset):
    root, _, _, _ = completed_dataset
    return TorchBoardDataset(BoardDataset(root, "train"))


def test_rgb_conversion_preserves_channels_and_scales_bytes():
    rgb = np.array([[[[0, 128, 255], [64, 1, 32]]]], dtype=np.uint8)
    result = rgb_cells_to_tensor(rgb)
    expected = torch.tensor([[[[0.0, 64 / 255]], [[128 / 255, 1 / 255]], [[1.0, 32 / 255]]]])
    assert result.shape == (1, 3, 1, 2)
    assert result.dtype == torch.float32 and result.device.type == "cpu"
    assert result.is_contiguous()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_adapter_loads_and_extracts_only_the_requested_board(completed_dataset, monkeypatch):
    root, _, first, _ = completed_dataset
    load_board = loader._load_board
    extract_cells = loader.extract_cells
    loaded = []
    resolutions = []

    def record_load(directory, metadata):
        loaded.append(metadata.sample_id)
        return load_board(directory, metadata)

    def record_extract(*args, **kwargs):
        resolutions.append((kwargs["output_height"], kwargs["output_width"]))
        return extract_cells(*args, **kwargs)

    monkeypatch.setattr(loader, "_load_board", record_load)
    monkeypatch.setattr(loader, "extract_cells", record_extract)
    dataset = TorchBoardDataset(BoardDataset(root, "train"), output_height=4, output_width=7)
    assert len(dataset) == 2
    assert loaded == resolutions == []

    board = dataset[0]
    assert loaded == ["000000"]
    assert resolutions == [(4, 7)]
    assert board.images.shape == (81, 3, 4, 7)
    assert (board.rows, board.columns) == (9, 9)
    assert board.metadata.annotation == first
    assert (board.metadata.sample_id, board.metadata.split) == ("000000", "train")
    assert board.metadata.board_id == first["source"]["board_id"]
    assert board.metadata.game_state_id == first["source"]["game_state_id"]
    assert board.row_indices.dtype == board.column_indices.dtype == torch.int64
    torch.testing.assert_close(board.row_indices, torch.arange(9).repeat_interleave(9))
    torch.testing.assert_close(board.column_indices, torch.arange(9).repeat(9))

    for name in ("visible", "surface", "content"):
        target = getattr(board, name)
        assert target.dtype == torch.int64
        torch.testing.assert_close(target, torch.tensor(getattr(board.metadata, name).ravel(), dtype=torch.int64))
    assert board.surface[1].item() == SURFACE_IGNORE_INDEX
    assert board.visible[1].item() == 10
    assert board.content[1].item() == 9
    assert board.surface_valid.dtype == board.extraction_valid.dtype == torch.bool
    assert not board.surface_valid[1] and board.extraction_valid.all()

    dataset[0]
    assert loaded == ["000000", "000000"]
    assert resolutions == [(4, 7), (4, 7)]


def test_single_board_packs_every_slot_and_preserves_both_masks(torch_boards):
    board = torch_boards[0]
    extraction_valid = board.extraction_valid.clone()
    extraction_valid[0] = False
    batch = collate_boards([replace(board, extraction_valid=extraction_valid)])

    assert batch.num_boards == 1 and batch.num_cells == 81
    torch.testing.assert_close(batch.board_offsets, torch.tensor([0, 81]))
    torch.testing.assert_close(batch.board_shapes, torch.tensor([[9, 9]]))
    torch.testing.assert_close(batch.board_indices, torch.zeros(81, dtype=torch.int64))
    torch.testing.assert_close(batch.images, board.images)
    torch.testing.assert_close(batch.surface_valid, board.surface_valid)
    torch.testing.assert_close(batch.extraction_valid, extraction_valid)
    assert not batch.reconstruct_board(batch.extraction_valid, 0)[0, 0]
    assert batch.reconstruct_board(batch.visible, 0)[0, 0] == board.visible[0]


def test_variable_size_batch_preserves_order_alignment_and_device_dtypes(torch_boards):
    boards = [torch_boards[1], torch_boards[0]]
    batch = collate_boards(boards)
    assert batch.num_boards == 2 and batch.num_cells == 111
    assert batch.images.shape == (111, 3, 32, 32)
    assert [metadata.sample_id for metadata in batch.metadata] == ["000001", "000000"]
    torch.testing.assert_close(batch.board_shapes, torch.tensor([[5, 6], [9, 9]]))
    torch.testing.assert_close(batch.board_offsets, torch.tensor([0, 30, 111]))
    torch.testing.assert_close(batch.board_indices, torch.tensor([0] * 30 + [1] * 81))
    assert batch.board_slice(0) == slice(0, 30)
    assert batch.board_slice(1) == slice(30, 111)
    for index, board in enumerate(boards):
        assert batch.metadata[index] is board.metadata
        for field in fields(board):
            original = getattr(board, field.name)
            if isinstance(original, torch.Tensor):
                packed = getattr(batch, field.name)[batch.board_slice(index)]
                torch.testing.assert_close(packed, original)

    features = torch.arange(111 * 2 * 3).reshape(111, 2, 3)
    grid = batch.reconstruct_board(features, 0)
    assert grid.shape == (5, 6, 2, 3)
    torch.testing.assert_close(grid[1, 2], features[8])
    with pytest.raises(IndexError, match="out of range"):
        batch.board_slice(2)
    with pytest.raises(ValueError, match="111 packed cells"):
        batch.reconstruct_board(features[:-1], 0)

    moved = batch.to("cpu")
    assert moved.metadata is batch.metadata
    for field in fields(batch):
        original = getattr(batch, field.name)
        if isinstance(original, torch.Tensor):
            moved_tensor = getattr(moved, field.name)
            assert moved_tensor.device.type == "cpu"
            torch.testing.assert_close(moved_tensor, original)


def test_collator_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        collate_boards([])


@pytest.mark.parametrize(("field", "change", "message"), [
    ("images", lambda x: x[:, :1], "expected images"),
    ("images", lambda x: x[:-1], "board dimensions"),
    ("visible", lambda x: x[:-1], "visible must have shape"),
    ("surface_valid", lambda x: x[:-1], "surface_valid must have shape"),
    ("extraction_valid", lambda x: x.long(), "extraction_valid must be a CPU torch.bool"),
    ("row_indices", lambda x: x.flip(0), "row-major order"),
    ("column_indices", lambda x: x.flip(0), "row-major order"),
])
def test_collator_rejects_inconsistent_board(torch_boards, field, change, message):
    board = torch_boards[0]
    invalid = replace(board, **{field: change(getattr(board, field))})
    with pytest.raises(ValueError, match=message):
        collate_boards([invalid])


def test_collator_rejects_mixed_resolutions(torch_boards):
    first, second = torch_boards[0], torch_boards[1]
    second = replace(second, images=second.images[:, :, :, :16])
    with pytest.raises(ValueError, match="same extraction resolution"):
        collate_boards([first, second])


def test_dataloader_and_independent_model_use_packed_images(torch_boards):
    evaluation = DataLoader(torch_boards, batch_size=1, shuffle=False, collate_fn=collate_boards)
    assert [batch.metadata[0].sample_id for batch in evaluation] == ["000000", "000001"]

    training = DataLoader(
        torch_boards, batch_size=2, shuffle=True, collate_fn=collate_boards,
        generator=torch.Generator().manual_seed(3),
    )
    batch = next(iter(training))
    assert {metadata.sample_id for metadata in batch.metadata} == {"000000", "000001"}
    assert batch.num_cells == 111
    model = IndependentCellCNN().eval()
    with torch.inference_mode():
        logits = model(batch.images)
    assert logits.shape == (111, len(VISIBLE_CLASSES))
    assert torch.isfinite(logits).all()
    for index, metadata in enumerate(batch.metadata):
        assert batch.reconstruct_board(logits, index).shape == (
            metadata.rows, metadata.columns, len(VISIBLE_CLASSES),
        )
