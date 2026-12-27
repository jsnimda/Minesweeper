import pytest
import torch

from cell_recognition.models import (
    BoardConditionedComparison, DirectRGBComparison, SharedSpatialComparison,
)


@pytest.mark.parametrize("architecture", [DirectRGBComparison, SharedSpatialComparison,
                                          BoardConditionedComparison])
@pytest.mark.parametrize("height,width", [(8, 8), (16, 16), (24, 24), (32, 32), (9, 17), (31, 8)])
def test_pairs(architecture, height, width):
    model = architecture()
    first, second = torch.rand(2, 3, height, width), torch.rand(2, 3, height, width)
    logits = model(first, second)
    assert logits.shape == (2,)
    assert logits.isfinite().all()
    logits.sum().backward()
    for name, parameter in model.named_parameters():
        if not name.startswith("board_encoder"):
            assert parameter.grad is not None and parameter.grad.isfinite().all()
    with pytest.raises(ValueError):
        model(first, second[:1])


def test_shared_encoder():
    model = SharedSpatialComparison()
    first, second = torch.rand(2, 3, 13, 19), torch.rand(2, 3, 13, 19)
    encoded = model.encode_cells(first), model.encode_cells(second)
    assert encoded[0].shape == (2, 8, 13, 19)
    assert model.encode_pairs(*encoded).shape == (2, 64)
    torch.testing.assert_close(model(first, second), model.compare_encoded(*encoded))
    assert model.cell_encoder[0].weight is not BoardConditionedComparison().cell_encoder[0].weight


@pytest.mark.parametrize("rows,columns", [(1, 1), (1, 7), (5, 1), (3, 4)])
def test_board(rows, columns):
    model = BoardConditionedComparison()
    cells = torch.rand(rows * columns, 3, 11, 15)
    valid = torch.ones(len(cells), dtype=torch.bool)
    board = (cells, rows, columns, valid)
    features = model.encode_board(*board)
    assert features.shape == (1, 32)
    pair = torch.rand(3, 3, 8, 8), torch.rand(3, 3, 8, 8)
    torch.testing.assert_close(model(*pair, board=board), model(*pair, features))
    torch.testing.assert_close(model(*pair, features), model.compare_encoded(
        model.encode_cells(pair[0]), model.encode_cells(pair[1]), features))


def test_validity_and_gradients():
    model = BoardConditionedComparison()
    # Keep every ReLU active so the gradient checks are independent of initialization.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)
    cells = torch.ones(6, 3, 9, 13, requires_grad=True)
    valid = torch.tensor([True, False, True, True, False, True])
    features = model.encode_board(cells, 2, 3, valid)
    changed = cells.detach().clone()
    changed[~valid] = torch.nan
    torch.testing.assert_close(features, model.encode_board(changed, 2, 3, valid))
    with pytest.raises(ValueError):
        model.encode_board(cells, 2, 3, ~torch.ones_like(valid))
    with pytest.raises(ValueError):
        model.encode_board(cells, 2, 3, valid.float())
    pairs = torch.ones(2, 3, 8, 8, requires_grad=True)
    model(pairs, pairs.flip(0), features).sum().backward()
    assert cells.grad.isfinite().all() and pairs.grad.isfinite().all()
    assert cells.grad[~valid].count_nonzero() == 0
    assert cells.grad[valid].count_nonzero() and pairs.grad.count_nonzero()
    for module in (model.cell_encoder, model.pair_encoder, model.board_encoder):
        assert all(p.grad.isfinite().all() and p.grad.count_nonzero() for p in module.parameters())


def test_invalid_position_blocks_intermediate_board_activations():
    model = BoardConditionedComparison()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.cell_encoder[0].weight[0, 0, 1, 1] = 1
        # Shift the left cell's signal right, then shift it back.
        model.board_encoder[0].weight[0, 0, 1, 0] = 1
        model.board_encoder[2].weight[0, 0, 1, 2] = 1
        cells = torch.ones(2, 3, 8, 8)
        observed = model.encode_board(cells, 1, 2, torch.tensor([True, True]))
        masked = model.encode_board(cells, 1, 2, torch.tensor([True, False]))
    # The return signal lands on the valid cell, so masking only the final grid fails.
    assert observed[0, 0] == 0.5
    torch.testing.assert_close(masked, torch.zeros_like(masked))


def test_context_alignment_and_bypass():
    model = BoardConditionedComparison()
    cells = torch.rand(3, 3, 8, 8)
    boards = torch.rand(2, 32)
    indices = [1, 0, 1]
    expected = torch.cat([model(cells[i:i+1], cells[i:i+1], boards[j:j+1])
                          for i, j in enumerate(indices)])
    torch.testing.assert_close(model(cells, cells, boards[indices]), expected)
    with pytest.raises(ValueError):
        model(cells, cells, boards)
    def unexpected(*args):
        pytest.fail("Board encoder ran without context")
    model.board_encoder.register_forward_pre_hook(unexpected)
    pairs = model.encode_pairs(model.encode_cells(cells), model.encode_cells(cells))
    expected = model.classifier(torch.cat((pairs, torch.zeros(3, 33)), dim=1)).squeeze(1)
    torch.testing.assert_close(model(cells, cells), expected)


@pytest.mark.parametrize("architecture,count", [(DirectRGBComparison, 26129),
                                                 (SharedSpatialComparison, 25473),
                                                 (BoardConditionedComparison, 35793)])
def test_state_dict(architecture, count, tmp_path):
    model = architecture()
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == count
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    restored = architecture()
    restored.load_state_dict(torch.load(path, weights_only=True))
    cells = torch.rand(2, 3, 8, 8)
    kwargs = {}
    if architecture is BoardConditionedComparison:
        kwargs["board"] = (cells, 1, 2, torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(model(cells, cells, **kwargs), restored(cells, cells, **kwargs))
