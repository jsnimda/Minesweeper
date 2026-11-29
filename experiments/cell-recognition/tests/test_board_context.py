from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from cell_recognition.data import TorchBoardSample, collate_boards
from cell_recognition.decoding import decode_visible
from cell_recognition.labels import SURFACE_IGNORE_INDEX
from cell_recognition.losses import dual_head_cross_entropy
from cell_recognition.models import (BoardContextNet, CellEncoder, DualHeadCellCNN,
                                     DualHeadOutput, board_statistics)


def make_board(name, rows, columns, *, seed=0):
    n = rows * columns
    metadata = SimpleNamespace(rows=rows, columns=columns, split="train", sample_id=name)
    return TorchBoardSample(
        images=torch.rand((n, 3, 32, 32), generator=torch.Generator().manual_seed(seed)),
        visible=torch.zeros(n, dtype=torch.long), surface=torch.ones(n, dtype=torch.long),
        content=torch.zeros(n, dtype=torch.long), surface_valid=torch.ones(n, dtype=torch.bool),
        extraction_valid=torch.ones(n, dtype=torch.bool),
        row_indices=torch.arange(rows).repeat_interleave(columns),
        column_indices=torch.arange(columns).repeat(rows), metadata=metadata,
    )


def forward(model, batch):
    return model(batch.images, batch.board_offsets, batch.extraction_valid)


def test_pooling_population_statistics_mask_and_independent_boards():
    x = torch.tensor([[1., 2.], [3., 4.], [999., -999.], [5., 7.], [5., 7.]], requires_grad=True)
    offsets = torch.tensor([0, 3, 5])
    mask = torch.tensor([True, True, False, True, True])
    result = board_statistics(x, offsets, mask)
    torch.testing.assert_close(result, torch.tensor([[2., 3., 1., 1.], [5., 7., 0., 0.]]))
    result.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.equal(x.grad[2], torch.zeros(2))
    assert (x.grad[[1, 3, 4]] != 0).any(dim=1).all()


def test_singleton_and_zero_variance_gradients_are_finite():
    x = torch.tensor([[2., 3.], [2., 5.], [2., 5.]], requires_grad=True)
    stats = board_statistics(x, torch.tensor([0, 1, 3]), torch.ones(3, dtype=torch.bool))
    torch.testing.assert_close(stats, torch.tensor([[2., 3., 0., 0.], [2., 5., 0., 0.]]))
    stats[:, 2:].sum().backward()
    assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad) == 0


def test_pooling_permutation_invalid_values_and_cross_board_gradients():
    x = torch.tensor([[1., 3.], [3., 7.], [100., 200.], [4., 8.]], requires_grad=True)
    offsets = torch.tensor([0, 3, 4])
    mask = torch.tensor([True, True, False, True])
    result = board_statistics(x, offsets, mask)
    permutation = torch.tensor([2, 0, 1, 3])
    changed = x.detach().clone()
    changed[2] = torch.tensor([-1000., 1000.])
    torch.testing.assert_close(board_statistics(x[permutation], offsets, mask[permutation]), result)
    torch.testing.assert_close(board_statistics(changed, offsets, mask), result)
    result[0, 0].backward()
    torch.testing.assert_close(x.grad[:, 0], torch.tensor([0.5, 0.5, 0., 0.]))


@pytest.mark.parametrize("offsets, mask, message", [
    (torch.tensor([0, 1, 3]), torch.tensor([True, False, False]), "Board 1.*1:3"),
    (torch.tensor([0, 0, 3]), torch.ones(3, dtype=torch.bool), "strictly increase"),
    (torch.tensor([1, 3]), torch.ones(3, dtype=torch.bool), "start at zero"),
    (torch.tensor([0, 2]), torch.ones(3, dtype=torch.bool), "end at N"),
    (torch.tensor([0., 3.]), torch.ones(3, dtype=torch.bool), "int64"),
    (torch.tensor([0, 3]), torch.ones(2, dtype=torch.bool), "mask"),
    (torch.tensor([0, 3]), torch.ones(3, dtype=torch.long), "mask"),
])
def test_invalid_grouping_rejected(offsets, mask, message):
    with pytest.raises(ValueError, match=message):
        board_statistics(torch.ones(3, 2), offsets, mask)


def test_model_architecture_shapes_counts_and_compatibility():
    model = BoardContextNet()
    count = lambda module: sum(p.numel() for p in module.parameters())
    assert isinstance(model.encoder, CellEncoder)
    assert str(model.encoder) == str(DualHeadCellCNN().encoder)
    assert tuple(count(m) for m in (model.encoder, model.context_projection, model.surface_head,
                                    model.content_head, model)) == (137680, 8256, 258, 1806, 148000)
    first, second = make_board("a", 1, 2), make_board("b", 2, 2, seed=1)
    batch = collate_boards([first, second])
    output = forward(model, batch)
    assert isinstance(output, DualHeadOutput)
    assert output.surface_logits.shape == (6, 2) and output.content_logits.shape == (6, 14)
    assert all(torch.isfinite(value).all() for value in output)
    assert forward(model, collate_boards([first])).surface_logits.shape == (2, 2)
    loss = dual_head_cross_entropy(output, batch.surface, batch.content, batch.surface_valid, batch.extraction_valid)
    decoded = decode_visible(output)
    assert torch.isfinite(loss.loss)
    assert batch.reconstruct_board(decoded.visible_predictions, 1).shape == (2, 2)
    assert batch.reconstruct_board(output.content_logits, 0).shape == (1, 2, 14)
    loss.loss.backward()
    for module in (model.encoder, model.context_projection, model.surface_head, model.content_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_model_rejects_board_without_valid_evidence():
    batch = collate_boards([make_board("valid", 1, 1), make_board("empty", 1, 2)])
    mask = torch.tensor([True, False, False])
    with pytest.raises(ValueError, match="Board 1.*1:3"):
        BoardContextNet()(batch.images, batch.board_offsets, mask)


@pytest.mark.parametrize("images, error", [(torch.zeros(3, 32, 32), ValueError),
                                            (torch.zeros(1, 1, 32, 32), ValueError),
                                            (torch.zeros(1, 3, 32, 32, dtype=torch.uint8), TypeError)])
def test_input_validation(images, error):
    with pytest.raises(error):
        BoardContextNet()(images, torch.tensor([0, 1]), torch.tensor([True]))


def test_board_independence_order_and_within_board_permutation():
    model = BoardContextNet().eval()
    a, b = make_board("a", 1, 3), make_board("b", 2, 2, seed=2)
    a = replace(a, extraction_valid=torch.tensor([True, True, False]),
                surface=torch.tensor([SURFACE_IGNORE_INDEX, 1, 1]),
                surface_valid=torch.tensor([False, True, True]))
    ab, ba, alone = collate_boards([a, b]), collate_boards([b, a]), collate_boards([a])
    permutation = torch.tensor([1, 2, 0])
    with torch.no_grad():
        out_ab, out_ba, out_a = forward(model, ab), forward(model, ba), forward(model, alone)
        modified_b = replace(b, images=1 - b.images)
        out_modified = forward(model, collate_boards([a, modified_b]))
        out_perm = model(a.images[permutation], torch.tensor([0, 3]), a.extraction_valid[permutation])
        altered = a.images.clone(); altered[2] = 1 - altered[2]
        out_invalid = model(altered, torch.tensor([0, 3]), a.extraction_valid)
    for i in range(2):
        torch.testing.assert_close(out_ab[i][:3], out_a[i], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out_ba[i][-3:], out_a[i], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out_modified[i][:3], out_a[i], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out_perm[i], out_a[i][permutation], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out_invalid[i][:2], out_a[i][:2], rtol=1e-5, atol=1e-6)


class PixelEncoder(nn.Module):
    embedding_dim = 64
    def forward(self, x):
        return x[:, 0, 0, 0, None].expand(-1, 64)


def controlled_model():
    model = BoardContextNet()
    model.encoder = PixelEncoder()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.context_projection[0].weight[0, 0] = 1
        model.context_projection[0].bias[0] = 1
        model.surface_head.weight[0, 64] = 1
    return model


def test_controlled_context_dependence_and_cross_cell_gradients():
    model = controlled_model()
    images = torch.zeros(5, 3, 32, 32, requires_grad=True)
    offsets = torch.tensor([0, 3, 5])
    valid = torch.tensor([True, True, False, True, True])
    result = model(images, offsets, valid)
    result.surface_logits[0, 0].backward()
    assert images.grad[1, 0, 0, 0].item() > 0
    assert torch.count_nonzero(images.grad[2:]) == 0
    changed = images.detach().clone()
    changed[1, 0, 0, 0] = 1
    with torch.no_grad():
        assert model(changed, offsets, valid).surface_logits[0, 0] > result.surface_logits[0, 0]
    # Valid evidence with ignored surface supervision is still pooled.
    example = make_board("ignored", 1, 2)
    example = replace(example, images=changed[:2], surface_valid=torch.tensor([True, False]),
                      surface=torch.tensor([1, SURFACE_IGNORE_INDEX]))
    batch = collate_boards([example])
    with torch.no_grad():
        assert forward(model, batch).surface_logits[0, 0] > 1
