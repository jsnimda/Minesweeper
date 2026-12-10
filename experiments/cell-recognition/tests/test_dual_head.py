import pytest
import torch
from torch.nn import functional as F

from cell_recognition.decoding import decode_visible
from cell_recognition.labels import (CONTENT_CLASSES, SURFACE_CLASSES, SURFACE_IGNORE_INDEX,
                                     VISIBLE_CLASSES, encode_cell_targets, valid_surface_content_pairs)
from cell_recognition.losses import dual_head_cross_entropy
from cell_recognition.models import CellEncoder, DualHeadCellCNN, DualHeadOutput, IndependentCellCNN


def test_model_counts_shapes_independence_and_gradients():
    model = DualHeadCellCNN()
    assert isinstance(model.encoder, CellEncoder)
    assert str(model.encoder) == str(IndependentCellCNN().encoder)
    count = lambda module: sum(p.numel() for p in module.parameters())
    assert (count(model.encoder), count(model.surface_head), count(model.content_head), count(model)) == (137680, 130, 975, 138785)
    cells = torch.rand(3, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    output = model(cells)
    assert output.surface_logits.shape == (3, 2) and output.content_logits.shape == (3, 15)
    assert all(torch.isfinite(x).all() for x in output)
    single = [model(x) for x in cells.split(1)]
    permutation = torch.tensor([2, 0, 1])
    permuted = model(cells[permutation])
    for i in range(2):
        torch.testing.assert_close(output[i], torch.cat([x[i] for x in single]), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(permuted[i], output[i][permutation], rtol=1e-5, atol=1e-6)
    (output.surface_logits.sum() + output.content_logits.sum()).backward()
    for module in (model.encoder, model.surface_head, model.content_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


@pytest.mark.parametrize('x, error', [(torch.zeros(3, 32, 32), ValueError),
                                    (torch.zeros(1, 1, 32, 32), ValueError),
                                    (torch.zeros(1, 3, 32, 32, dtype=torch.uint8), TypeError)])
def test_model_input_validation(x, error):
    with pytest.raises(error):
        DualHeadCellCNN()(x)


def test_loss_masks_sums_and_gradients():
    s = torch.tensor([[1., 2.], [2., 1.], [0., 0.]], requires_grad=True)
    c = torch.arange(45, dtype=torch.float32).reshape(3, 15).requires_grad_()
    surface = torch.tensor([1, SURFACE_IGNORE_INDEX, 999])
    content = torch.tensor([2, 3, 999])
    result = dual_head_cross_entropy(DualHeadOutput(s, c), surface, content,
                                     torch.tensor([True, False, True]), torch.tensor([True, True, False]))
    expected_s = F.cross_entropy(s[:1], surface[:1], reduction='sum')
    expected_c = F.cross_entropy(c[:2], content[:2], reduction='sum')
    assert (result.surface_count, result.content_count) == (1, 2)
    torch.testing.assert_close(result.surface_loss_sum, expected_s)
    torch.testing.assert_close(result.content_loss_sum, expected_c)
    torch.testing.assert_close(result.loss, expected_s + expected_c / 2)
    result.loss.backward()
    assert s.grad[0].abs().sum() > 0 and s.grad[1:].abs().sum() == 0
    assert c.grad[:2].abs().sum() > 0 and c.grad[2].abs().sum() == 0


def test_loss_empty_and_invalid():
    output = DualHeadOutput(torch.zeros(2, 2, requires_grad=True), torch.zeros(2, 15, requires_grad=True))
    targets = torch.full((2,), -1, dtype=torch.long)
    valid = torch.ones(2, dtype=torch.bool)
    result = dual_head_cross_entropy(output, targets, torch.zeros(2, dtype=torch.long), ~valid, valid)
    assert result.surface_loss is None and result.surface_count == 0 and result.surface_loss_sum.item() == 0
    result.loss.backward()
    assert output.content_logits.grad is not None
    with pytest.raises(ValueError, match='no extraction-valid'):
        dual_head_cross_entropy(output, targets, targets, ~valid, ~valid)
    with pytest.raises(ValueError):
        dual_head_cross_entropy(output, targets, targets, valid[:1], valid)
    with pytest.raises(ValueError):
        dual_head_cross_entropy(output, targets, targets, valid, valid)
    with pytest.raises(ValueError):
        dual_head_cross_entropy(DualHeadOutput(output[0], output[1][:, :13]), targets, targets, valid, valid)


def test_mapping_agrees_with_encoder_and_every_pair():
    encoded = encode_cell_targets([list(range(len(VISIBLE_CLASSES)))])
    pairs = valid_surface_content_pairs()
    for visible, combinations in enumerate(pairs):
        assert all(c == encoded.content[0, visible] for _, c in combinations)
        if encoded.surface[0, visible] == SURFACE_IGNORE_INDEX:
            assert {s for s, _ in combinations} == {0, 1}
        else:
            assert combinations == ((encoded.surface[0, visible], encoded.content[0, visible]),)
        for surface, content in combinations:
            s = torch.full((1, 2), -40.); s[0, surface] = 40
            c = torch.full((1, 15), -40.); c[0, content] = 40
            assert decode_visible(DualHeadOutput(s, c)).visible_predictions.item() == visible


def test_decoder_probabilities_invalid_argmax_and_extremes():
    # Unrevealed wins surface, while a digit wins content: that pair is invalid.
    s = torch.tensor([[0.6, 0.4]], dtype=torch.float64).log()
    c = torch.tensor([[0.10, 0.50] + [0.01] * 7 + [0.15, 0.08, 0.01, 0.02, 0.02, 0.03]], dtype=torch.float64)
    c = c / c.sum(dim=-1, keepdim=True)
    result = decode_visible(DualHeadOutput(s, c.log()))
    scores = result.visible_scores[0]
    torch.testing.assert_close(scores[VISIBLE_CLASSES.index('hidden')], s.exp()[0, 0] * c[0, 0])
    torch.testing.assert_close(scores[VISIBLE_CLASSES.index('revealed_empty')], s.exp()[0, 1] * c[0, 0])
    torch.testing.assert_close(scores[VISIBLE_CLASSES.index('one')], s.exp()[0, 1] * c[0, 1])
    torch.testing.assert_close(scores[VISIBLE_CLASSES.index('flag')], s.exp()[0, 0] * c[0, CONTENT_CLASSES.index('flag')])
    assert result.visible_predictions.item() == VISIBLE_CLASSES.index('one')
    assert (scores >= 0).all()
    torch.testing.assert_close(scores.sum(), result.valid_mass[0])
    torch.testing.assert_close(result.valid_mass + result.invalid_mass, torch.ones(1, dtype=torch.float64))
    torch.testing.assert_close(result.conditional_visible_probabilities.sum(-1), torch.ones(1, dtype=torch.float64))
    extreme = decode_visible(DualHeadOutput(torch.tensor([[1000., -1000.], [-1000., 1000.]]),
                                            torch.tensor([[-1000., 1000.] + [-1000.] * 13] * 2)))
    assert torch.isfinite(extreme.conditional_visible_probabilities).all()
    torch.testing.assert_close(extreme.conditional_visible_probabilities.sum(-1), torch.ones(2, dtype=torch.float64))
    with pytest.raises(ValueError, match='finite'):
        decode_visible(DualHeadOutput(torch.tensor([[float('nan'), 0.]]), torch.zeros(1, 15)))


def test_flag_and_flag_on_mine_scores_are_surface_specific():
    from cell_recognition.labels import valid_surface_content_pairs

    pairs = valid_surface_content_pairs()
    assert len(pairs) == 16 and sum(map(len, pairs)) == 16
    s = torch.tensor([[.9, .1], [.1, .9]], dtype=torch.float64)
    c = torch.ones((2, len(CONTENT_CLASSES)), dtype=torch.float64)
    c[:, 9] = c[:, 14] = 50
    c /= c.sum(dim=-1, keepdim=True)
    result = decode_visible(DualHeadOutput(s.log(), c.log()))
    torch.testing.assert_close(result.visible_scores[:, 10], s[:, 0] * c[:, 9])
    torch.testing.assert_close(result.visible_scores[:, 15], s[:, 1] * c[:, 14])
    assert result.visible_predictions.tolist() == [10, 15]
