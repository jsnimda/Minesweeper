from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cell_recognition.data import TorchBoardSample, TorchBoardDataset, collate_boards, make_board_loader
from cell_recognition.dataset import BoardDataset
from cell_recognition.dataset.loader import BoardMetadata
from cell_recognition.labels import SURFACE_IGNORE_INDEX, VISIBLE_CLASSES
from cell_recognition.metrics import VisibleMetricsAccumulator
from cell_recognition.models import IndependentCellCNN
from cell_recognition.training import (
    evaluate_epoch, fit, make_optimizer, seed_training, select_device, train_epoch, visible_cross_entropy,
)

HIDDEN = VISIBLE_CLASSES.index("hidden")
EMPTY = VISIBLE_CLASSES.index("revealed_empty")
ONE = VISIBLE_CLASSES.index("one")
CLASSES = len(VISIBLE_CLASSES)


@pytest.mark.parametrize(("cuda", "mps", "expected"), [
    (True, True, "cuda:1"),
    (False, True, "mps"),
    (False, False, "cpu"),
])
def test_auto_device_selection(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert select_device("auto") == torch.device(expected)


def test_explicit_device_requests_and_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert select_device("cpu") == torch.device("cpu")
    assert select_device("cuda:1") == torch.device("cuda:1")
    with pytest.raises(ValueError, match="CUDA device 2 is unavailable"):
        select_device("cuda:2")
    with pytest.raises(ValueError, match="MPS.*unavailable"):
        select_device("mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert select_device("mps") == torch.device("mps")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA.*unavailable"):
        select_device("cuda")


def _board(sample_id, targets, *, valid=None, split="val", style="microsoft",
           policy="faithful", pitch=2, status="active"):
    visible = np.array(targets, dtype=np.int8)
    rows, columns = visible.shape
    cells = visible.size
    metadata = BoardMetadata(
        {
            "sample_id": sample_id, "split": split,
            "source": {
                "board_id": f"board-{sample_id}", "game_state_id": f"state-{sample_id}",
                "status": status, "rendering": {"style": style},
            },
            "provenance": {"appearance_policy": policy, "pitch_bin": pitch},
        },
        np.arange(columns + 1, dtype=np.float64), np.arange(rows + 1, dtype=np.float64),
        visible, np.full_like(visible, SURFACE_IGNORE_INDEX), np.zeros_like(visible),
        np.zeros_like(visible, dtype=bool),
    )
    images = torch.linspace(0, 1, cells * 3).reshape(cells, 3, 1, 1)
    return TorchBoardSample(
        images, torch.tensor(visible.ravel(), dtype=torch.int64),
        torch.full((cells,), SURFACE_IGNORE_INDEX, dtype=torch.int64),
        torch.zeros(cells, dtype=torch.int64), torch.zeros(cells, dtype=torch.bool),
        torch.ones(cells, dtype=torch.bool) if valid is None else torch.tensor(valid, dtype=torch.bool),
        torch.arange(rows).repeat_interleave(columns), torch.arange(columns).repeat(rows), metadata,
    )


def _model():
    seed_training(42)
    return nn.Sequential(nn.Flatten(), nn.Linear(3, CLASSES))


def test_visible_cross_entropy_selects_only_extraction_valid_cells():
    logits = torch.arange(3 * CLASSES, dtype=torch.float32).reshape(3, CLASSES) / 10
    targets = torch.tensor([HIDDEN, -100, EMPTY])
    mask = torch.tensor([True, False, True])
    loss = visible_cross_entropy(logits, targets, mask)
    expected = F.cross_entropy(logits[mask], targets[mask], reduction="sum")
    assert loss.supervised_cells == 2
    torch.testing.assert_close(loss.loss_sum, expected)
    torch.testing.assert_close(loss.mean, expected / 2)


@pytest.mark.parametrize("logits, targets, mask, message", [
    (torch.zeros(2, CLASSES - 1), torch.zeros(2, dtype=torch.long), torch.ones(2, dtype=torch.bool), "logits"),
    (torch.zeros(2, CLASSES), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, dtype=torch.bool), "targets"),
    (torch.zeros(2, CLASSES), torch.zeros(2, dtype=torch.long), torch.ones(1, dtype=torch.bool), "mask"),
    (torch.zeros(2, CLASSES), torch.zeros(2, dtype=torch.long), torch.zeros(2, dtype=torch.bool), "no extraction-valid"),
    (torch.zeros(2, CLASSES), torch.full((2,), -100), torch.ones(2, dtype=torch.bool), "canonical"),
])
def test_visible_loss_rejects_invalid_supervision(logits, targets, mask, message):
    with pytest.raises(ValueError, match=message):
        visible_cross_entropy(logits, targets, mask)


def test_eval_uses_cell_weighted_loss_independent_of_surface_valid():
    first = collate_boards([_board("a", [[HIDDEN]])])
    second = collate_boards([_board("b", [[EMPTY, EMPTY, EMPTY]], valid=[True, True, False])])
    model = _model()
    with torch.no_grad():
        model[-1].weight.zero_()
        model[-1].bias.copy_(torch.arange(CLASSES, dtype=torch.float32))
        one = F.cross_entropy(model(first.images), first.visible).item()
        two = F.cross_entropy(model(second.images), second.visible).item()
    before = [p.detach().clone() for p in model.parameters()]
    result = evaluate_epoch(model, [first, second], device="cpu")
    assert not model.training
    assert result.mean_loss == pytest.approx((one + 2 * two) / 3)
    assert result.loss_sum == pytest.approx(one + 2 * two)
    assert result.supervised_cells == 3 and result.num_boards == result.num_batches == 2
    assert result.optimizer_updates == 0 and result.last_step_loss is None
    assert [board.sample_id for board in result.board_results] == ["a", "b"]
    for parameter, original in zip(model.parameters(), before, strict=True):
        assert parameter.grad is None
        torch.testing.assert_close(parameter, original)


def test_classification_board_and_stratified_metrics():
    batch = collate_boards([
        _board("a", [[HIDDEN, HIDDEN], [EMPTY, ONE]]),
        _board("b", [[EMPTY, EMPTY]], valid=[True, False]),
        _board("c", [[HIDDEN]], style="windows7", policy="strong", pitch=5, status="new"),
        _board("d", [[HIDDEN]], valid=[False]),
    ])
    accumulator = VisibleMetricsAccumulator(record_boards=True)
    accumulator.update(batch, torch.tensor([HIDDEN, EMPTY, HIDDEN, HIDDEN, EMPTY, HIDDEN, HIDDEN, HIDDEN]))
    result = accumulator.classification()
    expected = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    expected[HIDDEN, HIDDEN] = 2
    expected[HIDDEN, EMPTY] = expected[EMPTY, HIDDEN] = expected[EMPTY, EMPTY] = expected[ONE, HIDDEN] = 1
    np.testing.assert_array_equal(result.confusion, expected)
    assert result.accuracy == 0.5 and result.supported_classes == 3
    hidden = result.per_class[HIDDEN]
    assert hidden.support == 3
    assert (hidden.precision, hidden.recall, hidden.f1) == pytest.approx((0.5, 2 / 3, 4 / 7))
    assert result.per_class[ONE].support == 1 and result.per_class[ONE].recall == 0
    mine = result.per_class[VISIBLE_CLASSES.index("mine")]
    assert (mine.support, mine.precision, mine.recall, mine.f1) == (0, 0, 0, 0)
    assert result.macro_precision == pytest.approx(1 / 3)
    assert result.macro_recall == pytest.approx((2 / 3 + 0.5) / 3)
    assert result.macro_f1 == pytest.approx((4 / 7 + 0.5) / 3)
    assert result.hidden_as_empty.count == result.empty_as_hidden.count == 1
    assert result.hidden_as_empty.support == 3 and result.empty_as_hidden.support == 2
    assert result.hidden_as_empty.rate == pytest.approx(1 / 3)
    assert result.empty_as_hidden.rate == 0.5

    board = accumulator.board_metrics()
    assert (board.boards, board.supervised_cells, board.correct_cells) == (4, 6, 3)
    assert (board.complete_boards, board.incomplete_boards, board.exact_boards) == (2, 2, 1)
    assert board.mean_board_accuracy == 0.75 and board.exact_board_accuracy == 0.5
    records = accumulator.board_results()
    assert [(row.sample_id, row.supervised_cells, row.correct_cells) for row in records] == [
        ("a", 4, 1), ("b", 1, 1), ("c", 1, 1), ("d", 0, 0),
    ]
    assert (records[2].board_id, records[2].game_state_id) == ("board-c", "state-c")

    strata = accumulator.stratified()
    microsoft = strata["style"]["microsoft"]
    assert (microsoft.boards, microsoft.supervised_cells, microsoft.correct_cells) == (3, 5, 2)
    assert microsoft.cell_accuracy == 0.4 and microsoft.exact_board_accuracy == 0
    assert strata["appearance_policy"]["strong"].exact_board_accuracy == 1
    assert strata["pitch_bin"]["5"].boards == strata["status"]["new"].boards == 1
    assert strata["numbered_proportion"]["[20%,30%)"].supervised_cells == 4
    assert strata["numbered_presence"]["no_numbered_cells"].boards == 3


def test_empty_metric_denominators_are_explicit():
    accumulator = VisibleMetricsAccumulator(record_boards=True)
    batch = collate_boards([_board("a", [[HIDDEN]], valid=[False])])
    accumulator.update(batch, torch.tensor([EMPTY]))
    classification = accumulator.classification()
    assert classification.supported_classes == 0
    assert classification.accuracy is classification.macro_f1 is None
    assert classification.hidden_as_empty.rate is classification.empty_as_hidden.rate is None
    board = accumulator.board_metrics()
    assert board.incomplete_boards == 1
    assert board.mean_board_accuracy is board.exact_board_accuracy is None


def test_training_updates_parameters_and_preserves_finite_gradients():
    board = _board("a", [[HIDDEN, EMPTY]], split="train")
    batch = collate_boards([replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous())])
    seed_training(42)
    model = IndependentCellCNN().eval()
    optimizer = make_optimizer(model)
    assert optimizer.defaults["lr"] == 0.001 and optimizer.defaults["weight_decay"] == 0.0001
    before = model.head.bias.detach().clone()
    result = train_epoch(model, [batch], optimizer, device="cpu")
    assert model.training and result.optimizer_updates == 1
    assert result.supervised_cells == 2 and result.last_step_loss == result.mean_loss
    assert not torch.equal(before, model.head.bias)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("failure, message", [
    ("logits", "Nonfinite logits or visible loss"),
    ("gradients", "Nonfinite gradients"),
    ("loss", "Nonfinite logits or visible loss"),
])
def test_nonfinite_training_fails_before_update(failure, message):
    batch = collate_boards([_board("bad", [[HIDDEN, EMPTY]], split="train")])
    model = _model()
    optimizer = make_optimizer(model)
    before = [p.detach().clone() for p in model.parameters()]
    if failure == "logits":
        model[-1].register_forward_hook(lambda _m, _args, out: torch.full_like(out, float("nan")))
    elif failure == "gradients":
        model[-1].weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    else:
        def extreme_logits(_m, _args, out):
            logits = torch.full_like(out, -torch.finfo(out.dtype).max)
            logits[:, ONE] = torch.finfo(out.dtype).max
            return logits

        model[-1].register_forward_hook(extreme_logits)
    with pytest.raises(FloatingPointError, match=message + r".*epoch 7, batch 1 \(train/bad\)"):
        train_epoch(model, [batch], optimizer, device="cpu", epoch=7)
    assert not optimizer.state
    for parameter, original in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(parameter, original)


def test_empty_supervision_reports_sample_context():
    batch = collate_boards([_board("empty", [[HIDDEN]], valid=[False])])
    with pytest.raises(ValueError, match=r"no extraction-valid.*batch 1 \(val/empty\)"):
        evaluate_epoch(_model(), [batch], device="cpu")


def test_fit_advances_sampler_and_records_only_train_and_validation():
    train = collate_boards([_board("a", [[HIDDEN, EMPTY]], split="train")])
    validation = collate_boards([_board("b", [[HIDDEN]])])
    epochs = []

    class TrainingLoader:
        batch_sampler = SimpleNamespace(set_epoch=epochs.append)

        def __iter__(self):
            yield train

    messages = []
    model = _model()
    history = fit(model, TrainingLoader(), [validation], device="cpu", epochs=2, progress=messages.append)
    assert epochs == [0, 1]
    assert [record.epoch for record in history] == [1, 2]
    assert all(record.train.optimizer_updates == 1 for record in history)
    assert all(record.validation.optimizer_updates == 0 for record in history)
    assert [[board.split for board in row.validation.board_results] for row in history] == [["val"], ["val"]]
    assert len(messages) == 2 and not model.training


def test_fit_requires_separate_test_evaluation(completed_dataset):
    dataset = TorchBoardDataset(BoardDataset(completed_dataset[0], "test"))
    test_loader = make_board_loader(dataset)
    with pytest.raises(ValueError, match="evaluate_epoch separately"):
        fit(_model(), [], test_loader, device="cpu", epochs=1)
