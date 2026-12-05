from copy import deepcopy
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
from cell_recognition.metrics import VisibleMetricsAccumulator, _strata
from cell_recognition.comparison import ComparisonCollector, compare_predictions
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
            "schema_version": 2, "sample_id": sample_id, "split": split,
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


def _schema3_board(sample_id="s3", *, appearance="mixed", pitch=(12., 20.)):
    board = _board(sample_id, [[HIDDEN, EMPTY, ONE]], valid=[True, True, False])
    annotation = deepcopy(board.metadata.annotation)
    annotation["schema_version"] = 3
    annotation["provenance"] = {
        "sampling": {"games": [{"appearance": {"appearance_mode": appearance}}]},
        "final_pitch": list(pitch),
    }
    return replace(board, metadata=replace(board.metadata, annotation=annotation))


@pytest.mark.parametrize("pitch,expected", [
    (7.999, "<8 px"), (8., "[8, 12) px"), (11.999, "[8, 12) px"),
    (12., "[12, 20) px"), (19.999, "[12, 20) px"),
    (20., "[20, 32) px"), (31.999, "[20, 32) px"),
    (32., "[32, 48) px"), (47.999, "[32, 48) px"), (48., "≥48 px"),
])
@pytest.mark.parametrize("appearance", ["default", "mixed"])
def test_schema3_pitch_boundaries_use_smaller_axis(pitch, expected, appearance):
    first = _schema3_board(appearance=appearance, pitch=(100., pitch))
    second = _schema3_board(appearance=appearance, pitch=(pitch, 100.))
    for board in (first, second):
        groups = _strata(board.metadata)
        assert groups["appearance_mode"] == appearance
        assert groups["actual_pitch_range_px"] == expected
        assert "pitch_bin" not in groups and "appearance_policy" not in groups
        assert groups["status"] == "active" and groups["style"] == "microsoft"
        assert groups["numbered_presence"] == "has_numbered_cells"


@pytest.mark.parametrize("version", [1, 2])
def test_historical_strata_keep_original_names(version):
    board = _board("old", [[HIDDEN]], policy="strong", pitch=5)
    board.metadata.annotation["schema_version"] = version
    groups = _strata(board.metadata)
    assert groups["appearance_policy"] == "strong" and groups["pitch_bin"] == "5"
    assert "actual_pitch_range_px" not in groups and "appearance_mode" not in groups


def test_schema3_does_not_hide_missing_or_invalid_metadata():
    board = _schema3_board()
    del board.metadata.annotation["provenance"]["final_pitch"]
    with pytest.raises(KeyError, match="final_pitch"):
        _strata(board.metadata)
    board = _schema3_board()
    del board.metadata.annotation["provenance"]["sampling"]
    with pytest.raises(KeyError, match="sampling"):
        _strata(board.metadata)
    for pitch in ((0, 1), (float("nan"), 1), (True, 1)):
        with pytest.raises(ValueError, match="pitch"):
            _strata(_schema3_board(pitch=pitch).metadata)
    with pytest.raises(ValueError, match="appearance"):
        _strata(_schema3_board(appearance="unknown").metadata)


def test_schema3_strata_do_not_change_metrics_or_validity_mask():
    new = _schema3_board()
    old = _board("old", [[HIDDEN, EMPTY, ONE]], valid=[True, True, False])
    predictions = torch.tensor([HIDDEN, HIDDEN, ONE])
    accumulators = []
    for board in (old, new):
        accumulator = VisibleMetricsAccumulator(record_boards=True)
        accumulator.update(collate_boards([board]), predictions)
        accumulators.append(accumulator)
    assert accumulators[0].classification() == accumulators[1].classification()
    assert accumulators[0].board_metrics() == accumulators[1].board_metrics()
    assert accumulators[1].board_metrics().supervised_cells == 2
    assert accumulators[1].stratified()["actual_pitch_range_px"]["[12, 20) px"].boards == 1


def test_schema3_training_validation_and_comparison_consumers():
    board = _schema3_board(appearance="default", pitch=(8., 17.))
    batch = collate_boards([board])
    model = _model()
    collector = ComparisonCollector()
    evaluation = evaluate_epoch(model, [batch], device="cpu", predictions_callback=collector)
    assert evaluation.strata["appearance_mode"]["default"].boards == 1
    assert evaluation.strata["actual_pitch_range_px"]["[8, 12) px"].boards == 1
    assert compare_predictions(collector.boards, collector.boards).both_correct + compare_predictions(
        collector.boards, collector.boards).both_incorrect == evaluation.supervised_cells
    history = fit(model, [batch], [batch], device="cpu", epochs=1, progress=None)
    assert history[0].validation.strata["appearance_mode"]["default"].boards == 1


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


def test_optional_comparison_callback_preserves_evaluation_metrics():
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]], valid=[True, False])])
    model = _model()
    baseline = evaluate_epoch(model, [batch], device="cpu")
    collector = ComparisonCollector()
    captured = evaluate_epoch(model, [batch], device="cpu", predictions_callback=collector)
    assert captured == baseline
    assert len(collector.boards) == 1
    result = compare_predictions(collector.boards, collector.boards)
    assert result.both_correct + result.both_incorrect == captured.supervised_cells == 1
    groups = collector.strata()
    assert groups["surface_presence", "unknown"][0].supervised_cells == 1
    assert collector.surface_support()["surface_presence", "unknown"] == (0, 1)
    assert groups["palette_relationship", "unavailable"][1].confusion == captured.classification.confusion


def test_comparison_collector_uses_saved_palette_and_supervised_surfaces():
    sample = _board("palette", [[HIDDEN, EMPTY, HIDDEN]])
    sample.metadata.annotation["provenance"]["strong_palette"] = {
        "realized_relationship": "covered_brighter", "digit_mode": "multicolor",
    }
    sample = replace(sample, surface=torch.tensor([0, 1, -1]),
                     surface_valid=torch.tensor([True, True, False]),
                     extraction_valid=torch.tensor([True, True, True]))
    collector = ComparisonCollector()
    result = evaluate_epoch(_model(), [collate_boards([sample])], device="cpu", predictions_callback=collector)
    groups = collector.strata()
    for key in (("surface_presence", "both"), ("palette_relationship", "covered_brighter"),
                ("digit_mode", "multicolor")):
        assert groups[key][0].supervised_cells == 3
        assert groups[key][1] == result.classification
        assert collector.surface_support()[key] == (2, 1)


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


def test_dual_head_epoch_aggregation_and_diagnostics():
    from cell_recognition.models import DualHeadOutput
    from cell_recognition.decoding import decode_visible

    class ConstantDual(nn.Module):
        def __init__(self):
            super().__init__()
            self.s = nn.Parameter(torch.tensor([2., 0.]))
            self.c = nn.Parameter(torch.tensor([0., 2.] + [0.] * 12))
        def forward(self, x):
            return DualHeadOutput(self.s.expand(len(x), -1), self.c.expand(len(x), -1))

    first = _board("a", [[HIDDEN]], split="val")
    second = _board("b", [[EMPTY, ONE, HIDDEN, HIDDEN]], split="val")
    first = replace(first, surface=torch.tensor([0]), surface_valid=torch.tensor([True]), content=torch.tensor([0]))
    second = replace(second, surface=torch.tensor([1, 0, -1, -1]), surface_valid=torch.tensor([True, True, False, False]),
                     content=torch.tensor([0, 1, 0, 1]))
    batches = [collate_boards([first]), collate_boards([second])]
    model = ConstantDual()
    result = evaluate_epoch(model, batches, device="cpu")
    d = result.dual
    assert d.surface_count == 3 and d.content_count == 5
    expected_s = F.cross_entropy(model.s.expand(3, -1), torch.tensor([0, 1, 0])).item()
    expected_c = F.cross_entropy(model.c.expand(5, -1), torch.tensor([0, 0, 1, 0, 1])).item()
    assert d.surface_loss == pytest.approx(expected_s)
    assert d.content_loss == pytest.approx(expected_c)
    assert d.surface_loss_sum == pytest.approx(expected_s * 3)
    assert d.content_loss_sum == pytest.approx(expected_c * 5)
    assert result.mean_loss == pytest.approx(expected_s + expected_c)
    assert d.surface_accuracy == pytest.approx(2 / 3) and d.content_accuracy == pytest.approx(2 / 5)
    assert d.surface_confusion == ((2, 0), (1, 0))
    assert d.content_confusion[0][1] == 3 and d.content_confusion[1][1] == 2
    decoded = decode_visible(model(batches[0].images))
    expected_nll = -sum(decoded.conditional_visible_log_probabilities[0, target].item()
                        for target in (HIDDEN, EMPTY, ONE, HIDDEN, HIDDEN)) / 5
    assert d.visible_nll == pytest.approx(expected_nll)
    assert d.mean_invalid_mass == pytest.approx(decoded.invalid_mass.item())
    assert d.incompatible_argmax_fraction == 1
    assert result.classification.confusion[HIDDEN][decoded.visible_predictions.item()] == 3

    no_surface = replace(first, surface=torch.tensor([-1]), surface_valid=torch.tensor([False]))
    none = evaluate_epoch(model, [collate_boards([no_surface])], device="cpu")
    assert none.dual.surface_loss is None and none.dual.surface_accuracy is None
    assert none.mean_loss == pytest.approx(none.dual.content_loss)


def test_dual_head_training_and_detailed_reconstruction():
    from cell_recognition.models import DualHeadCellCNN
    from cell_recognition.training import detailed_predictions
    a = _board("a", [[HIDDEN, EMPTY]], split="train")
    b = _board("b", [[HIDDEN], [EMPTY]], split="train")
    boards = [replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous(),
                      surface=torch.tensor([0, 1]), surface_valid=torch.tensor([True, True])) for board in (a, b)]
    batch = collate_boards(boards)
    model = DualHeadCellCNN()
    before = [p.detach().clone() for p in model.parameters()]
    result = train_epoch(model, [batch], make_optimizer(model), device="cpu")
    assert result.optimizer_updates == 1
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before, strict=True))
    for module in (model.encoder, model.surface_head, model.content_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    details = detailed_predictions(model.eval(), batch, device="cpu")
    assert batch.reconstruct_board(details.visible, 0).shape == (1, 2)
    assert batch.reconstruct_board(details.surface, 1).shape == (2, 1)
    assert batch.reconstruct_board(details.invalid_mass, 1).shape == (2, 1)


def test_dual_visible_nll_extreme_logits():
    from cell_recognition.decoding import decode_visible
    from cell_recognition.models import DualHeadOutput
    output = DualHeadOutput(torch.tensor([[1000., -1000.]]),
                            torch.tensor([[-1000., 1000.] + [-1000.] * 12]))
    decoded = decode_visible(output)
    assert torch.isfinite(decoded.conditional_visible_log_probabilities).all()
    assert -decoded.conditional_visible_log_probabilities[0, VISIBLE_CLASSES.index("mine")] > 1000


def test_dual_nonfinite_logits_fail_before_update():
    from cell_recognition.models import DualHeadCellCNN
    board = _board("bad", [[HIDDEN]], split="train")
    board = replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous())
    batch = collate_boards([board])
    model = DualHeadCellCNN()
    model.content_head.register_forward_hook(lambda _m, _args, out: torch.full_like(out, float("nan")))
    optimizer = make_optimizer(model)
    with pytest.raises(FloatingPointError, match=r"Nonfinite logits.*epoch 7, batch 1 \(train/bad\)"):
        train_epoch(model, [batch], optimizer, device="cpu", epoch=7)
    assert not optimizer.state


def test_shared_forward_dispatch_uses_complete_boards_without_labels():
    from cell_recognition.models import BoardContextNet, DualHeadCellCNN
    from cell_recognition.training import detailed_predictions

    first = _board("a", [[HIDDEN, EMPTY]], split="val")
    second = _board("b", [[EMPTY], [HIDDEN], [ONE]], split="val")
    boards = [replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous())
              for board in (first, second)]
    batch = collate_boards(boards)
    for model in (IndependentCellCNN(), DualHeadCellCNN(), BoardContextNet()):
        model.eval()
        captured = []
        hook = model.register_forward_pre_hook(lambda _model, args: captured.append(args))
        evaluate_epoch(model, [batch], device="cpu")
        detailed_predictions(model, batch, device="cpu")
        hook.remove()
        assert len(captured) == 2
        for args in captured:
            assert len(args) == (3 if isinstance(model, BoardContextNet) else 1)
            torch.testing.assert_close(args[0], batch.images)
            if isinstance(model, BoardContextNet):
                torch.testing.assert_close(args[1], batch.board_offsets)
                torch.testing.assert_close(args[2], batch.extraction_valid)


def test_board_context_training_evaluation_and_detailed_reconstruction():
    from cell_recognition.models import BoardContextNet
    from cell_recognition.training import detailed_predictions
    first = _board("a", [[HIDDEN, EMPTY]], split="val")
    second = _board("b", [[EMPTY], [HIDDEN], [ONE]], split="val")
    boards = []
    for board in (first, second):
        n = board.images.shape[0]
        boards.append(replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous(),
                              surface=torch.ones(n, dtype=torch.long), surface_valid=torch.ones(n, dtype=torch.bool)))
    batch = collate_boards(boards)
    model = BoardContextNet()
    with torch.no_grad():
        model.context_projection[0].bias.fill_(0.1)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    result = train_epoch(model, [batch], make_optimizer(model), device="cpu")
    assert result.optimizer_updates == 1 and result.dual.content_count == 5
    for module in (model.encoder, model.context_projection, model.surface_head, model.content_head):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters()
               if name.startswith("context_projection."))
    assert any(not torch.equal(p, before[name]) for name, p in model.named_parameters()
               if name.startswith("encoder."))
    model.eval()
    evaluation = evaluate_epoch(model, [batch], device="cpu")
    assert evaluation.dual.surface_count == evaluation.dual.content_count == 5
    assert evaluation.visible_nll >= 0 and 0 <= evaluation.dual.mean_invalid_mass <= 1
    assert sum(sum(row) for row in evaluation.classification.confusion) == 5
    details = detailed_predictions(model, batch, device="cpu")
    assert batch.reconstruct_board(details.visible, 0).shape == (1, 2)
    assert batch.reconstruct_board(details.surface, 1).shape == (3, 1)
    assert batch.reconstruct_board(details.invalid_mass, 1).shape == (3, 1)
    alone = detailed_predictions(model, collate_boards([boards[0]]), device="cpu")
    torch.testing.assert_close(details.visible[:2], alone.visible)
    torch.testing.assert_close(details.invalid_mass[:2], alone.invalid_mass, rtol=1e-5, atol=1e-6)


def test_board_context_empty_board_failure_has_batch_context():
    from cell_recognition.models import BoardContextNet
    board = _board("empty", [[HIDDEN]], valid=[False], split="train")
    board = replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous())
    model = BoardContextNet()
    optimizer = make_optimizer(model)
    with pytest.raises(ValueError, match=r"Board 0.*no extraction-valid.*epoch 7, batch 1 \(train/empty\)"):
        train_epoch(model, [collate_boards([board])], optimizer, device="cpu", epoch=7)
    assert not optimizer.state


def test_board_context_nonfinite_gradients_fail_before_update():
    from cell_recognition.models import BoardContextNet
    board = _board("bad-gradient", [[HIDDEN, EMPTY]], split="train")
    board = replace(board, images=board.images.expand(-1, -1, 32, 32).contiguous())
    model = BoardContextNet()
    model.context_projection[0].weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    optimizer = make_optimizer(model)
    with pytest.raises(FloatingPointError, match=r"Nonfinite gradients.*epoch 7, batch 1 \(train/bad-gradient\)"):
        train_epoch(model, [collate_boards([board])], optimizer, device="cpu", epoch=7)
    assert not optimizer.state
