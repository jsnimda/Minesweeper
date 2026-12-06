"""Focused contracts for standalone evaluation and retained predictions."""

from dataclasses import asdict
import json

import numpy as np
import pytest
import torch
from torch import nn

from cell_recognition.data import collate_boards
from cell_recognition.decoding import decode_visible
from cell_recognition.evaluation_predictions import PredictionCollector, load_predictions, validate_predictions
from cell_recognition.evaluation_runs import IndexedBoards, select_indices
from cell_recognition.experiment import _epoch_summary
from cell_recognition.labels import VISIBLE_CLASSES
from cell_recognition.models.dual_head import DualHeadOutput
from cell_recognition.training import evaluate_epoch
from test_training import _board, _model, EMPTY, HIDDEN


def _report(metrics):
    result = _epoch_summary(metrics)
    result["board_results"] = [asdict(row) for row in metrics.board_results]
    return json.loads(json.dumps(result))


def test_subset_is_stable_and_preserves_board_access():
    class Source:
        split = "test"
        sample_ids = tuple(str(i) for i in range(20))

        def __getitem__(self, index):
            return index

        def load_metadata(self, index):
            return (index, index + 1)

    first = select_indices(20, 5, 42)
    assert first == select_indices(20, 5, 42)
    assert len(set(first)) == 5 and first == tuple(sorted(first))
    subset = IndexedBoards(Source(), first)
    assert [subset[i] for i in range(len(subset))] == list(first)
    assert [subset.load_metadata(i)[0] for i in range(len(subset))] == list(first)
    assert select_indices(3, None, 42) == (0, 1, 2)
    for limit in (0, -1, True):
        with pytest.raises(ValueError):
            select_indices(3, limit, 42)


def test_independent_collection_roundtrip_and_existing_callback(tmp_path):
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]], valid=[True, False])])
    model = _model()
    expected = model(batch.images).detach().softmax(dim=1).max(dim=1).values
    calls = []
    collector = PredictionCollector(False)
    metrics = evaluate_epoch(model, [batch], device="cpu", predictions_callback=lambda b, p: calls.append(p),
                             detailed_callback=collector)
    assert len(calls) == 1
    arrays = collector.arrays()
    np.testing.assert_allclose(arrays["confidence"], expected.numpy())
    assert arrays["extraction_valid"].tolist() == [True, False]
    path = tmp_path / "predictions.npz"
    np.savez_compressed(path, **arrays)
    report = _report(metrics)
    loaded = load_predictions(path, split="val", sample_ids=("a",), factorized=False, report=report)
    assert loaded.board(0)["visible_true"].shape == (1, 2)
    corrupted = dict(arrays)
    corrupted["confidence"] = arrays["confidence"].copy()
    corrupted["confidence"][0] = np.nan
    with pytest.raises(ValueError, match="probability"):
        validate_predictions(corrupted, split="val", sample_ids=("a",), factorized=False, report=report)
    corrupted = dict(arrays)
    corrupted["offsets"] = np.array([0, 1], dtype=np.int64)
    with pytest.raises(ValueError, match="offsets"):
        validate_predictions(corrupted, split="val", sample_ids=("a",), factorized=False, report=report)


class _Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images):
        self.calls += 1
        count = images.shape[0]
        surface = torch.tensor([[1.0, 0.0]]).repeat(count, 1)
        content = torch.arange(14, dtype=torch.float32).repeat(count, 1) / 10
        return DualHeadOutput(surface, content)


def test_factorized_confidence_reuses_decoder_and_one_forward():
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]], valid=[True, False])])
    model = _Dual()
    collector = PredictionCollector(True)
    metrics = evaluate_epoch(model, [batch], device="cpu", detailed_callback=collector)
    assert model.calls == 1
    arrays = collector.arrays()
    output = DualHeadOutput(torch.tensor([[1.0, 0.0]]).repeat(2, 1),
                            torch.arange(14, dtype=torch.float32).repeat(2, 1) / 10)
    decoded = decode_visible(output)
    expected = decoded.conditional_visible_probabilities.gather(1, decoded.visible_predictions[:, None]).squeeze(1)
    np.testing.assert_allclose(arrays["confidence"], expected.numpy(), rtol=1e-6)
    np.testing.assert_allclose(arrays["invalid_mass"], decoded.invalid_mass.numpy(), rtol=1e-6)
    assert arrays["surface_true"].tolist() == [-1, -1]
    assert not arrays["surface_valid"].any()
    validate_predictions(arrays, split="val", sample_ids=("a",), factorized=True, report=_report(metrics))


def test_completed_artifact_reuse_and_identity_rejection(tmp_path):
    from cell_recognition.checkpoints import _write_json
    from cell_recognition.evaluation_runs import EVALUATION_VERSION, _hash, _read_existing

    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]])])
    collector = PredictionCollector(False)
    metrics = evaluate_epoch(_model(), [batch], device="cpu", detailed_callback=collector)
    report = _report(metrics)
    provenance = {
        "available_splits": ["val"],
        "evaluation_dataset": {"selected_sample_ids": {"val": ["a"], "test": []}},
        "checkpoint_sha256": "original",
        "limit": None,
    }
    directory = tmp_path / "named"
    split = directory / "val"
    split.mkdir(parents=True)
    _write_json(split / "report.json", report)
    np.savez_compressed(split / "predictions.npz", **collector.arrays())
    _write_json(split / "metadata.json", {
        "provenance": provenance,
        "split": "val",
        "report_sha256": _hash(split / "report.json"),
        "predictions_sha256": _hash(split / "predictions.npz"),
    })
    _write_json(directory / "complete.json", {"version": EVALUATION_VERSION, "splits": ["val"]})
    result = _read_existing(directory, provenance, False)
    assert result.reused and result.available_splits == ("val",)
    for changed in ({"checkpoint_sha256": "changed"}, {"limit": 1}):
        with pytest.raises(ValueError, match="preserve"):
            _read_existing(directory, provenance | changed, False)
    (split / "predictions.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="preserve"):
        _read_existing(directory, provenance, False)
    assert (split / "predictions.npz").read_bytes() == b"corrupt"


@pytest.mark.parametrize("model,checkpoint", [
    ("independent", "best"),
    ("independent", "last"),
    ("dual_head", "best"),
    ("board_context", "last"),
])
def test_named_evaluation_selection_creation_and_reuse(tmp_path, monkeypatch, model, checkpoint):
    from types import SimpleNamespace

    from cell_recognition.config import TrainingConfig
    from cell_recognition import evaluation_runs as runs

    run = tmp_path / "run"
    run.mkdir()
    (run / f"{checkpoint}.pt").write_bytes(b"checkpoint")
    root = tmp_path / "evaluation-data"
    root.mkdir()
    (root / "dataset.json").write_text("{}")
    (root / "test" / "a").mkdir(parents=True)
    for name in ("annotation.json", "image.png"):
        (root / "test" / "a" / name).write_bytes(name.encode())
    config = TrainingConfig(tmp_path / "missing-training-data", run, architecture=runs.ARCHITECTURES[model])
    state = {
        "kind": checkpoint,
        "architecture": config.architecture,
        "config": config.to_dict(),
        "epoch": 1,
        "run_id": "run-id",
        "model_config": {"embedding_dim": 64},
        "labels": {"visible": []},
        "preprocessing": config.preprocessing,
        "dataset": {"dataset_name": "original"},
    }
    manifest = {"dataset_name": "selected", "schema_version": 2, "config_sha256": "different"}

    class Source:
        def __init__(self, root, split):
            self.split = split
            self.manifest = manifest
            self.sample_ids = ("a",) if split == "test" else ()

        def __len__(self):
            return len(self.sample_ids)

        def load_metadata(self, index):
            return batch.metadata[index]

    monkeypatch.setattr(runs, "read_checkpoint", lambda path: state)
    monkeypatch.setattr(runs, "validate_dataset", lambda root, level: {"valid": True})
    monkeypatch.setattr(runs, "BoardDataset", Source)
    monkeypatch.setattr(runs, "NativeBoardDataset", lambda *args, **kwargs: None)
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]], split="test")])
    monkeypatch.setattr(runs, "make_board_loader", lambda *args, **kwargs: [batch])
    calls = []

    def load(*args, **kwargs):
        calls.append(args)
        return SimpleNamespace(model=_model() if model == "independent" else _Dual())

    monkeypatch.setattr(runs, "load_model_from_checkpoint", load)
    destination = tmp_path / "evaluations"
    result = runs.evaluate_run(run, root, destination, "named", model=model, checkpoint=checkpoint, device="cpu")
    assert not result.reused and result.available_splits == ("test",) and len(calls) == 1
    assert result.provenance["training_dataset"]["dataset_name"] == "original"
    assert result.provenance["evaluation_dataset"]["dataset_name"] == "selected"
    reused = runs.evaluate_run(run, root, destination, "named", model=model, checkpoint=checkpoint, device="cpu")
    assert reused.reused and len(calls) == 1
    (root / "test" / "a" / "image.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="preserve"):
        runs.evaluate_run(run, root, destination, "named", model=model, checkpoint=checkpoint, device="cpu")
    (root / "test" / "a" / "image.png").write_bytes(b"image.png")
    (run / f"{checkpoint}.pt").write_bytes(b"changed checkpoint")
    with pytest.raises(ValueError, match="preserve"):
        runs.evaluate_run(run, root, destination, "named", model=model, checkpoint=checkpoint, device="cpu")
    state["kind"] = "last" if checkpoint == "best" else "best"
    with pytest.raises(ValueError, match="kind or architecture"):
        runs.evaluate_run(run, root, destination, "other", model=model, checkpoint=checkpoint, device="cpu")


def test_subset_sampler_keeps_oversized_boards_whole():
    from types import SimpleNamespace

    from cell_recognition.data.sampler import CellBudgetBatchSampler

    class Source:
        split = "test"
        sample_ids = ("small", "large", "last")
        sizes = ((2, 3), (20, 20), (1, 2))

        def load_metadata(self, index):
            rows, columns = self.sizes[index]
            return SimpleNamespace(rows=rows, columns=columns)

    subset = IndexedBoards(Source(), (0, 1, 2))
    assert list(CellBudgetBatchSampler(subset, cell_budget=10, shuffle=False)) == [[0], [1], [2]]


def test_detailed_collection_is_opt_in(monkeypatch):
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]])])
    original = torch.Tensor.softmax
    calls = []

    def counted(tensor, *args, **kwargs):
        calls.append(tensor.shape)
        return original(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "softmax", counted)
    evaluate_epoch(_model(), [batch], device="cpu")
    assert not calls
    evaluate_epoch(_model(), [batch], device="cpu", detailed_callback=PredictionCollector(False))
    assert calls == [torch.Size((2, len(VISIBLE_CLASSES)))]
