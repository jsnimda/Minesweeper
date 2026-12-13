"""Focused contracts for standalone evaluation and retained predictions."""

from dataclasses import asdict
import json

import numpy as np
import pytest
import torch
from torch import nn

from cell_recognition.data import collate_boards
from cell_recognition.decoding import decode_visible
from cell_recognition.evaluation_performance import EvaluationTimings
from cell_recognition.evaluation_predictions import PredictionCollector, load_predictions, validate_predictions
from cell_recognition.evaluation_runs import IndexedBoards, select_indices
from cell_recognition.experiment import _epoch_summary
from cell_recognition.labels import VISIBLE_CLASSES
from cell_recognition.models.dual_head import DualHeadOutput
from cell_recognition.training import evaluate_epoch
from test_training import _board, _model, EMPTY, HIDDEN
from test_experiment import experiment_config  # noqa: F401 (pytest fixture)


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
        content = torch.arange(15, dtype=torch.float32).repeat(count, 1) / 10
        return DualHeadOutput(surface, content)


def test_factorized_confidence_reuses_decoder_and_one_forward():
    batch = collate_boards([_board("a", [[HIDDEN, EMPTY]], valid=[True, False])])
    model = _Dual()
    collector = PredictionCollector(True)
    metrics = evaluate_epoch(model, [batch], device="cpu", detailed_callback=collector)
    assert model.calls == 1
    arrays = collector.arrays()
    output = DualHeadOutput(torch.tensor([[1.0, 0.0]]).repeat(2, 1),
                            torch.arange(15, dtype=torch.float32).repeat(2, 1) / 10)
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
    timings = EvaluationTimings()
    metrics = evaluate_epoch(_model(), [batch], device="cpu", detailed_callback=collector, timings=timings)
    report = _report(metrics)
    performance = timings.report()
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
    _write_json(split / "performance.json", performance)
    np.savez_compressed(split / "predictions.npz", **collector.arrays())
    _write_json(split / "metadata.json", {
        "provenance": provenance,
        "split": "val",
        "report_sha256": _hash(split / "report.json"),
        "predictions_sha256": _hash(split / "predictions.npz"),
        "performance_sha256": _hash(split / "performance.json"),
    })
    _write_json(directory / "complete.json", {"version": EVALUATION_VERSION, "splits": ["val"]})
    result = _read_existing(directory, provenance, False)
    assert result.reused and result.available_splits == ("val",)
    assert result.performance["val"] == performance
    (split / "performance.json").write_text("{}")
    with pytest.raises(ValueError, match="preserve"):
        _read_existing(directory, provenance, False)
    _write_json(split / "performance.json", performance)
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
    manifest = {"dataset_name": "selected", "schema_version": 5, "config_sha256": "different"}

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
    assert reused.performance == result.performance
    assert result.performance["test"]["total"]["cells"] == 2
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


@pytest.mark.parametrize('method', ['hybrid', 'fractional'])
def test_adaptive_saved_evaluation_and_gallery(experiment_config, tmp_path, monkeypatch, method):
    """Real checkpoint, validated images, interleaved sizes and read-only reuse."""
    from dataclasses import replace
    from pathlib import Path
    from shutil import copyfile

    from cell_recognition.data import NativeBoardDataset, make_board_loader, collate_native_boards, prepare_native_batch
    from cell_recognition.dataset import BoardDataset, validate_dataset
    from cell_recognition.dataset.generation_config import GenerationConfig
    from cell_recognition.dataset.generation_report import GenerationReport
    from cell_recognition.dataset.schema import config_fingerprint, GENERATOR_REVISION
    from cell_recognition.evaluation_visualize import EvaluationGallery
    from cell_recognition.evaluation_diagnostics import evaluated_metadata, false_negatives
    from cell_recognition.evaluation_reporting import grouped_metrics
    from cell_recognition.experiment import run_experiment
    from cell_recognition import evaluation_runs as runs
    from test_adaptive_data import _rewrite_resolution
    from test_experiment import _adaptive_config

    config = _adaptive_config(experiment_config, extraction_method=method, cell_budget=2048)
    training_root = Path(config.dataset_root)
    _rewrite_resolution(training_root, '000001', body=18, path='scaled', requested=13.68)
    run_experiment(config, progress=None)

    root = tmp_path / 'evaluation-data'
    for split in ('train', 'val', 'test'):
        (root / split).mkdir(parents=True)
    manifest = json.loads((training_root / 'dataset.json').read_text())
    generation = replace(GenerationConfig.from_dict(manifest['generation_config']), train=0, val=3, test=0)
    digest = config_fingerprint(generation)
    manifest.update(generation_config=generation.to_dict(), config_sha256=digest)
    (root / 'dataset.json').write_text(json.dumps(manifest))
    report = GenerationReport(generation, manifest['dataset_name'], GENERATOR_REVISION, digest)
    for index, original in enumerate(('000000', '000001', '000000')):
        sample_id = f'{index:06d}'
        source = training_root / 'train' / original
        destination = root / 'val' / sample_id
        destination.mkdir()
        annotation = json.loads((source / 'annotation.json').read_text())
        annotation.update(split='val', sample_id=sample_id, config_sha256=digest)
        annotation['provenance']['attempt_seed'] = f'{generation.seed}:val:{index}:0:scene'
        annotation['source'].update(board_id=f'board-{index + 1:064x}', game_state_id=f'state-{index + 1:064x}')
        (destination / 'annotation.json').write_text(json.dumps(annotation))
        copyfile(source / 'image.png', destination / 'image.png')
        report.record('val', 1, {})
        report.accept('val', annotation)
    sidecar = report.summary('complete')
    sidecar['totals'].update(duration_seconds=0., boards_per_second=0.)
    (root / 'generation_report.json').write_text(json.dumps(sidecar))
    validation = validate_dataset(root, level='images')
    assert validation['valid'], validation['errors']

    native = NativeBoardDataset(BoardDataset(root, 'val'), **config.extraction_options)
    assert list(make_board_loader(native, cell_budget=2048, shuffle=False).batch_sampler) == [[0, 2], [1]]
    options = dict(model='adaptive_surface_film', device='cpu')
    result = runs.evaluate_run(config.run_dir, root, tmp_path / 'evaluations', 'named', **options)
    assert result.available_splits == ('val',) and not result.reused
    assert result.provenance['preprocessing'] == config.preprocessing
    predictions = result.predictions['val']
    assert predictions.arrays['sample_id'].tolist() == ['000000', '000001', '000002']
    assert predictions.arrays['offsets'].tolist() == [0, 81, 111, 192]
    assert result.reports['val']['num_batches'] == 2
    _, metadata = evaluated_metadata(result, 'val')
    strata = grouped_metrics(result.reports['val'], metadata)['saved']
    assert strata['extraction_size']['21×21']['boards'] == 2
    assert strata['extraction_size']['14×14']['boards'] == 1
    assert strata['generation_mode']['balanced']['boards'] == 3
    gallery = EvaluationGallery(result, 'val')
    for i in range(3):
        gallery._load(i, extract=True)
        expected = prepare_native_batch(collate_native_boards([native[i]]), 'cpu')
        torch.testing.assert_close(gallery._packed.images, expected.images, rtol=0, atol=0)
        assert predictions.board(i)['visible_true'].shape == (metadata[i].rows, metadata[i].columns)
    assert '21.00' in gallery.board_html(0) or 'pitch' in gallery.board_html(0)
    for name in VISIBLE_CLASSES:
        selection = false_negatives(predictions, name, limit=1)
        if selection.examples:
            assert 'Model-ready cell' in gallery.cell_html(selection.examples[0])
            break

    def unexpected(*args, **kwargs):
        pytest.fail('Reusing a completed evaluation must not reload the model')

    monkeypatch.setattr(runs, 'load_model_from_checkpoint', unexpected)
    reused = runs.evaluate_run(config.run_dir, root, tmp_path / 'evaluations', 'named', **options)
    assert reused.reused and reused.reports == result.reports
    for name, value in predictions.arrays.items():
        np.testing.assert_array_equal(reused.predictions['val'].arrays[name], value)


def test_proto_saved_diagnostics_single_forward_and_reuse(tmp_path, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace
    from cell_recognition import evaluation_runs as runs
    from cell_recognition.config import TrainingConfig
    from cell_recognition.models import AdaptiveSurfaceProtoNet

    run = tmp_path / 'run'
    run.mkdir()
    (run / 'best.pt').write_bytes(b'checkpoint')
    root = tmp_path / 'data'
    (root / 'test' / 'a').mkdir(parents=True)
    (root / 'dataset.json').write_text('{}')
    for name in ('annotation.json', 'image.png'):
        (root / 'test' / 'a' / name).write_bytes(name.encode())
    config = TrainingConfig(tmp_path / 'training-data', run, architecture=runs.ARCHITECTURES['adaptive_surface_proto'])
    state = {'kind': 'best', 'architecture': config.architecture, 'config': config.to_dict(), 'epoch': 1,
             'run_id': 'test', 'model_config': {}, 'labels': {}, 'preprocessing': config.preprocessing, 'dataset': {}}
    batch = collate_boards([_board('a', [[HIDDEN, EMPTY]], split='test')])
    batch = replace(batch, images=batch.images.expand(-1, -1, 8, 8).contiguous())
    class Source:
        def __init__(self, root, split):
            self.split = split
            self.manifest = {'dataset_name': 'selected', 'schema_version': 5, 'config_sha256': 'test'}
            self.sample_ids = ('a',) if split == 'test' else ()
        def __len__(self):
            return len(self.sample_ids)
        def load_metadata(self, index):
            return batch.metadata[index]
    monkeypatch.setattr(runs, 'read_checkpoint', lambda path: state)
    monkeypatch.setattr(runs, 'validate_dataset', lambda root, level: {'valid': True})
    monkeypatch.setattr(runs, 'BoardDataset', Source)
    monkeypatch.setattr(runs, 'NativeBoardDataset', lambda *args, **kwargs: None)
    monkeypatch.setattr(runs, 'make_board_loader', lambda *args, **kwargs: [batch])
    model = AdaptiveSurfaceProtoNet()
    calls = []
    hook = model.encoder.register_forward_hook(lambda *args: calls.append(1))
    monkeypatch.setattr(runs, 'load_model_from_checkpoint', lambda *args, **kwargs: SimpleNamespace(model=model))
    result = runs.evaluate_run(run, root, tmp_path / 'evaluations', 'proto', model='adaptive_surface_proto', device='cpu')
    hook.remove()
    assert len(calls) == 1
    report = result.reports['test']['prototype_diagnostics']
    assert set(report['stages']) == {'local', 'pass1', 'final'}
    assert report['stages']['final']['visible']['count'] == 2
    assert 'blank_unrevealed_comparison' in result.prototype_predictions['test']
    assert 'blank_revealed_comparison' in result.prototype_predictions['test']
    assert (tmp_path / 'evaluations' / 'proto' / 'test' / 'prototype_predictions.npz').is_file()
    monkeypatch.setattr(runs, 'load_model_from_checkpoint', lambda *args, **kwargs: pytest.fail('unexpected reload'))
    reused = runs.evaluate_run(run, root, tmp_path / 'evaluations', 'proto', model='adaptive_surface_proto', device='cpu')
    assert reused.reused and reused.reports == result.reports
    for key, value in result.prototype_predictions['test'].items():
        np.testing.assert_array_equal(reused.prototype_predictions['test'][key], value)
    sidecar = tmp_path / 'evaluations' / 'proto' / 'test' / 'prototype_predictions.npz'
    sidecar.write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='preserve'):
        runs.evaluate_run(run, root, tmp_path / 'evaluations', 'proto', model='adaptive_surface_proto', device='cpu')
