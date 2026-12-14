from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from shutil import copyfile

import numpy as np
import pytest
import torch

from cell_recognition import training
from cell_recognition.checkpoints import TORCH_EXTRACTOR, load_model_from_checkpoint, read_checkpoint
from cell_recognition.config import ACCURACY_SELECTION_METRIC, SELECTION_METRIC, TrainingConfig, load_config
from cell_recognition.data import TorchBoardDataset
from cell_recognition.dataset import BoardDataset
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.schema import config_fingerprint, label_contract
from cell_recognition.experiment import _check_resume, run_experiment
from cell_recognition.models import IndependentCellCNN, create_model
from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE

TEMPLATE = Path(__file__).resolve().parents[1] / "configs" / "independent.toml"


@pytest.fixture
def portable_checkpoint(tmp_path):
    config = TrainingConfig(tmp_path / 'dataset', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    spec = config.model_spec
    saved = config.to_dict() | {'dataset_root': '/foreign/dataset', 'run_dir': '/foreign/run'}
    return {
        'checkpoint_version': 1, 'kind': 'best', 'run_id': 'portable', 'architecture': spec.architecture,
        'model_config': {key: value for key, value in asdict(spec).items() if key != 'architecture'},
        'model_state': create_model(spec).state_dict(), 'config': saved, 'labels': label_contract(),
        'preprocessing': config.preprocessing, 'selection_metric': config.selection_metric,
        'extraction_implementation': TORCH_EXTRACTOR, 'epoch': 1,
        'history': [{'epoch': 1, 'validation': {}}], 'optimizer_updates': 1,
        'best_epoch': 1, 'best_metric': 1., 'dataset': {'config_sha256': 'original'},
    }


def test_checkpoint_foreign_paths_are_provenance(portable_checkpoint, tmp_path, monkeypatch):
    saved = portable_checkpoint['config']
    original_resolve = Path.resolve
    interpreted = []

    def host_resolve(path, *args, **kwargs):
        if str(path) in (saved['dataset_root'], saved['run_dir']):
            interpreted.append(str(path))
            return tmp_path / ('host-' + path.name)
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', host_resolve)
    assert TrainingConfig.from_dict(saved).to_dict() != saved
    assert interpreted == [saved['dataset_root'], saved['run_dir']]
    interpreted.clear()
    path = tmp_path / 'best.pt'
    torch.save(portable_checkpoint, path)
    assert read_checkpoint(path)['config'] == saved
    assert load_model_from_checkpoint(path, device='cpu').metadata['config'] == saved
    assert interpreted == []
    assert not (tmp_path / 'host-dataset').exists() and not (tmp_path / 'host-run').exists()


@pytest.mark.parametrize('mutation', [
    lambda state: state['config'].pop('extraction_method'),
    lambda state: state['config'].__setitem__('device', None),
    lambda state: state['config'].__setitem__('learning_rate', -1),
    lambda state: state['model_config'].__setitem__('embedding_dim', 64),
    lambda state: state.__setitem__('labels', {}),
    lambda state: state['preprocessing'].__setitem__('divisor', 1),
    lambda state: state.__setitem__('extraction_implementation', 'unknown'),
    lambda state: state.__setitem__('selection_metric', 'unknown'),
    lambda state: state.__setitem__('checkpoint_version', 2),
    lambda state: state.__setitem__('model_state', {}),
])
def test_portable_checkpoint_still_rejects_invalid_contracts(portable_checkpoint, tmp_path, mutation):
    mutation(portable_checkpoint)
    path = tmp_path / 'invalid.pt'
    torch.save(portable_checkpoint, path)
    with pytest.raises((ValueError, RuntimeError)):
        load_model_from_checkpoint(path, device='cpu')


def test_portable_checkpoint_does_not_relax_resume(portable_checkpoint, tmp_path):
    state = portable_checkpoint | {'kind': 'last', 'optimizer_state': {}, 'best_model_state': {},
                                   'best_config': {}, 'rng_state': {}}
    local = TrainingConfig(tmp_path / 'dataset', tmp_path / 'run', architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    with pytest.raises(ValueError, match='Resume configuration differs'):
        _check_resume(state, local, state['dataset'])
    state['config'] = local.to_dict()
    with pytest.raises(ValueError, match='Dataset configuration fingerprint'):
        _check_resume(state, local, {'config_sha256': 'different'})


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def experiment_config(completed_dataset):
    # Reuse validated fixture boards and give this test run a separate validation split.
    root, manifest, _, _ = completed_dataset
    source = root / "source"
    source.mkdir()
    for name in ("train", "val", "test"):
        (root / name).rename(source / name)
    config = replace(GenerationConfig.from_dict(manifest["generation_config"]), train=2, val=1, test=0)
    fingerprint = config_fingerprint(config)
    manifest.update(generation_config=config.to_dict(), config_sha256=fingerprint)
    _write(source / "dataset.json", manifest)
    for annotation in (source / "train").glob("*/annotation.json"):
        data = _read(annotation)
        data["config_sha256"] = fingerprint
        _write(annotation, data)
    example = source / "train" / "000001"
    validation = source / "val" / "000000"
    validation.mkdir()
    data = _read(example / "annotation.json")
    data.update(split="val", sample_id="000000")
    data["provenance"]["attempt_seed"] = f"{config.seed}:val:0:0:scene"
    data["source"].update(board_id="board-" + "e" * 64, game_state_id="state-" + "f" * 64)
    _write(validation / "annotation.json", data)
    copyfile(example / "image.png", validation / "image.png")
    return TrainingConfig(source, root / "run", epochs=1, cell_budget=90, selection_metric=SELECTION_METRIC)


def test_toml_defaults_and_resolved_serialization(tmp_path):
    config = load_config(TEMPLATE)
    assert Path(config.dataset_root) == TEMPLATE.parents[1] / "datasets" / "development"
    assert Path(config.run_dir) == TEMPLATE.parents[1] / "runs" / "development_independent"
    assert (config.epochs, config.cell_budget, config.seed, config.workers) == (100, 2048, 42, 0)
    assert (config.optimizer, config.precision, config.learning_rate, config.weight_decay) == (
        "adamw", "fp32", 0.001, 0.0001,
    )
    assert config.device == "auto"
    assert config.train_shuffle and not config.validation_shuffle
    assert config.model_spec.input_height == config.model_spec.input_width == 32
    assert config.preprocessing["divisor"] == 255
    assert TrainingConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config

    bad = tmp_path / "bad.toml"
    bad.write_text('dataset_root = "source"\nrun_dir = "run"\namp = true\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown training settings: amp"):
        load_config(bad)


@pytest.mark.parametrize("overrides, diagnostic", [
    ({"architecture": "other"}, "Unknown cell-recognition architecture"),
    ({"input_width": 48}, "RGB 32×32"),
    ({"extraction_height": 48}, "Extraction resolution"),
    ({"output_taxonomy": "other"}, "output taxonomy"),
    ({"validation_split": "test"}, "train and val"),
    ({"precision": "amp"}, "precision"),
    ({"optimizer": "sgd"}, "optimizer"),
    ({"learning_rate": float("nan")}, "learning_rate"),
    ({"workers": -1}, "workers"),
    ({"cell_budget": True}, "cell_budget"),
])
def test_invalid_configuration(experiment_config, overrides, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        replace(experiment_config, **overrides)


def test_run_artifacts_and_dataset_independent_inference(experiment_config):
    config = experiment_config
    result = run_experiment(config, progress=None)
    run = Path(config.run_dir)
    state = read_checkpoint(run / "last.pt")
    best = read_checkpoint(run / "best.pt")
    assert state["epoch"] == state["best_epoch"] == best["epoch"] == 1
    assert state["config"]["device"] == "cpu"
    assert state["resolved_device"] == best["resolved_device"] == "cpu"
    assert state["optimizer_state"]["state"] and "optimizer_state" not in best
    assert state["optimizer_updates"] == result.optimizer_updates == 2
    assert best["best_metric"] == result.history[0]["validation"]["mean_loss"]
    assert _read(run / "resolved_config.json") == config.to_dict()
    assert _read(run / "history.json") == list(result.history) == state["history"]
    assert "board_results" not in state["history"][0]["validation"]
    assert state["dataset"]["config_sha256"] == _read(Path(config.dataset_root) / "dataset.json")["config_sha256"]

    with pytest.raises(FileExistsError, match="already exists"):
        run_experiment(config, progress=None)
    cells = TorchBoardDataset(BoardDataset(config.dataset_root, "val"))[0].images[:2]
    Path(config.dataset_root).rename(Path(config.dataset_root).with_name("moved"))
    for name in ("last.pt", "best.pt"):
        loaded = load_model_from_checkpoint(run / name, device="cpu", expected_spec=config.model_spec)
        assert isinstance(loaded.model, IndependentCellCNN) and not loaded.model.training
        assert loaded.metadata["preprocessing"] == config.preprocessing
        assert loaded.metadata["validation"] == result.history[0]["validation"]
        with torch.inference_mode():
            torch.testing.assert_close(loaded.model(cells), result.model(cells))

    for mutation, error_type, diagnostic in (
        ({"checkpoint_version": 30}, ValueError, "Unsupported.*version"),
        ({"architecture": "other"}, ValueError, "Unknown.*architecture"),
        ({"labels": {**state["labels"], "visible": state["labels"]["visible"][::-1]}}, ValueError, "taxonomy"),
        ({"model_config": {**state["model_config"], "embedding_dim": 128}}, ValueError, "64-dimensional"),
        ({"model_config": {**state["model_config"], "output_taxonomy": "canonical-visible-v1"}}, ValueError, "output taxonomy"),
        ({"model_state": {k: v for k, v in state["model_state"].items() if k != "head.bias"}},
         RuntimeError, "head.bias"),
    ):
        invalid = run / "invalid.pt"
        torch.save({**state, **mutation}, invalid)
        with pytest.raises(error_type, match=diagnostic):
            load_model_from_checkpoint(invalid, device="cpu")


def test_resume_rejects_config_dataset_and_inventory_changes(experiment_config):
    config = experiment_config
    run_experiment(config, progress=None)
    run = Path(config.run_dir)
    original = (run / "last.pt").read_bytes()
    for change in ({"learning_rate": 0.01}, {"seed": 43}, {"train_shuffle": False}, {"cell_budget": 80}):
        with pytest.raises(ValueError, match="Resume configuration differs"):
            run_experiment(replace(config, **change), resume=True, progress=None)

    manifest = Path(config.dataset_root) / "dataset.json"
    data = _read(manifest)
    sampling = GenerationConfig.from_dict(data["generation_config"])
    modified = replace(sampling, seed=sampling.seed + 1)
    _write(manifest, {**data, "generation_config": modified.to_dict(), "config_sha256": config_fingerprint(modified)})
    with pytest.raises(ValueError, match="Dataset configuration fingerprint differs"):
        run_experiment(config, resume=True, progress=None)

    _write(manifest, data)
    annotation = Path(config.dataset_root) / "train" / "000000" / "annotation.json"
    annotation.write_text(annotation.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split file inventory"):
        run_experiment(config, resume=True, progress=None)
    assert (run / "last.pt").read_bytes() == original


def test_auto_device_is_recorded_and_explicit_device_resume_is_allowed(experiment_config, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    config = replace(experiment_config, device="auto")
    run_experiment(config, progress=None)
    path = Path(config.run_dir)
    last = read_checkpoint(path / "last.pt")
    assert last["config"]["device"] == "auto"
    assert last["resolved_device"] == "cpu"
    assert read_checkpoint(path / "best.pt")["resolved_device"] == "cpu"
    loaded = load_model_from_checkpoint(path / "best.pt", device="auto")
    assert loaded.metadata["config"]["device"] == "auto"
    assert loaded.metadata["resolved_device"] == "cpu"
    result = run_experiment(replace(config, device="cpu", epochs=2), resume=True, progress=None)
    assert result.resumed_from_epoch == 1
    resumed = read_checkpoint(path / "last.pt")
    assert resumed["config"]["device"] == "cpu" and resumed["resolved_device"] == "cpu"


def test_resume_matches_continuous_run_and_restores_rng(experiment_config, monkeypatch):
    config = experiment_config
    continuous_config = replace(config, run_dir=Path(config.run_dir).with_name("continuous"), epochs=2)
    traces = []
    train_epoch = training.train_epoch

    def trace(model, batches, optimizer, *, device, epoch):
        traces.append((epoch, batches.batch_sampler.epoch, list(batches.batch_sampler),
                       random.random(), np.random.random(), torch.rand(()).item()))
        return train_epoch(model, batches, optimizer, device=device, epoch=epoch)

    monkeypatch.setattr(training, "train_epoch", trace)
    continuous = run_experiment(continuous_config, progress=None)
    continuous_trace = traces.copy()
    traces.clear()
    first = run_experiment(config, progress=None)
    first_state = read_checkpoint(Path(config.run_dir) / "last.pt")
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert traces == continuous_trace
    assert [trace[1] for trace in traces] == [0, 1]
    assert resumed.resumed_from_epoch == 1
    assert [row["epoch"] for row in resumed.history] == [1, 2]
    assert resumed.history[:1] == first.history
    assert resumed.optimizer_updates == continuous.optimizer_updates == first.optimizer_updates + 2
    assert resumed.best_epoch == continuous.best_epoch
    assert resumed.best_metric == pytest.approx(continuous.best_metric, rel=1e-6)
    for key, expected in continuous.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[key], expected)
    optimizer = resumed.optimizer.state_dict()
    expected_optimizer = continuous.optimizer.state_dict()
    assert optimizer["param_groups"] == expected_optimizer["param_groups"]
    for key, saved in first_state["optimizer_state"]["state"].items():
        assert optimizer["state"][key]["step"].item() == saved["step"].item() + 2
        for field, expected in expected_optimizer["state"][key].items():
            torch.testing.assert_close(optimizer["state"][key][field], expected)
    for run in (Path(config.run_dir), Path(continuous_config.run_dir)):
        state = read_checkpoint(run / "last.pt")
        assert len(state["history"]) == state["epoch"] == 2
    with pytest.raises(ValueError, match="keep or increase"):
        run_experiment(config, resume=True, progress=None)


@pytest.mark.parametrize("dual", [False, True])
def test_progress_preserves_training_and_resume(experiment_config, monkeypatch, dual):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models.architecture import DUAL_HEAD_ARCHITECTURE

    bars = []

    class Bar:
        def __init__(self, *, total, desc, unit):
            self.total, self.desc, self.unit = total, desc, unit
            self.count, self.postfixes = 0, []
            bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def set_postfix(self, **values):
            self.postfixes.append(values)

        def update(self, count):
            self.count += count

    monkeypatch.setattr(training, "tqdm", Bar)
    config = experiment_config
    if dual:
        config = replace(config, architecture=DUAL_HEAD_ARCHITECTURE, selection_metric=DUAL_SELECTION_METRIC)
    quiet = replace(config, run_dir=Path(config.run_dir).with_name("quiet"))
    messages = []
    run_experiment(config, progress=messages.append)
    run_experiment(quiet, progress=None)
    shown = run_experiment(replace(config, epochs=2), resume=True, progress=messages.append)
    silent = run_experiment(replace(quiet, epochs=2), resume=True, progress=None)

    assert shown.history == silent.history
    assert (shown.best_epoch, shown.best_metric, shown.optimizer_updates, shown.resumed_from_epoch) == (
        silent.best_epoch, silent.best_metric, silent.optimizer_updates, silent.resumed_from_epoch)
    for key, value in shown.model.state_dict().items():
        torch.testing.assert_close(value, silent.model.state_dict()[key], rtol=0, atol=0)
    for name in ("last.pt", "best.pt"):
        a, b = (read_checkpoint(Path(c.run_dir) / name) for c in (config, quiet))
        assert (a["epoch"], a["best_epoch"], a["best_metric"], a["history"]) == (
            b["epoch"], b["best_epoch"], b["best_metric"], b["history"])
    assert len(bars) == 4
    assert all(bar.count == bar.total and bar.unit == "batch" for bar in bars)
    assert all({"objective", "accuracy", "cells_per_s"} <= bar.postfixes[-1].keys() for bar in bars)
    assert [bar.desc for bar in bars] == ["train epoch 1/1", "validation epoch 1/1",
                                         "train epoch 2/2", "validation epoch 2/2"]
    assert any("fresh training" in message for message in messages)
    assert any("resume" in message for message in messages)
    assert any("duration" in message for message in messages)


def test_best_ties_sidecar_recovery_and_failed_epoch(experiment_config, monkeypatch):
    evaluate_epoch = training.evaluate_epoch
    losses = {1: 2.0, 2: 2.0, 3: float("nan")}

    def controlled(model, batches, *, device, epoch):
        result = evaluate_epoch(model, batches, device=device, epoch=epoch)
        return replace(result, loss_sum=losses[epoch] * result.supervised_cells)

    monkeypatch.setattr(training, "evaluate_epoch", controlled)
    config = experiment_config
    run_experiment(config, progress=None)
    directory = Path(config.run_dir)
    best_path = directory / "best.pt"
    best_bytes = best_path.read_bytes()
    config = replace(config, epochs=2)
    run_experiment(config, resume=True, progress=None)
    assert best_path.read_bytes() == best_bytes
    assert read_checkpoint(directory / "last.pt")["best_epoch"] == 1

    best_path.unlink()
    _write(directory / "history.json", [{"epoch": 999}])
    _write(directory / "resolved_config.json", {"epochs": 999})
    recovered = run_experiment(config, resume=True, progress=None)
    assert recovered.resumed_from_epoch == 2 and recovered.best_epoch == 1
    assert read_checkpoint(best_path)["epoch"] == 1
    assert _read(directory / "history.json") == list(recovered.history)
    assert _read(directory / "resolved_config.json") == config.to_dict()

    tracked = {name: (directory / name).read_bytes()
               for name in ("last.pt", "best.pt", "history.json", "resolved_config.json")}
    with pytest.raises(ValueError, match="nonfinite metrics for epoch 3"):
        run_experiment(replace(config, epochs=3), resume=True, progress=None)
    assert {name: (directory / name).read_bytes() for name in tracked} == tracked

    losses[3] = 1.0
    upgraded = run_experiment(replace(config, epochs=3), resume=True, progress=None)
    assert upgraded.best_epoch == read_checkpoint(best_path)["epoch"] == 3
    assert read_checkpoint(directory / "last.pt")["best_metric"] == 1.0

    def fail_validation(*args, **kwargs):
        raise FloatingPointError("validation failed")

    last_bytes, best_bytes = (directory / "last.pt").read_bytes(), best_path.read_bytes()
    monkeypatch.setattr(training, "evaluate_epoch", fail_validation)
    with pytest.raises(FloatingPointError, match="validation failed"):
        run_experiment(replace(config, epochs=4), resume=True, progress=None)
    assert (directory / "last.pt").read_bytes() == last_bytes
    assert best_path.read_bytes() == best_bytes


def test_dual_config_checkpoint_and_resume(experiment_config):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models import DualHeadCellCNN, ModelSpec, create_model
    from cell_recognition.models.architecture import DUAL_HEAD_ARCHITECTURE
    config = replace(experiment_config, architecture=DUAL_HEAD_ARCHITECTURE, selection_metric=DUAL_SELECTION_METRIC)
    assert isinstance(create_model(config.model_spec), DualHeadCellCNN)
    assert sum(p.numel() for p in create_model(config.model_spec).parameters()) == 138785
    with pytest.raises(ValueError, match="selection_metric"):
        replace(config, selection_metric="validation_mean_loss")
    with pytest.raises(ValueError, match="RGB 32"):
        replace(config, embedding_dim=128)
    first = run_experiment(config, progress=None)
    path = Path(config.run_dir)
    last = read_checkpoint(path / "last.pt")
    best = read_checkpoint(path / "best.pt")
    assert last["architecture"] == DUAL_HEAD_ARCHITECTURE
    assert last["selection_metric"] == DUAL_SELECTION_METRIC
    assert last["best_metric"] == first.history[0]["validation"]["visible_nll"]
    loaded = load_model_from_checkpoint(path / "best.pt", device="cpu", expected_spec=config.model_spec)
    assert isinstance(loaded.model, DualHeadCellCNN)
    with pytest.raises(ValueError, match="architecture"):
        load_model_from_checkpoint(path / "best.pt", device="cpu", expected_spec=ModelSpec())
    damaged = {**best, "model_state": {k: v for k, v in best["model_state"].items() if k != "content_head.bias"}}
    torch.save(damaged, path / "invalid.pt")
    with pytest.raises(RuntimeError, match="content_head.bias"):
        load_model_from_checkpoint(path / "invalid.pt", device="cpu")
    with pytest.raises(ValueError, match="Resume configuration differs"):
        run_experiment(replace(config, architecture=ModelSpec().architecture,
                               selection_metric="validation_mean_loss", epochs=2), resume=True, progress=None)
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert resumed.resumed_from_epoch == 1 and resumed.history[:1] == first.history
    assert resumed.optimizer_updates > first.optimizer_updates
    assert resumed.best_epoch == min(range(1, 3), key=lambda i: resumed.history[i-1]["validation"]["visible_nll"])
    assert read_checkpoint(path / "last.pt")["optimizer_state"]["state"]


def test_dual_checkpoint_selection_uses_visible_nll_and_failure_preserves_files(experiment_config, monkeypatch):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models.architecture import DUAL_HEAD_ARCHITECTURE
    evaluate = training.evaluate_epoch
    def controlled(model, batches, *, device, epoch):
        result = evaluate(model, batches, device=device, epoch=epoch)
        # Opposite ranking from the factorized objective.
        diagnostic = replace(result.dual, visible_nll={1: 2., 2: 1.}[epoch],
                             combined_objective={1: 1., 2: 2.}[epoch])
        return replace(result, dual=diagnostic)
    monkeypatch.setattr(training, "evaluate_epoch", controlled)
    config = replace(experiment_config, architecture=DUAL_HEAD_ARCHITECTURE,
                     selection_metric=DUAL_SELECTION_METRIC, epochs=2)
    result = run_experiment(config, progress=None)
    path = Path(config.run_dir)
    assert result.best_epoch == read_checkpoint(path / "best.pt")["epoch"] == 2
    original = {name: (path / name).read_bytes() for name in ("last.pt", "best.pt", "history.json")}
    def fail(*args, **kwargs):
        raise FloatingPointError("validation failed")
    monkeypatch.setattr(training, "evaluate_epoch", fail)
    with pytest.raises(FloatingPointError, match="validation failed"):
        run_experiment(replace(config, epochs=3), resume=True, progress=None)
    assert original == {name: (path / name).read_bytes() for name in original}


def test_board_context_config_registry_and_template(tmp_path):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models import BoardContextNet, create_model
    from cell_recognition.models.architecture import BOARD_CONTEXT_ARCHITECTURE
    template = TEMPLATE.with_name("board_context.toml")
    config = load_config(template)
    assert BOARD_CONTEXT_ARCHITECTURE == "board-context-net-v1" == config.architecture
    assert Path(config.dataset_root) == template.parents[1] / "datasets" / "development"
    assert Path(config.run_dir) == template.parents[1] / "runs" / "development_board_context"
    assert (config.epochs, config.cell_budget, config.seed, config.workers, config.device) == (100, 2048, 42, 0, "auto")
    assert (config.optimizer, config.learning_rate, config.weight_decay, config.precision) == ("adamw", 0.001, 0.0001, "fp32")
    assert config.selection_metric == ACCURACY_SELECTION_METRIC
    direct = TrainingConfig(tmp_path / "dataset", tmp_path / "run", architecture=BOARD_CONTEXT_ARCHITECTURE)
    assert direct.selection_metric == ACCURACY_SELECTION_METRIC and direct.device == "auto"
    model = create_model(config.model_spec)
    assert isinstance(model, BoardContextNet)
    assert sum(p.numel() for p in model.parameters()) == 148129
    for change in ({"input_width": 16}, {"embedding_dim": 32}, {"output_taxonomy": "other"},
                   {"selection_metric": "validation_mean_loss"}):
        with pytest.raises(ValueError):
            replace(config, **change)


def test_board_context_checkpoint_load_resume_and_compatibility(experiment_config):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.data import collate_boards
    from cell_recognition.models import BoardContextNet, ModelSpec
    from cell_recognition.models.architecture import BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE
    config = replace(experiment_config, architecture=BOARD_CONTEXT_ARCHITECTURE, selection_metric=DUAL_SELECTION_METRIC)
    first = run_experiment(config, progress=None)
    directory = Path(config.run_dir)
    last, best = (read_checkpoint(directory / name) for name in ("last.pt", "best.pt"))
    assert last["architecture"] == BOARD_CONTEXT_ARCHITECTURE and last["selection_metric"] == DUAL_SELECTION_METRIC
    assert best["best_metric"] == first.history[0]["validation"]["visible_nll"]
    assert last["optimizer_state"]["state"] and last["rng_state"]
    batch = collate_boards([TorchBoardDataset(BoardDataset(config.dataset_root, "val"))[0]])
    source = Path(config.dataset_root)
    moved = source.with_name("moved_context_dataset")
    source.rename(moved)
    try:
        loaded = load_model_from_checkpoint(directory / "best.pt", device="cpu", expected_spec=config.model_spec)
        assert isinstance(loaded.model, BoardContextNet)
        assert loaded.metadata["labels"] == last["labels"]
        with torch.inference_mode():
            expected = first.model(batch.images, batch.board_offsets, batch.extraction_valid)
            actual = loaded.model(batch.images, batch.board_offsets, batch.extraction_valid)
        for x, y in zip(expected, actual, strict=True):
            torch.testing.assert_close(x, y)
        with pytest.raises(ValueError, match="architecture"):
            load_model_from_checkpoint(directory / "best.pt", device="cpu", expected_spec=ModelSpec())
        with pytest.raises(ValueError, match="architecture"):
            load_model_from_checkpoint(directory / "best.pt", device="cpu",
                                       expected_spec=ModelSpec(architecture=DUAL_HEAD_ARCHITECTURE))
        damaged = {**best, "model_state": {k: v for k, v in best["model_state"].items() if k != "context_projection.0.bias"}}
        torch.save(damaged, directory / "invalid.pt")
        with pytest.raises(RuntimeError, match="context_projection"):
            load_model_from_checkpoint(directory / "invalid.pt", device="cpu")
    finally:
        moved.rename(source)
    for architecture, criterion in ((ModelSpec().architecture, "validation_mean_loss"),
                                    (DUAL_HEAD_ARCHITECTURE, DUAL_SELECTION_METRIC)):
        with pytest.raises(ValueError, match="Resume configuration differs"):
            run_experiment(replace(config, architecture=architecture, selection_metric=criterion, epochs=2),
                           resume=True, progress=None)
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert resumed.resumed_from_epoch == 1 and resumed.history[:1] == first.history
    assert resumed.optimizer_updates > first.optimizer_updates
    assert resumed.best_epoch == min(range(1, 3), key=lambda i: resumed.history[i-1]["validation"]["visible_nll"])
    state = read_checkpoint(directory / "last.pt")
    assert state["epoch"] == 2 and state["optimizer_updates"] == resumed.optimizer_updates
    assert state["optimizer_state"]["state"]
    for key, saved in last["optimizer_state"]["state"].items():
        assert state["optimizer_state"]["state"][key]["step"].item() > saved["step"].item()


def test_board_context_selection_and_failed_epoch_protects_checkpoints(experiment_config, monkeypatch):
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models import BoardContextNet
    from cell_recognition.models.architecture import BOARD_CONTEXT_ARCHITECTURE
    evaluate = training.evaluate_epoch
    def controlled(model, batches, *, device, epoch):
        result = evaluate(model, batches, device=device, epoch=epoch)
        diagnostic = replace(result.dual, visible_nll={1: 2., 2: 1.}[epoch],
                             combined_objective={1: 1., 2: 2.}[epoch])
        return replace(result, dual=diagnostic)
    monkeypatch.setattr(training, "evaluate_epoch", controlled)
    config = replace(experiment_config, architecture=BOARD_CONTEXT_ARCHITECTURE,
                     selection_metric=DUAL_SELECTION_METRIC, epochs=2)
    result = run_experiment(config, progress=None)
    path = Path(config.run_dir)
    assert result.best_epoch == read_checkpoint(path / "best.pt")["epoch"] == 2
    names = ("last.pt", "best.pt", "history.json", "resolved_config.json")
    before = {name: (path / name).read_bytes() for name in names}
    original_forward = BoardContextNet.forward
    def bad_logits(self, images, offsets, valid):
        output = original_forward(self, images, offsets, valid)
        return type(output)(output.surface_logits * float("nan"), output.content_logits)
    monkeypatch.setattr(BoardContextNet, "forward", bad_logits)
    with pytest.raises(FloatingPointError, match=r"Nonfinite logits.*epoch 3, batch 1"):
        run_experiment(replace(config, epochs=3), resume=True, progress=None)
    assert before == {name: (path / name).read_bytes() for name in names}


def test_extraction_provenance_fresh_and_legacy_resume(experiment_config, monkeypatch):
    from cell_recognition import experiment
    from cell_recognition.checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR

    config = experiment_config
    run_experiment(config, progress=None)
    path = Path(config.run_dir) / 'last.pt'
    state = read_checkpoint(path)
    assert state['extraction_implementation'] == TORCH_EXTRACTOR
    assert load_model_from_checkpoint(path, device='cpu').metadata['extraction_implementation'] == TORCH_EXTRACTOR
    # A checkpoint without the optional marker predates device extraction.
    del state['extraction_implementation']
    torch.save(state, path)
    assert load_model_from_checkpoint(path, device='cpu').metadata['extraction_implementation'] == REFERENCE_EXTRACTOR
    chosen = []
    original = experiment.TorchBoardDataset
    class RecordingReferenceDataset(original):
        def __init__(self, *args, **kwargs):
            chosen.append(True)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(experiment, 'TorchBoardDataset', RecordingReferenceDataset)
    run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert len(chosen) == 2
    assert read_checkpoint(path)['extraction_implementation'] == REFERENCE_EXTRACTOR


def _controlled_validation(monkeypatch, values):
    evaluate = training.evaluate_epoch
    calls = []
    def controlled(model, batches, *, device, epoch, **kwargs):
        calls.append(epoch)
        result = evaluate(model, batches, device=device, epoch=epoch, **kwargs)
        value = values[epoch - 1]
        if result.dual is None:
            return replace(result, loss_sum=value * result.supervised_cells)
        return replace(result, dual=replace(result.dual, visible_nll=value))
    monkeypatch.setattr(training, 'evaluate_epoch', controlled)
    return calls


@pytest.mark.parametrize('architecture', [
    'independent-cell-cnn-v1', 'dual-head-cell-cnn-v1', 'board-context-net-v1',
])
def test_early_stopping_shared_across_architectures(experiment_config, monkeypatch, architecture):
    calls = _controlled_validation(monkeypatch, [2., 2., 2., 1.])
    config = replace(experiment_config, architecture=architecture, selection_metric=(SELECTION_METRIC if architecture == "independent-cell-cnn-v1"
                                 else "validation_visible_nll"),
                     epochs=4, patience=2)
    result = run_experiment(config, progress=None)
    last = read_checkpoint(Path(config.run_dir) / 'last.pt')
    best = read_checkpoint(Path(config.run_dir) / 'best.pt')
    assert calls == [1, 2, 3]
    assert result.completed_epochs == last['epoch'] == 3
    assert result.stopping_reason == last['stopping_reason'] == 'early_stopping'
    assert last['epochs_without_improvement'] == 2
    assert best['epoch'] == last['best_epoch'] == 1
    assert best['epochs_without_improvement'] == 0
    assert last['history'][-1]['stopping_reason'] == 'early_stopping'


@pytest.mark.parametrize('values,patience,completed,best,counter,reason', [
    ([4., 4., 4., 4.], None, 4, 1, 3, 'epoch_limit'),
    ([4., 3., 2., 1.], 1, 4, 4, 0, 'epoch_limit'),
    ([3., 3., 2., 2., 2.], 2, 5, 3, 2, 'early_stopping'),
    ([3., 3., 2.], 1, 2, 1, 1, 'early_stopping'),
])
def test_early_stopping_sequences(experiment_config, monkeypatch, values, patience, completed, best, counter, reason):
    _controlled_validation(monkeypatch, values)
    config = replace(experiment_config, epochs=len(values), patience=patience)
    result = run_experiment(config, progress=None)
    last = read_checkpoint(Path(config.run_dir) / 'last.pt')
    saved_best = read_checkpoint(Path(config.run_dir) / 'best.pt')
    assert (result.completed_epochs, result.best_epoch, result.epochs_without_improvement, result.stopping_reason) == (completed, best, counter, reason)
    assert (last['epoch'], last['best_epoch'], last['epochs_without_improvement'], last['stopping_reason']) == (completed, best, counter, reason)
    assert saved_best['epoch'] == best


def test_patience_resume_before_and_after_stop(experiment_config, monkeypatch):
    calls = _controlled_validation(monkeypatch, [2., 2., 2., 1.])
    config = replace(experiment_config, epochs=2, patience=2)
    first = run_experiment(config, progress=None)
    assert first.completed_epochs == 2 and first.epochs_without_improvement == 1
    path = Path(config.run_dir) / 'last.pt'
    best_bytes = (path.parent / 'best.pt').read_bytes()
    resumed = run_experiment(replace(config, epochs=4), resume=True, progress=None)
    assert resumed.resumed_from_epoch == 2 and resumed.completed_epochs == 3
    assert resumed.stopping_reason == 'early_stopping' and calls == [1, 2, 3]
    assert (path.parent / 'best.pt').read_bytes() == best_bytes
    last_bytes = path.read_bytes()
    again = run_experiment(replace(config, epochs=5), resume=True, progress=None)
    assert again.completed_epochs == 3 and again.stopping_reason == 'early_stopping'
    assert calls == [1, 2, 3] and path.read_bytes() == last_bytes
    with pytest.raises(ValueError, match='Resume configuration differs: patience'):
        run_experiment(replace(config, epochs=5, patience=None), resume=True, progress=None)


def test_legacy_checkpoint_recovers_counter_and_reference_extractor(experiment_config, monkeypatch):
    from cell_recognition import experiment
    from cell_recognition.checkpoints import REFERENCE_EXTRACTOR
    _controlled_validation(monkeypatch, [2., 2., 2.])
    config = replace(experiment_config, epochs=2, patience=None)
    run_experiment(config, progress=None)
    path = Path(config.run_dir) / 'last.pt'
    state = read_checkpoint(path)
    # The saved current and best configs may share one dictionary: both are
    # assigned from the same resolved config when the best epoch is selected.
    assert state['config']['patience'] is None
    assert state['best_config']['patience'] is None
    state['best_config'] = dict(state['best_config'])
    state['config'].pop('patience')
    state['best_config'].pop('patience')
    for key in ('stopping_reason', 'epochs_without_improvement', 'extraction_implementation'):
        state.pop(key, None)
    for row in state['history']:
        row.pop('stopping_reason', None)
        row.pop('epochs_without_improvement', None)
    torch.save(state, path)
    called = []
    original = experiment.TorchBoardDataset
    class ReferenceDataset(original):
        def __init__(self, *args, **kwargs):
            called.append(True)
            super().__init__(*args, **kwargs)
    monkeypatch.setattr(experiment, 'TorchBoardDataset', ReferenceDataset)
    result = run_experiment(replace(config, epochs=3), resume=True, progress=None)
    last = read_checkpoint(path)
    assert called == [True, True]
    assert result.epochs_without_improvement == last['epochs_without_improvement'] == 2
    assert last['extraction_implementation'] == REFERENCE_EXTRACTOR
    assert last['config']['patience'] is None
    assert 'patience' not in last['best_config']
    best = read_checkpoint(path.parent / 'best.pt')
    assert best['epoch'] == 1 and 'patience' not in best['config']
    assert 'extraction_implementation' not in best
    assert load_model_from_checkpoint(path.parent / 'best.pt', device='cpu').metadata[
        'extraction_implementation'] == REFERENCE_EXTRACTOR


@pytest.mark.parametrize('patience', [0, -1, True, 1.5, '2'])
def test_invalid_patience(experiment_config, patience):
    with pytest.raises(ValueError, match='patience'):
        replace(experiment_config, patience=patience)


def test_resume_rejects_stopping_counter_inconsistent_with_history(experiment_config, monkeypatch):
    _controlled_validation(monkeypatch, [2., 2.])
    config = replace(experiment_config, epochs=2, patience=3)
    run_experiment(config, progress=None)
    path = Path(config.run_dir) / 'last.pt'
    state = read_checkpoint(path)
    state['epochs_without_improvement'] = 0
    torch.save(state, path)
    with pytest.raises(ValueError, match='counter disagrees'):
        run_experiment(replace(config, epochs=3), resume=True, progress=None)


@pytest.mark.parametrize("changes", [
    {"scheduler": "step"}, {"cosine_t_max": 0}, {"cosine_t_max": True},
    {"cosine_eta_min": -1}, {"cosine_eta_min": float("nan")},
    {"cosine_eta_min": float("inf")}, {"scheduler": "cosine", "cosine_eta_min": .002},
])
def test_scheduler_config_validation(experiment_config, changes):
    with pytest.raises(ValueError):
        replace(experiment_config, **changes)


def test_cosine_resume_horizon_and_checkpoint(experiment_config):
    config = replace(experiment_config, scheduler="cosine", cosine_t_max=2, epochs=1)
    continuous_config = replace(config, run_dir=Path(config.run_dir).with_name("cosine_continuous"), epochs=4)
    continuous = run_experiment(continuous_config, progress=None)
    first = run_experiment(config, progress=None)
    state = read_checkpoint(Path(config.run_dir) / "last.pt")
    assert state["scheduler_state"]["last_epoch"] == 1
    assert state["optimizer_state"]["param_groups"][0]["lr"] == pytest.approx(.000505)
    assert "scheduler_state" not in read_checkpoint(Path(config.run_dir) / "best.pt")
    for change in ({"scheduler": "none"}, {"cosine_t_max": 3}, {"cosine_eta_min": 0.0}):
        with pytest.raises(ValueError, match="Resume configuration differs"):
            run_experiment(replace(config, epochs=4, **change), resume=True, progress=None)
    resumed = run_experiment(replace(config, epochs=4), resume=True, progress=None)
    assert resumed.history[:1] == first.history
    expected = [.001, .000505, .00001, .00001]
    assert [row["learning_rate"] for row in resumed.history] == pytest.approx(expected)
    assert [row["learning_rate"] for row in continuous.history] == pytest.approx(expected)
    state = read_checkpoint(Path(config.run_dir) / "last.pt")
    assert state["scheduler_state"]["last_epoch"] == 2
    for key, value in continuous.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[key], value)


def test_legacy_constant_scheduler_checkpoint(experiment_config):
    config = experiment_config
    run_experiment(config, progress=None)
    path = Path(config.run_dir) / "last.pt"
    state = read_checkpoint(path)
    scheduler_fields = ("scheduler", "cosine_t_max", "cosine_eta_min")
    for settings in (state["config"], state["best_config"]):
        assert all(key in settings for key in scheduler_fields)
    for settings in (state["config"], state["best_config"]):
        for key in scheduler_fields:
            settings.pop(key, None)
    for row in state["history"]:
        row.pop("learning_rate")
    torch.save(state, path)
    assert read_checkpoint(path)["config"].get("scheduler") is None
    load_model_from_checkpoint(path, device="cpu")
    with pytest.raises(ValueError, match="Resume configuration differs"):
        run_experiment(replace(config, epochs=2, scheduler="cosine"), resume=True, progress=None)
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert "learning_rate" not in resumed.history[0]
    assert resumed.history[1]["learning_rate"] == pytest.approx(config.learning_rate)
    assert "scheduler_state" not in read_checkpoint(path)


@pytest.mark.parametrize("architecture", [
    "independent-cell-cnn-v1", "dual-head-cell-cnn-v1", "board-context-net-v1",
])
def test_cosine_early_stopping_across_architectures(experiment_config, monkeypatch, architecture):
    calls = _controlled_validation(monkeypatch, [2., 2., 2.])
    config = replace(experiment_config, architecture=architecture, selection_metric=(SELECTION_METRIC if architecture == "independent-cell-cnn-v1"
                                 else "validation_visible_nll"),
                     scheduler="cosine", cosine_t_max=2, epochs=3, patience=1)
    result = run_experiment(config, progress=None)
    assert calls == [1, 2]
    assert result.stopping_reason == "early_stopping"
    assert [row["learning_rate"] for row in result.history] == pytest.approx([.001, .000505])
    state = read_checkpoint(Path(config.run_dir) / "last.pt")
    assert state["scheduler_state"]["last_epoch"] == 2
    assert state["optimizer_state"]["param_groups"][0]["lr"] == pytest.approx(.00001)
    assert run_experiment(replace(config, epochs=4), resume=True, progress=None).completed_epochs == 2


def _adaptive_config(base, **overrides):
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
    values = dict(dataset_root=base.dataset_root, run_dir=base.run_dir,
                  architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
                  epochs=base.epochs, cell_budget=base.cell_budget, device='cpu')
    return TrainingConfig(**(values | overrides))


def test_adaptive_configuration_and_factory(experiment_config):
    from cell_recognition.models import AdaptiveSurfaceFiLMNet, ModelSpec, create_model
    from cell_recognition.config import DUAL_SELECTION_METRIC
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE

    config = _adaptive_config(experiment_config, device=None)
    assert config.device == 'auto'
    assert config.selection_metric == ACCURACY_SELECTION_METRIC
    assert config.model_spec == ModelSpec(architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    assert config.model_spec.is_adaptive
    assert config.model_spec.embedding_dim == 128
    assert config.model_spec.input_height is config.model_spec.input_width is None
    assert config.extraction_options == dict(extraction_mode='adaptive', extraction_method='hybrid',
                                             output_height=None, output_width=None)
    assert config.preprocessing == dict(extractor='adaptive-lattice-v1', height=None, width=None,
                                         extraction_method='hybrid', min_size=8, max_size=32,
                                         size_policy='rounded-mean-pitch-square-v1', source_dtype='uint8',
                                         layout='NCHW', channel_order='RGB', tensor_dtype='float32', divisor=255)
    assert TrainingConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    assert isinstance(create_model(config.model_spec), AdaptiveSurfaceFiLMNet)
    template = load_config(TEMPLATE.with_name('adaptive_surface_film.toml'))
    assert template.model_spec == config.model_spec
    assert template.extraction_options == config.extraction_options
    assert replace(config, extraction_method='fractional').preprocessing['extraction_method'] == 'fractional'


@pytest.mark.parametrize('overrides,diagnostic', [
    ({'input_height': 32}, 'variable RGB'),
    ({'input_width': 16}, 'variable RGB'),
    ({'embedding_dim': 64}, '128-dimensional'),
    ({'input_channels': 1}, 'variable RGB'),
    ({'extraction_height': 32}, 'fixed extraction dimensions'),
    ({'extraction_width': 32}, 'fixed extraction dimensions'),
    ({'extraction_method': 'nearest'}, 'extraction_method'),
    ({'selection_metric': 'validation_mean_loss'}, 'selection_metric'),
])
def test_invalid_adaptive_configuration(experiment_config, overrides, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        _adaptive_config(experiment_config, **overrides)


def test_fixed_checkpoint_legacy_extraction_settings(experiment_config):
    config = experiment_config
    with pytest.raises(ValueError, match='fractional extraction_method'):
        replace(config, extraction_method='hybrid')
    run_experiment(config, progress=None)
    path = Path(config.run_dir) / 'last.pt'
    state = read_checkpoint(path)
    # Pre-CR.5c fixed checkpoints have no explicit extraction_method.
    for key in ('config', 'best_config'):
        state[key] = {k: v for k, v in state[key].items() if k != 'extraction_method'}
    torch.save(state, path)
    assert read_checkpoint(path)['preprocessing'] == config.preprocessing
    assert isinstance(load_model_from_checkpoint(path, device='cpu').model, IndependentCellCNN)
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert resumed.resumed_from_epoch == 1
    assert read_checkpoint(path)['config']['extraction_method'] == 'fractional'


@pytest.mark.parametrize('method', ['hybrid', 'fractional'])
def test_adaptive_train_checkpoint_resume(experiment_config, monkeypatch, method):
    from cell_recognition import experiment
    from cell_recognition.models import AdaptiveSurfaceFiLMNet
    from cell_recognition.checkpoints import TORCH_EXTRACTOR
    from test_adaptive_data import _rewrite_resolution

    root = Path(experiment_config.dataset_root)
    _rewrite_resolution(root, '000001', body=18, path='scaled', requested=13.68)
    config = _adaptive_config(experiment_config, extraction_method=method, cell_budget=2048,
                              scheduler='cosine', cosine_t_max=2, context_aggregation='min_max')
    calls, options = [], []
    original = AdaptiveSurfaceFiLMNet.forward
    original_dataset = experiment.NativeBoardDataset

    class RecordingDataset(original_dataset):
        def __init__(self, source, **kwargs):
            options.append(kwargs)
            super().__init__(source, **kwargs)

    def record(self, images, offsets, valid):
        calls.append((self.training, tuple(images.shape), offsets.tolist(), valid.tolist()))
        return original(self, images, offsets, valid)

    monkeypatch.setattr(experiment, 'NativeBoardDataset', RecordingDataset)
    monkeypatch.setattr(AdaptiveSurfaceFiLMNet, 'forward', record)
    training.seed_training(config.seed)
    initial = AdaptiveSurfaceFiLMNet().state_dict()
    result = run_experiment(config, progress=None)
    assert options == [config.extraction_options] * 2
    assert {shape[-1] for train, shape, _, _ in calls if train} == {14, 21}
    assert sum(train for train, *_ in calls) == 2
    for _, shape, offsets, valid in calls:
        assert offsets == [0, shape[0]] and all(valid)
    assert result.optimizer_updates == 2
    assert result.history[0]['validation']['dual']['content_count'] == 30
    for prefix in ('encoder.', 'context_projection.', 'film.', 'surface_head.', 'content_head.'):
        assert any(not torch.equal(value, initial[key]) for key, value in result.model.state_dict().items()
                   if key.startswith(prefix)), prefix

    directory = Path(config.run_dir)
    last = read_checkpoint(directory / 'last.pt')
    assert last['extraction_implementation'] == TORCH_EXTRACTOR
    assert last['preprocessing'] == config.preprocessing
    assert last['model_config']['input_height'] is None
    assert last['config'] == config.to_dict()
    for name in ('last.pt', 'best.pt'):
        loaded = load_model_from_checkpoint(directory / name, device='cpu', expected_spec=config.model_spec)
        assert isinstance(loaded.model, AdaptiveSurfaceFiLMNet)
        assert loaded.model.context_aggregation == 'min_max'
        assert loaded.metadata['preprocessing'] == config.preprocessing
        assert not loaded.model.training
        for key, value in result.model.state_dict().items():
            torch.testing.assert_close(loaded.model.state_dict()[key], value, rtol=0, atol=0)

    legacy = dict(last, config={k: v for k, v in last['config'].items() if k != 'context_aggregation'})
    legacy_path = directory / 'legacy.pt'
    torch.save(legacy, legacy_path)
    assert load_model_from_checkpoint(legacy_path, device='cpu').model.context_aggregation == 'mean_std'
    with pytest.raises(ValueError, match='Resume configuration differs: context_aggregation'):
        run_experiment(replace(config, epochs=2, context_aggregation='mean_std'), resume=True, progress=None)

    other = 'fractional' if method == 'hybrid' else 'hybrid'
    with pytest.raises(ValueError, match='Resume configuration differs: extraction_method'):
        run_experiment(replace(config, epochs=2, extraction_method=other), resume=True, progress=None)
    for mutation, match in [
        ({'preprocessing': {**last['preprocessing'], 'extraction_method': other}}, 'preprocessing contract'),
        ({'config': {k: v for k, v in last['config'].items() if k != 'extraction_method'}}, 'complete resolved'),
        ({'model_config': {**last['model_config'], 'input_height': 32}}, 'variable RGB'),
    ]:
        invalid = directory / 'invalid.pt'
        torch.save(last | mutation, invalid)
        with pytest.raises(ValueError, match=match):
            read_checkpoint(invalid)
    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    continuous = run_experiment(replace(config, epochs=2, run_dir=directory.with_name('continuous')), progress=None)
    assert resumed.resumed_from_epoch == 1
    assert resumed.optimizer_updates == continuous.optimizer_updates == 4
    for key, value in continuous.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[key], value, rtol=0, atol=0)
    for field in ('train', 'validation', 'learning_rate'):
        assert resumed.history[-1][field] == continuous.history[-1][field]


@pytest.mark.parametrize("architecture", [
    "independent-cell-cnn-v1", "dual-head-cell-cnn-v1", "board-context-net-v1",
    "adaptive-surface-film-net-v1",
])
def test_accuracy_selection_and_patience(experiment_config, monkeypatch, architecture):
    evaluate = training.evaluate_epoch
    # Loss improves at every epoch, but accuracy ties and then declines.
    accuracies = [.4, .6, .6, .5, .9]

    def controlled(model, batches, *, device, epoch, **kwargs):
        result = evaluate(model, batches, device=device, epoch=epoch, **kwargs)
        value = accuracies[epoch - 1]
        result = replace(result, classification=replace(result.classification, accuracy=value))
        if result.dual is None:
            return replace(result, loss_sum=(6 - epoch) * result.supervised_cells)
        return replace(result, dual=replace(result.dual, visible_nll=6 - epoch))

    monkeypatch.setattr(training, "evaluate_epoch", controlled)
    config = TrainingConfig(experiment_config.dataset_root, experiment_config.run_dir,
                            architecture=architecture, epochs=3, patience=2, device="cpu")
    assert config.selection_metric == ACCURACY_SELECTION_METRIC
    first = run_experiment(config, progress=None)
    assert (first.best_epoch, first.best_metric, first.epochs_without_improvement) == (2, .6, 1)
    resumed = run_experiment(replace(config, epochs=5), resume=True, progress=None)
    assert (resumed.completed_epochs, resumed.best_epoch, resumed.best_metric) == (4, 2, .6)
    assert resumed.stopping_reason == "early_stopping"
    assert read_checkpoint(Path(config.run_dir) / "best.pt")["epoch"] == 2
    assert read_checkpoint(Path(config.run_dir) / "last.pt")["epochs_without_improvement"] == 2
    again = run_experiment(replace(config, epochs=6), resume=True, progress=None)
    assert again.completed_epochs == 4
    legacy = SELECTION_METRIC if architecture == "independent-cell-cnn-v1" else "validation_visible_nll"
    with pytest.raises(ValueError, match="Resume configuration differs: selection_metric"):
        run_experiment(replace(config, epochs=6, selection_metric=legacy), resume=True, progress=None)


@pytest.mark.parametrize("strategy", ["sampled_pairs", "direct_prototypes"])
def test_prototype_training_entrypoint_resume_and_evaluation(experiment_config, monkeypatch, strategy):
    from cell_recognition.models import AdaptiveSurfaceProtoNet
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
    from cell_recognition.data import NativeBoardDataset, make_board_loader
    from cell_recognition.training import evaluate_epoch
    from cell_recognition import prototype_training

    root = Path(experiment_config.dataset_root)
    config = TrainingConfig(root, root.parent / 'proto-run', architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
                            epochs=3, cell_budget=30, device='cpu', seed=42,
                            prototype={'supervision_strategy': strategy, 'max_pairs_per_board': 0 if strategy == 'direct_prototypes' else 8,
                                       'consistency_weight': 0.3 if strategy == 'direct_prototypes' else 1.,
                                       'weights': {'content': 2.5, 'relation': 0.8, 'metric': 0. if strategy == 'direct_prototypes' else 0.25}, 'curriculum': {
                                'reference_dropout': 0., 'group_dropout': 0., 'singleton_probability': 0.,
                                'incorrect_digit_probability': 0., 'blank_contamination_probability': 0.}})
    training.seed_training(config.seed)
    initial = {k: v.clone() for k, v in AdaptiveSurfaceProtoNet().state_dict().items()}
    calls = []
    objectives = {}
    relation_means = {}
    original = training.training_forward
    def record(*args, **kwargs):
        calls.append((kwargs['epoch'], kwargs['seed']))
        result = original(*args, **kwargs)
        objectives.setdefault(kwargs['epoch'], []).append(result.losses.loss.detach().item())
        relation_means.setdefault(kwargs['epoch'], []).append({name: (getattr(result.losses, name).mean.detach().item()
            if getattr(result.losses, name).mean is not None else 0.) for name in
            (('relation', 'cell_relation', 'consistency') if strategy == 'direct_prototypes' else ('relation',))})
        return result
    monkeypatch.setattr(training, 'training_forward', record)
    continuous = run_experiment(config, progress=None)
    assert [row['train']['prototype']['phase'] for row in continuous.history] == [1, 2, 3]
    assert all(row['train']['optimizer_updates'] > 1 for row in continuous.history)
    assert all('prototype' not in row['validation'] for row in continuous.history)
    assert len(set(calls)) == len(calls)
    assert all(np.isfinite(row['train']['last_step_loss']) for row in continuous.history)
    for row in continuous.history:
        report = row['train']
        objective = report['prototype']['optimization_objective']
        assert objective['count'] == report['optimizer_updates'] == len(objectives[row['epoch']])
        assert objective['sum'] == pytest.approx(sum(objectives[row['epoch']]))
        assert report['mean_loss'] == pytest.approx(objective['sum'] / objective['count'])
        assert report['classification_mean_loss'] == report['dual']['combined_objective']
        assert report['mean_loss'] != pytest.approx(report['classification_mean_loss'])
        saved_losses = report['prototype']['losses']
        for name in relation_means[row['epoch']][0]:
            item = saved_losses[name]
            assert item['count'] == item['positive_count'] + item['negative_count']
            if item['count']:
                assert item['mean'] == pytest.approx(sum(x[name] for x in relation_means[row['epoch']]) / objective['count'])
        if strategy == 'direct_prototypes':
            assert saved_losses['relation']['mean'] == pytest.approx(saved_losses['cell_relation']['mean'] + .3 * saved_losses['consistency']['mean'])
    for prefix in ('encoder.', 'content_head.', 'surface_head.', 'relation.', 'fusion.'):
        assert any(not torch.equal(value, initial[key]) for key, value in continuous.model.state_dict().items()
                   if key.startswith(prefix)), prefix
    path = Path(config.run_dir)
    state = read_checkpoint(path / 'last.pt')
    assert state['config']['prototype'] == config.prototype
    from copy import deepcopy
    historical = deepcopy(state)
    historical['config']['prototype'].pop('reference_policy')
    historical['config']['prototype']['reference_limit'] = 32
    with pytest.raises(ValueError, match='historical capped'):
        _check_resume(historical, config, state['dataset'])
    assert _read(path / 'resolved_config.json')['prototype'] == config.prototype
    loaded = load_model_from_checkpoint(path / 'best.pt', device='cpu')
    source = NativeBoardDataset(BoardDataset(root, 'val'), **config.extraction_options)
    loader = make_board_loader(source, cell_budget=2048, shuffle=False)
    metrics = evaluate_epoch(loaded.model, loader, device='cpu')
    assert metrics.dual is not None and np.isfinite(metrics.visible_nll)
    assert metrics.prototype is None

    resumed_config = replace(config, run_dir=str(root.parent / 'proto-resume'))
    postfixes = []
    class CapturedProgress:
        def __init__(self, **kwargs):
            self.description = kwargs['desc']
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def set_postfix(self, **kwargs):
            postfixes.append((self.description, kwargs['objective']))
        def update(self, count):
            pass
    monkeypatch.setattr(training, 'tqdm', CapturedProgress)
    def interrupt(text):
        if text.startswith('  best epoch'):
            raise RuntimeError('simulated interruption')
    with pytest.raises(RuntimeError, match='simulated interruption'):
        run_experiment(resumed_config, progress=interrupt)
    train_postfixes = [value for description, value in postfixes if description.startswith('train')]
    assert train_postfixes[-1] == f"{continuous.history[0]['train']['mean_loss']:.4f}"
    incompatible = dict(resumed_config.prototype)
    if strategy == 'direct_prototypes':
        incompatible['consistency_weight'] = .6
    else:
        incompatible.update(supervision_strategy='direct_prototypes', max_pairs_per_board=0,
                            weights=incompatible['weights'] | {'metric': 0.0})
    with pytest.raises(ValueError, match='Resume configuration differs: prototype'):
        run_experiment(replace(resumed_config, prototype=incompatible), resume=True, progress=None)
    resumed = run_experiment(resumed_config, resume=True, progress=None)
    assert resumed.resumed_from_epoch == 1
    for key, value in continuous.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[key], value, rtol=0, atol=0)
    assert [row['train'] for row in resumed.history] == [row['train'] for row in continuous.history]
    with pytest.raises(ValueError, match='original epoch target'):
        run_experiment(replace(resumed_config, epochs=4), resume=True, progress=None)
