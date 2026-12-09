import json
from copy import deepcopy
from pathlib import Path

import pytest

from grid_geometry.training import runs
from grid_geometry.evaluation import runs as evaluation_runs
from grid_geometry.models.unet import BASELINE_MODEL_ID, REPRESENTATION_ID
from grid_geometry.config import training_options


@pytest.mark.parametrize("preset", ["smoke", "development"])
def test_workflow_preset_uses_automatic_objective(tmp_path, preset):
    options = training_options(preset)
    assert "occupancy_objective" not in options
    config = runs.training_config(tmp_path, preset, "run", options)
    assert config.occupancy_objective == "balanced_bce"
    assert not config._objective_explicit


def test_training_notebook_uses_automatic_objective():
    notebook = json.loads((Path(__file__).parents[1] / "notebooks" / "02_train.ipynb").read_text())
    cell = next(cell for cell in notebook["cells"]
                if cell["cell_type"] == "code" and "training_config(PROJECT" in "".join(cell["source"]))
    source = "".join(cell["source"])
    assert source.startswith("PRESET = ")
    assert "OCCUPANCY_OBJECTIVE" not in source
    assert '"occupancy_objective"' not in source
    assert "config.occupancy_objective" in source


def test_training_config_and_fresh_run_preflight(tmp_path, monkeypatch):
    config = runs.training_config(tmp_path, "smoke", "run", {"epochs": 2, "batch_size": 8, "amp": True})
    assert config.dataset_root == str((tmp_path / "datasets" / "smoke").resolve())
    assert config.output_dir == str((tmp_path / "runs" / "run").resolve())
    assert (config.epochs, config.batch_size, config.amp) == (2, 8, True)
    seen = []
    monkeypatch.setattr(runs, "validate_training_dataset", lambda root: seen.append(root) or {"split_counts": {"train": 1}})
    assert runs.prepare_training(config)["split_counts"] == {"train": 1}
    assert seen == [tmp_path / "datasets" / "smoke"]
    (tmp_path / "runs" / "run").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="fresh run"):
        runs.prepare_training(config)
    assert len(seen) == 1


def test_complete_invocation_includes_one_preflight(tmp_path, monkeypatch):
    config = runs.training_config(tmp_path, "smoke", "run", {})
    calls = []
    times = iter((10.0, 12.5))
    monkeypatch.setattr(runs.time, "perf_counter", lambda: next(times))
    monkeypatch.setattr(runs, "validate_training_dataset", lambda root: calls.append(root) or {"split_counts": {}})
    monkeypatch.setattr(runs, "train", lambda config, **kwargs: kwargs)
    result = runs.prepare_and_train(config)
    assert result == {"invocation_start": 10.0, "preflight_seconds": 2.5}
    assert calls == [tmp_path / "datasets" / "smoke"]


@pytest.mark.parametrize("dataset,run", [("../data", "run"), ("data", "../run"), (".", "run")])
def test_training_config_rejects_paths(tmp_path, dataset, run):
    with pytest.raises(ValueError, match="single"):
        runs.training_config(tmp_path, dataset, run, {})


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    directory = tmp_path / "runs" / "run"
    directory.mkdir(parents=True)
    for name in ("last.pt", "best.pt"):
        (directory / name).touch()
    last = {"config": {"dataset_root": str(root), "device": "auto", "amp": True},
            "dataset_identity": "identity", "model_id": BASELINE_MODEL_ID, "representation_id": REPRESENTATION_ID,
            "history": [{"epoch": 1}], "epoch": 1, "best_epoch": 1, "best": 0.5,
            "environment": {"device": "cpu"}, "amp_effective": False}
    best = {"config": deepcopy(last["config"]), "dataset_identity": "identity",
            "model_id": BASELINE_MODEL_ID, "representation_id": REPRESENTATION_ID}
    monkeypatch.setattr(runs.torch, "load", lambda path, **kwargs: last if path.name == "last.pt" else best)
    monkeypatch.setattr(runs, "validate_saved_dataset", lambda path: {"input_size": [384, 384]})
    monkeypatch.setattr(runs, "dataset_identity", lambda path: "identity")
    monkeypatch.setattr(evaluation_runs, "dataset_identity", lambda path: "identity")
    return tmp_path / "runs", root, directory, last, best


def test_load_without_training_or_optional_summary(saved_run):
    root_dir, root, directory, last, best = saved_run
    run = runs.load_saved_run(root_dir, "run")
    assert run.dataset_root == root.resolve()
    assert run.state is last and run.best_state is best
    assert run.last_path == directory / "last.pt" and run.best_path == directory / "best.pt"
    assert run.history == [{"epoch": 1}]
    assert run.outcomes["completed_epochs"] == 1 and run.outcomes["best_value"] == 0.5
    assert run.outcomes["device_requested"] == "auto" and run.outcomes["device_effective"] == "cpu"
    assert run.outcomes["amp_requested"] is True and run.outcomes["amp_effective"] is False
    assert run.outcomes["aggregate_samples_per_second"] is None
    assert run.outcomes["successful_updates"] is None


def test_saved_summary_takes_precedence(saved_run):
    root_dir, _, directory, _, _ = saved_run
    (directory / "summary.json").write_text(json.dumps({"stopping_reason": "patience", "best_epoch": 2,
                                                       "aggregate_samples_per_second": {"train": 5.0}}))
    outcomes = runs.load_saved_run(root_dir, "run").outcomes
    assert outcomes["stopping_reason"] == "patience" and outcomes["best_epoch"] == 2
    assert outcomes["aggregate_samples_per_second"] == {"train": 5.0}


@pytest.mark.parametrize("checkpoint,key,value", [
    ("last", "model_id", "other"), ("best", "model_id", "other"),
    ("last", "representation_id", "other"), ("best", "representation_id", "other"),
    ("last", "dataset_identity", ""), ("best", "dataset_identity", "other"),
])
def test_rejects_checkpoint_identity_mismatch(saved_run, checkpoint, key, value):
    root_dir, _, _, last, best = saved_run
    (last if checkpoint == "last" else best)[key] = value
    with pytest.raises(ValueError):
        runs.load_saved_run(root_dir, "run")


def test_rejects_dataset_changes_and_missing_history(saved_run, monkeypatch):
    root_dir, _, _, last, _ = saved_run
    monkeypatch.setattr(runs, "dataset_identity", lambda path: "changed")
    with pytest.raises(ValueError, match="dataset identity"):
        runs.load_saved_run(root_dir, "run")
    monkeypatch.setattr(runs, "dataset_identity", lambda path: "identity")
    monkeypatch.setattr(runs, "validate_saved_dataset", lambda path: {"input_size": [256, 256]})
    with pytest.raises(ValueError, match="384"):
        runs.load_saved_run(root_dir, "run")
    monkeypatch.setattr(runs, "validate_saved_dataset", lambda path: {"input_size": [384, 384]})
    last["history"] = []
    with pytest.raises(ValueError, match="no training history"):
        runs.load_saved_run(root_dir, "run")


def test_missing_checkpoint_and_dataset_config(saved_run):
    root_dir, _, directory, last, _ = saved_run
    (directory / "best.pt").unlink()
    with pytest.raises(FileNotFoundError):
        runs.load_saved_run(root_dir, "run")
    (directory / "best.pt").touch()
    last["config"] = {}
    with pytest.raises(ValueError, match="dataset configuration"):
        runs.load_saved_run(root_dir, "run")


def configure_v2_evaluation(saved_run, monkeypatch):
    from grid_geometry.models.factory import AXIAL_MODEL_ID

    _, _, _, last, best = saved_run
    parameters = {"max_relative_distance": 23}
    for state in (last, best):
        state["model_id"] = AXIAL_MODEL_ID
        state["architecture_parameters"] = dict(parameters)
        state["config"].update(architecture=AXIAL_MODEL_ID, architecture_parameters=dict(parameters))
    monkeypatch.setattr(evaluation_runs, "_validate_dataset", lambda path: (
        {"split_counts": {"train": 0, "val": 0, "test": 1}},
        {"input_size": [384, 384]},
    ))


@pytest.mark.parametrize("checkpoint", ["best", "last"])
def test_independent_evaluation_dataset(saved_run, monkeypatch, checkpoint):
    from grid_geometry.models import factory as architectures

    configure_v2_evaluation(saved_run, monkeypatch)
    root_dir, root, _, last, best = saved_run
    selected_root = root.parent / "independent"
    selected_root.mkdir()
    last["config"]["dataset_root"] = str(root / "no-longer-present")
    selected = best if checkpoint == "best" else last
    selected["model"] = {"saved": "weights"}
    calls = []
    class Model:
        def load_state_dict(self, state, *, strict):
            calls.append((state, strict))
    monkeypatch.setattr(architectures, "create_model", lambda name, parameters: calls.append((name, parameters)) or Model())
    monkeypatch.setattr(evaluation_runs, "dataset_identity", lambda path: "independent identity")
    run = evaluation_runs.load_evaluation_run(root_dir, "run", selected_root, checkpoint)
    assert run.dataset_root == selected_root.resolve()
    assert run.selected_state is selected
    assert run.training_dataset_identity == "identity"
    assert run.evaluation_dataset_identity == "independent identity"
    assert run.checkpoint_path.name == checkpoint + ".pt"
    assert calls == [("PhaseGridUNetAxial", {"max_relative_distance": 23}), ({"saved": "weights"}, True)]


@pytest.mark.parametrize("model_id", [
    "PhaseGridUNet",
    "PhaseGridUNetAxial",
    "PhaseGridUNetDilated",
    "PhaseGridUNetDirectional",
    "PhaseGridUNetLattice",
])
def test_evaluation_loads_supported_architecture(saved_run, monkeypatch, model_id):
    from grid_geometry.models import factory

    root_dir, root, _, last, best = saved_run
    _, parameters = factory.architecture_spec(model_id)
    for state in (last, best):
        state["model_id"] = model_id
        state["architecture_parameters"] = deepcopy(parameters)
        state["config"].update(architecture=model_id, architecture_parameters=deepcopy(parameters))
    loaded = object()
    monkeypatch.setattr(factory, "load_checkpoint_model", lambda state: loaded)
    monkeypatch.setattr(evaluation_runs, "_validate_dataset", lambda path: (
        {"split_counts": {"train": 0, "val": 0, "test": 1}},
        {"input_size": [384, 384]},
    ))
    monkeypatch.setattr(evaluation_runs, "dataset_identity", lambda path: "independent")
    run = evaluation_runs.load_evaluation_run(root_dir, "run", root)
    assert run.model is loaded
    assert run.training_dataset_identity == "identity"
    assert run.evaluation_dataset_identity == "independent"


def test_evaluation_propagates_dataset_validation_failure(saved_run, monkeypatch):
    from grid_geometry.models import factory as architectures

    configure_v2_evaluation(saved_run, monkeypatch)
    root_dir, root, _, _, _ = saved_run
    monkeypatch.setattr(architectures, "load_checkpoint_model", lambda state: object())

    def reject_invalid(path):
        raise ValueError("invalid input_size")

    monkeypatch.setattr(evaluation_runs, "_validate_dataset", reject_invalid)
    with pytest.raises(ValueError, match="invalid input_size"):
        evaluation_runs.load_evaluation_run(root_dir, "run", root)


def test_evaluation_requires_an_available_split(saved_run, monkeypatch):
    from grid_geometry.models import factory as architectures

    configure_v2_evaluation(saved_run, monkeypatch)
    root_dir, root, _, _, _ = saved_run
    monkeypatch.setattr(architectures, "load_checkpoint_model", lambda state: object())
    monkeypatch.setattr(evaluation_runs, "_validate_dataset", lambda path: (
        {"split_counts": {"train": 0, "val": 0, "test": 0}}, {"input_size": [384, 384]},
    ))
    with pytest.raises(ValueError, match="no nonempty validation or test"):
        evaluation_runs.load_evaluation_run(root_dir, "run", root)


def test_v2_evaluation_rejects_incompatible_representation(saved_run, monkeypatch):
    configure_v2_evaluation(saved_run, monkeypatch)
    root_dir, root, _, _, best = saved_run
    best["representation_id"] = "incompatible"
    with pytest.raises(ValueError, match="representation"):
        evaluation_runs.load_evaluation_run(root_dir, "run", root)


def test_v2_evaluation_propagates_strict_state_loading_errors(saved_run, monkeypatch):
    from grid_geometry.models import factory as architectures

    configure_v2_evaluation(saved_run, monkeypatch)
    root_dir, root, _, _, best = saved_run
    best["model"] = {"unexpected": "weights"}
    class Model:
        def load_state_dict(self, state, *, strict):
            assert strict is True
            raise RuntimeError("incompatible state")
    monkeypatch.setattr(architectures, "create_model", lambda *args: Model())
    with pytest.raises(RuntimeError, match="incompatible state"):
        evaluation_runs.load_evaluation_run(root_dir, "run", root)


@pytest.mark.parametrize("damage, message", [
    ("missing_config", "lacks training configuration"),
    ("invalid_objective", "occupancy_objective"),
    ("conflicting_objective", "different occupancy objectives"),
    ("conflicting_supervision", "supervision metadata differs"),
])
def test_evaluation_rejects_selected_checkpoint_objective_metadata(saved_run, damage, message):
    root_dir, root, _, last, best = saved_run
    assert last["config"] is not best["config"]
    assert "occupancy_objective" not in last["config"]
    assert "occupancy_objective" not in best["config"]
    if damage == "missing_config":
        del best["config"]
    elif damage == "invalid_objective":
        best["config"]["occupancy_objective"] = "invalid"
    elif damage == "conflicting_objective":
        best["config"]["occupancy_objective"] = "balanced_bce"
    else:
        best["supervision"] = {"occupancy_objective": "balanced_bce", "critical_region": "invalid"}
    with pytest.raises(ValueError, match=message):
        evaluation_runs.load_evaluation_run(root_dir, "run", root, "best")
