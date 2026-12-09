"""CLI presets, parsing and forwarding without executing workflows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from grid_geometry import cli
from grid_geometry.config import MODEL_NAMES, generation_preset, training_options


def parse(*args):
    return cli.build_parser().parse_args(args)


def test_presets_are_independent():
    assert generation_preset("smoke") == {"train": 80, "val": 20, "test": 20, "seed": 42}
    assert generation_preset("development") == {"train": 4000, "val": 500, "test": 500, "seed": 43}
    assert generation_preset("evaluation_only") == {"train": 0, "val": 0, "test": 1000, "seed": 44}
    options = training_options("smoke")
    assert (options["epochs"], options["cosine_t_max"], options["batch_size"], options["patience"]) == (2, 2, 8, 10)
    development = training_options("development")
    assert (development["epochs"], development["cosine_t_max"], development["batch_size"], development["patience"]) == (100, 100, 16, 20)
    options["architecture_parameters"]["changed"] = True
    assert training_options("smoke")["architecture_parameters"] == {}
    values = generation_preset("smoke")
    values["train"] = 0
    assert generation_preset("smoke")["train"] == 80


def test_defaults_and_parsing_does_not_execute_workflows():
    with patch.object(cli, "run_generate") as generate, patch.object(cli, "run_train") as train, patch.object(cli, "run_evaluate") as evaluate:
        generation = parse("generate")
        training = parse("train")
        evaluation = parse("evaluate")
    assert (generation.preset, generation.png_compression) == ("smoke", 1)
    assert (training.preset, training.model, training.device, training.amp) == ("smoke", "PhaseGridUNetDilated", "auto", True)
    assert (evaluation.preset, evaluation.checkpoint, evaluation.limit, evaluation.seed) == ("smoke", "best", None, 42)
    generate.assert_not_called()
    train.assert_not_called()
    evaluate.assert_not_called()


@pytest.mark.parametrize("args", [
    ("generate", "--train", "-1"),
    ("generate", "--val", "-1"),
    ("generate", "--test", "-1"),
    ("generate", "--seed", "-1"),
    ("generate", "--workers", "0"),
    ("generate", "--png-compression", "10"),
    ("generate", "--png-compression", "-1"),
    ("generate", "--dataset-name", "../escape"),
    ("train", "--run-name", "."),
    ("train", "--dataset-name", "a/b"),
    ("train", "--epochs", "0"),
    ("train", "--batch-size", "0"),
    ("train", "--workers", "-1"),
    ("train", "--patience", "0"),
    ("train", "--cosine-t-max", "0"),
    ("train", "--model", "unknown"),
    ("train", "--model-parameters", "{"),
    ("train", "--model-parameters", "[]"),
    ("train", "--device", "cuda:0"),
    ("evaluate", "--device", "bad"),
    ("evaluate", "--evaluation-name", ".."),
    ("evaluate", "--limit", "0"),
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        parse(*args)


def test_generate_forwarding(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    args = parse("generate", "--preset", "development", "--dataset-name", "custom", "--train", "3", "--val", "2", "--test", "1", "--seed", "7", "--workers", "2", "--png-compression", "5")
    with patch("grid_geometry.dataset.generator.generate_dataset") as generate, patch("grid_geometry.dataset.sampling_config.GenerationConfig") as config:
        cli.run_generate(args)
    config.assert_called_once_with(train=3, val=2, test=1, seed=7, workers=2, png_compression=5)
    generate.assert_called_once_with(tmp_path / "custom", config.return_value)


@pytest.mark.parametrize("model,short", MODEL_NAMES.items())
def test_model_default_run_names(tmp_path, monkeypatch, model, short):
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    with patch("grid_geometry.training.runs.training_config") as config, patch("grid_geometry.training.runs.prepare_and_train") as train:
        cli.run_train(parse("train", "--model", model))
    assert config.call_args.args[:3] == (cli.PROJECT_ROOT, "smoke", f"smoke_{short}")
    assert config.call_args.args[3]["architecture"] == model
    train.assert_called_once_with(config.return_value)


def test_training_forwarding_and_epoch_horizon(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    args = parse("train", "--preset", "development", "--dataset-name", "data", "--run-name", "run", "--model", "PhaseGridUNetAxial", "--model-parameters", '{"foo": 3}', "--device", "cpu", "--epochs", "3", "--batch-size", "2", "--workers", "1", "--patience", "5", "--optimizer", "adam", "--seed", "9", "--no-amp")
    with patch("grid_geometry.training.runs.training_config") as config, patch("grid_geometry.training.runs.prepare_and_train") as train:
        cli.run_train(args)
    assert config.call_args.args[:3] == (cli.PROJECT_ROOT, "data", "run")
    options = config.call_args.args[3]
    assert {key: options[key] for key in ("architecture", "architecture_parameters", "device", "epochs", "cosine_t_max", "batch_size", "workers", "patience", "optimizer", "seed", "amp")} == {
        "architecture": "PhaseGridUNetAxial", "architecture_parameters": {"foo": 3}, "device": "cpu", "epochs": 3, "cosine_t_max": 3, "batch_size": 2, "workers": 1, "patience": 5, "optimizer": "adam", "seed": 9, "amp": False,
    }
    train.assert_called_once_with(config.return_value)
    with patch("grid_geometry.training.runs.training_config") as config, patch("grid_geometry.training.runs.prepare_and_train"):
        cli.run_train(parse("train", "--epochs", "7", "--cosine-t-max", "4", "--amp"))
    assert config.call_args.args[3]["cosine_t_max"] == 4
    assert config.call_args.args[3]["patience"] == 10
    assert config.call_args.args[3]["amp"] is True


def test_evaluation_forwarding_test_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path / "datasets")
    monkeypatch.setattr(cli, "EVALUATIONS_DIR", tmp_path / "evaluations")
    run = SimpleNamespace(dataset_config={"val": 0, "test": 10}, checkpoint_path=tmp_path / "last.pt")
    args = parse("evaluate", "--run-name", "run", "--dataset-name", "data", "--checkpoint", "last", "--device", "cpu", "--limit", "3", "--seed", "9")
    with patch("grid_geometry.evaluation.runs.load_evaluation_run", return_value=run) as load, patch("grid_geometry.evaluation.runs.evaluate_run") as evaluate:
        cli.run_evaluate(args)
    load.assert_called_once_with(tmp_path / "runs", "run", tmp_path / "datasets" / "data", "last")
    evaluate.assert_called_once_with(run, device="cpu", limit=3, seed=9, evaluation_root=tmp_path / "evaluations" / "run_last_on_data", checkpoint_path=run.checkpoint_path, splits=("test",), fresh=True)


@pytest.mark.parametrize("command,attribute,name", [
    ("generate", "DATASETS_DIR", "smoke"),
    ("train", "RUNS_DIR", "smoke_dilated"),
    ("evaluate", "EVALUATIONS_DIR", "smoke_dilated_best_on_smoke"),
])
@pytest.mark.parametrize("kind", ["directory", "file", "dangling_symlink"])
def test_existing_destinations_rejected(tmp_path, monkeypatch, command, attribute, name, kind):
    monkeypatch.setattr(cli, attribute, tmp_path)
    destination = tmp_path / name
    if kind == "directory":
        destination.mkdir()
    elif kind == "file":
        destination.touch()
    else:
        destination.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        {"generate": cli.run_generate, "train": cli.run_train, "evaluate": cli.run_evaluate}[command](parse(command))
