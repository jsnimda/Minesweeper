"""CLI presets, parsing and forwarding without executing workflows."""

from unittest.mock import patch

import pytest

from grid_geometry import cli
from grid_geometry.config import MODEL_NAMES, generation_preset, training_options


def parse(*args):
    return cli.build_parser().parse_args(args)


def test_presets_are_independent():
    assert generation_preset("smoke") == {"train": 80, "val": 20, "test": 20, "global": 10, "seed": 42}
    assert generation_preset("development") == {"train": 4000, "val": 500, "test": 500, "global": 100, "seed": 43}
    assert generation_preset("evaluation_only") == {"train": 0, "val": 0, "test": 1000, "global": 200, "seed": 44}
    options = training_options("smoke")
    assert (options["epochs"], options["cosine_t_max"], options["batch_size"], options["patience"]) == (2, 2, 8, 10)
    development = training_options("development")
    assert options["selection_metric"] == development["selection_metric"] == "fitness"
    assert (development["epochs"], development["cosine_t_max"], development["batch_size"], development["patience"]) == (100, 100, 16, 20)
    options["architecture_parameters"]["changed"] = True
    assert training_options("smoke")["architecture_parameters"] == {}
    values = generation_preset("smoke")
    values["train"] = 0
    assert generation_preset("smoke")["train"] == 80


def test_defaults_and_parsing_does_not_execute_workflows():
    with patch.object(cli, "run_generate") as generate, patch.object(cli, "run_train") as train:
        generation = parse("generate")
        training = parse("train")
    assert (generation.command, training.command) == ("generate", "train")
    assert (generation.preset, generation.png_compression) == ("smoke", 1)
    assert (generation.global_only, generation.no_global, generation.global_count) == (False, False, None)
    assert (training.preset, training.model, training.device, training.amp) == ("smoke", "PhaseGridUNetDilated", "auto", True)
    generate.assert_not_called()
    train.assert_not_called()


@pytest.mark.parametrize("args", [
    ("generate", "--global", "0"),
    ("generate", "--global", "-1"),
    ("generate", "--global-only", "--no-global"),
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
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        parse(*args)


def test_generate_forwarding(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    args = parse("generate", "--preset", "development", "--dataset-name", "custom", "--train", "3", "--val", "2", "--test", "1", "--seed", "7", "--workers", "2", "--png-compression", "5")
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
        patch("grid_geometry.dataset.sampling_config.GenerationConfig") as config,
    ):
        cli.run_generate(args)
    config.assert_called_once_with(train=3, val=2, test=1, seed=7, workers=2, png_compression=5)
    generate.assert_called_once_with(tmp_path / "custom", config.return_value)
    generate_global.assert_called_once_with(tmp_path / "custom", 100, config.return_value)


@pytest.mark.parametrize("preset,count", [("smoke", 10), ("development", 100), ("evaluation_only", 200)])
def test_generate_default_includes_global(tmp_path, monkeypatch, preset, count):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    destination = tmp_path / preset
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        def check_observations_first(path, count, config):
            generate.assert_called_once_with(path, config)
            return path / "global" / "manifest.json"

        generate_global.side_effect = check_observations_first
        cli.run_generate(parse("generate", "--preset", preset))
    config = generate.call_args.args[1]
    assert config.seed == generation_preset(preset)["seed"]
    generate_global.assert_called_once_with(destination, count, config)


def test_generate_global_only(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    destination = tmp_path / "custom"
    destination.mkdir()
    manifest = destination / "manifest.jsonl"
    manifest.write_text("existing observations")
    args = parse("generate", "--preset", "development", "--dataset-name", "custom", "--global-only", "--global", "13", "--seed", "7", "--workers", "3", "--png-compression", "5")
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        cli.run_generate(args)
    generate.assert_not_called()
    config = generate_global.call_args.args[2]
    generate_global.assert_called_once_with(destination, 13, config)
    assert (config.seed, config.png_compression, config.workers) == (7, 5, 3)
    assert manifest.read_text() == "existing observations"


def test_generate_global_only_uses_preset_count(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    destination = tmp_path / "evaluation_only"
    destination.mkdir()
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        cli.run_generate(parse("generate", "--preset", "evaluation_only", "--global-only"))
    generate.assert_not_called()
    config = generate_global.call_args.args[2]
    generate_global.assert_called_once_with(destination, 200, config)
    assert config.seed == 44


def test_generate_global_count_override(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        cli.run_generate(parse("generate", "--global", "17"))
    generate_global.assert_called_once_with(tmp_path / "smoke", 17, generate.call_args.args[1])


def test_generate_no_global(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    with (
        patch("grid_geometry.dataset.generator.generate_dataset") as generate,
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        cli.run_generate(parse("generate", "--no-global"))
    generate.assert_called_once()
    generate_global.assert_not_called()


@pytest.mark.parametrize("flags", [
    ("--global-only", "--train", "0"),
    ("--global-only", "--val", "2"),
    ("--global-only", "--test", "1"),
    ("--no-global", "--global", "10"),
])
def test_incompatible_generation_options(tmp_path, monkeypatch, flags):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["generate", *flags])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["missing", "file", "dangling_symlink"])
def test_global_only_requires_existing_dataset(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    destination = tmp_path / "smoke"
    if kind == "file":
        destination.touch()
    elif kind == "dangling_symlink":
        destination.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="existing observation dataset"):
        cli.run_generate(parse("generate", "--global-only"))


@pytest.mark.parametrize("kind", ["directory", "file", "dangling_symlink"])
def test_existing_global_destination_rejected(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    destination = tmp_path / "smoke"
    destination.mkdir()
    global_root = destination / "global"
    if kind == "directory":
        global_root.mkdir()
    elif kind == "file":
        global_root.touch()
    else:
        global_root.symlink_to(tmp_path / "missing")
    with pytest.raises(FileExistsError):
        cli.run_generate(parse("generate", "--global-only"))
    with pytest.raises(FileExistsError):
        cli.run_generate(parse("generate", "--no-global"))


def test_observation_failure_prevents_global_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATASETS_DIR", tmp_path)
    with (
        patch("grid_geometry.dataset.generator.generate_dataset", side_effect=RuntimeError("generation failed")),
        patch("grid_geometry.dataset.global_dataset.generate_global_dataset") as generate_global,
    ):
        with pytest.raises(RuntimeError, match="generation failed"):
            cli.run_generate(parse("generate"))
    generate_global.assert_not_called()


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


def test_training_uses_automatic_occupancy_objective(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    with patch("grid_geometry.training.runs.training_config") as config, patch("grid_geometry.training.runs.prepare_and_train"):
        cli.run_train(parse("train"))
        assert "occupancy_objective" not in config.call_args.args[3]
    with pytest.raises(SystemExit):
        parse("train", "--occupancy-objective", "masked_bce")



def test_evaluate_is_not_a_unified_command():
    with pytest.raises(SystemExit):
        parse("evaluate")


@pytest.mark.parametrize("command,attribute,name", [
    ("generate", "DATASETS_DIR", "smoke"),
    ("train", "RUNS_DIR", "smoke_dilated"),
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
        {"generate": cli.run_generate, "train": cli.run_train}[command](parse(command))
