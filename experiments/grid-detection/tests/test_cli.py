"""Focused CLI configuration and forwarding checks; no generation or training."""
from unittest.mock import patch

import pytest

from grid_detection import cli
from grid_detection.config import default_sampling, generation_preset, training_options


def parse(*args):
    return cli.build_parser().parse_args(args)


def test_presets_and_independent_configurations():
    assert parse("generate").preset == "smoke"
    assert parse("train", "--preset", "development").preset == "development"
    generation = generation_preset("smoke")
    generation["train"] = 0
    assert generation_preset("smoke")["train"] == 80
    training = training_options("development")
    training["epochs"] = 1
    assert training_options("development")["epochs"] == 100
    sampling = default_sampling()
    sampling.scene_mode["desktop"] = 0
    assert default_sampling().scene_mode["desktop"] == 80


@pytest.mark.parametrize("args", [
    ("generate", "--train", "-1"), ("generate", "--workers", "0"),
    ("generate", "--png-compression", "10"), ("generate", "--dataset-name", "../escape"),
    ("train", "--run-name", "."), ("train", "--dataset-name", "a/b"),
    ("train", "--epochs", "0"), ("train", "--preset", "evaluation_only"),
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        parse(*args)


def test_generate_forwarding(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "DATA_DIR", tmp_path)
    args = parse("generate", "--preset", "development", "--dataset-name", "custom", "--train", "3",
                 "--val", "2", "--test", "1", "--seed", "7", "--workers", "2",
                 "--png-encoder", "pillow", "--png-compression", "5")
    with patch("grid_detection.dataset.generator.generate_dataset") as generate:
        cli.run_generate(args)
    assert generate.call_args.args == (tmp_path / "custom",)
    kw = generate.call_args.kwargs
    assert {k: kw[k] for k in ("train", "val", "test", "seed", "workers", "png_encoder", "png_compression", "scene_details")} == {
        "train": 3, "val": 2, "test": 1, "seed": 7, "workers": 2,
        "png_encoder": "pillow", "png_compression": 5, "scene_details": True,
    }
    assert kw["sampling"] == default_sampling()


def test_train_forwarding(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "RUNS_DIR", tmp_path)
    args = parse("train", "--preset", "development", "--dataset-name", "data", "--run-name", "run",
                 "--device", "cuda:0", "--epochs", "3", "--imgsz", "640", "--batch", "2",
                 "--workers", "0", "--patience", "5", "--optimizer", "SGD", "--seed", "9")
    with patch("grid_detection.training.resolve_device", return_value="0") as resolve, \
         patch("grid_detection.training.prepare_training_options", side_effect=lambda options, device: dict(options, device=device, amp=True)) as prepare, \
         patch("grid_detection.training.train_model") as train:
        cli.run_train(args)
    resolve.assert_called_once_with("cuda:0")
    assert prepare.call_args.args[1] == "0"
    kw = train.call_args.kwargs
    assert (kw["dataset_name"], kw["run_name"], kw["preset"], kw["requested_device"], kw["device"]) == ("data", "run", "development", "cuda:0", "0")
    assert kw["runs_dir"] == tmp_path
    assert kw["model_path"] == cli.PROJECT_ROOT / "weights" / "yolo26s.pt"
    assert {k: kw["training"][k] for k in ("epochs", "imgsz", "batch", "workers", "patience", "optimizer", "seed", "amp")} == {
        "epochs": 3, "imgsz": 640, "batch": 2, "workers": 0, "patience": 5, "optimizer": "SGD", "seed": 9, "amp": True,
    }


@pytest.mark.parametrize("command,attribute", [("generate", "DATA_DIR"), ("train", "RUNS_DIR")])
def test_existing_destinations_rejected(tmp_path, monkeypatch, command, attribute):
    monkeypatch.setattr(cli, attribute, tmp_path)
    (tmp_path / "smoke").mkdir()
    with pytest.raises(FileExistsError):
        (cli.run_generate if command == "generate" else cli.run_train)(parse(command))
