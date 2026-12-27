import json
from shutil import copytree
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader

from cell_recognition.checkpoints import read_checkpoint
from cell_recognition.comparison_runs import (
    evaluate_comparison_run, inspect_comparison_run, load_comparison_model,
    read_comparison_checkpoint, run_comparison_experiment,
)
from cell_recognition.comparison_training import (
    ARCHITECTURES, ComparisonConfig, evaluate_comparison, train_comparison_epoch,
)
from cell_recognition.data.comparison import SurfaceComparisonDataset, SurfacePairSampler
from cell_recognition.dataset import BoardDataset
from cell_recognition.dataset.generation_report import GenerationReport
from cell_recognition.models import BoardConditionedComparison, DirectRGBComparison
from test_comparison_data import board
from test_experiment import experiment_config


@pytest.fixture
def validated_config(experiment_config):
    source = BoardDataset(experiment_config.dataset_root, "train")
    manifest = source.manifest
    report = GenerationReport(source.config, manifest["dataset_name"],
                              manifest["provenance"]["generator_revision"], manifest["config_sha256"])
    for split in ("train", "val"):
        for file in (source.root / split).glob("*/annotation.json"):
            report.record(split, 1, {})
            report.accept(split, json.loads(file.read_text()))
    (source.root / "generation_report.json").write_text(json.dumps(report.summary("complete")))
    return experiment_config


def config(**options):
    return replace(ComparisonConfig("data", "run", next(iter(ARCHITECTURES))), **options)


def loader(states, batch_size=2, workers=0):
    dataset = SurfaceComparisonDataset.__new__(SurfaceComparisonDataset)
    dataset._epoch = torch.zeros((), dtype=torch.long).share_memory_()
    dataset.sampler = SurfacePairSampler(8)
    dataset.boards = [board(values) for values in states]
    return DataLoader(dataset, batch_size=batch_size, collate_fn=list,
                      generator=torch.Generator().manual_seed(42), num_workers=workers, persistent_workers=bool(workers))


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_pair_weighting_and_gradients(architecture):
    data = loader([[0, 9], [0, 1, 9, 10]])
    second = board([0, 1, 9, 10], columns=2)
    data.dataset.boards[1] = replace(second, images=torch.rand(4, 3, 16, 16))
    model = ARCHITECTURES[architecture]()
    reference = deepcopy(model)
    data.dataset.set_epoch(1)
    logits, targets = [], []
    for sample in next(iter(data)):
        cells = sample.board
        a, b = sample.pair_indices.T
        args = {}
        if isinstance(model, BoardConditionedComparison):
            args["board"] = (cells.images, cells.rows, cells.columns, cells.extraction_valid)
        logits.append(reference(cells.images[a], cells.images[b], **args))
        targets.append(sample.targets.float())
    expected = binary_cross_entropy_with_logits(torch.cat(logits), torch.cat(targets))
    expected.backward()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = train_comparison_epoch(model, data, optimizer, config(context_dropout=0), 1)
    assert result["loss"] == pytest.approx(expected.item())
    assert result["sampling"]["actual"] == 4
    for actual, initial in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(actual, initial - 0.1 * initial.grad)
    assert any(p.grad.abs().sum() > 0 for p in model.parameters())
    if isinstance(model, BoardConditionedComparison):
        assert model.board_encoder[0].weight.grad.abs().sum() > 0


def test_empty_and_epoch_aggregation():
    data = loader([[10], [0, 9], [0, 1, 9]], 1)
    model = DirectRGBComparison()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    result = train_comparison_epoch(model, data, optimizer, config(), 1)
    assert result["updates"] == 2 and result["empty_batches"] == 1
    assert result["sampling"]["without_pairs"] == 1
    assert result["loss"] == pytest.approx(evaluate_comparison(model, data, config())["primary"]["loss"])
    empty = loader([[10], [11]])
    with pytest.raises(ValueError, match="No supervised pairs"):
        train_comparison_epoch(model, empty, optimizer, config(), 1)
    with pytest.raises(ValueError, match="No supervised pairs"):
        evaluate_comparison(model, empty, config())


@pytest.mark.parametrize("dropout", [0, 1, 0.3])
def test_context_and_fresh_maps(dropout):
    data = loader([[0, 1, 9, 10]] * 6)
    model = BoardConditionedComparison()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = []
    model.cell_encoder.register_forward_hook(lambda m, inputs, out: calls.append(len(out)))
    torch.manual_seed(42)
    result = train_comparison_epoch(model, data, optimizer, config(context_dropout=dropout), 1)
    torch.manual_seed(42)
    expected = int((torch.rand(6) >= dropout).sum())
    assert result["context_present"] == expected
    assert result["context_absent"] == 6 - expected
    assert calls.count(3) == 6 and calls.count(4) == expected
    assert model.cell_encoder[0].weight.grad.abs().sum() > 0
    assert (model.board_encoder[0].weight.grad is None) == (dropout == 1)


def test_fixed_evaluation_and_metrics():
    data = loader([[0, 1, 9, 10]])
    model = BoardConditionedComparison()
    for param in model.parameters():
        param.data.zero_()
    calls = []
    model.pair_encoder.register_forward_hook(lambda m, inputs, out: calls.append(len(out)))
    result = evaluate_comparison(model, data, config(context_dropout=1))
    assert calls == [6]
    assert result == evaluate_comparison(model, data, config())
    for metrics in (result["primary"], result["context_free"]):
        assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (1, 2, 0, 0)
        assert metrics["balanced_accuracy"] == 0.5
        assert metrics["categories"]["DIGIT_EMPTY"]["accuracy"] == 1
        assert metrics["categories"]["EMPTY_EMPTY"]["loss"] is None
        assert metrics["direction_pairs"] == 3 and metrics["direction_disagreements"] == 0
    metrics = evaluate_comparison(model, loader([[9, 9]]), config())["primary"]
    assert metrics["negative_recall"] is None and metrics["balanced_accuracy"] is None
    assert metrics["all_correct_boards"] == 1


def test_persistent_epoch():
    data = loader([[0, 1, 9] * 4], workers=1)
    model = DirectRGBComparison()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    for epoch in (1, 2):
        train_comparison_epoch(model, data, optimizer, config(), epoch)
        assert data.dataset._epoch.item() == epoch
        assert torch.equal(list(data)[0][0].pair_indices, data.dataset[0].pair_indices)


def test_run_resume(validated_config, tmp_path):
    options = config(dataset_root=validated_config.dataset_root, run_dir=tmp_path / "run",
                     architecture="board-conditioned-comparison-v1", scheduler="cosine",
                     device="cpu", epochs=1, pair_budget=8)
    first = run_comparison_experiment(options)
    assert first["best_epoch"] == 1
    with pytest.raises(ValueError, match="architecture"):
        run_comparison_experiment(replace(options, architecture=next(iter(ARCHITECTURES))), resume=True)
    options = replace(options, epochs=2)
    resumed = run_comparison_experiment(options, resume=True)
    continuous = run_comparison_experiment(replace(options, run_dir=tmp_path / "full"))
    assert resumed["history"] == continuous["history"]
    assert resumed == inspect_comparison_run(options.run_dir)
    path = tmp_path / "run" / "last.pt"
    with pytest.raises(ValueError):
        read_checkpoint(path)
    state = read_comparison_checkpoint(path)
    full = read_comparison_checkpoint(tmp_path / "full" / "last.pt")
    for key, weight in state["model_state"].items():
        assert torch.equal(weight, full["model_state"][key])
    model, saved = load_comparison_model(options.run_dir, device="cpu")
    assert not model.training and saved == options
    best = resumed["history"][resumed["best_epoch"] - 1]["validation"]
    assert evaluate_comparison_run(options.run_dir, "val", device="cpu") == best


def test_direction_and_confusion(monkeypatch):
    model = DirectRGBComparison()
    data = loader([[0, 1, 9]])
    sample = data.dataset[0]
    for a, b in sample.pair_indices:
        sample.board.images[a].fill_(float(a))
        sample.board.images[b].fill_(float(b))

    def ordered(first, second):
        return first[:, 0, 0, 0] - second[:, 0, 0, 0]

    monkeypatch.setattr(model, "forward", ordered)
    metrics = evaluate_comparison(model, data, config())["primary"]
    guesses = sample.pair_indices[:, 0] > sample.pair_indices[:, 1]
    assert metrics["direction_disagreements"] == 3
    assert metrics["direction_mean_absolute_delta"] > 0
    assert metrics["fn"] == int((~guesses & sample.targets.bool()).sum())
    assert metrics["tn"] == int((~guesses & ~sample.targets.bool()).sum())


def test_best_tie_and_latest(experiment_config, tmp_path, monkeypatch):
    from cell_recognition import comparison_runs

    options = config(dataset_root=experiment_config.dataset_root, run_dir=tmp_path / "run",
                     device="cpu", epochs=2, pair_budget=4)
    evaluate = comparison_runs.evaluate_comparison

    def tied(*args):
        result = evaluate(*args)
        result["primary"]["loss"] = 1.0
        return result

    monkeypatch.setattr(comparison_runs, "evaluate_comparison", tied)
    run_comparison_experiment(options)
    best = inspect_comparison_run(options.run_dir, "best")
    latest = inspect_comparison_run(options.run_dir)
    assert best["completed_epochs"] == latest["best_epoch"] == 1
    assert latest["completed_epochs"] == 2
    assert latest["updates"] > best["updates"]


@pytest.mark.parametrize("invalid", [
    {"batch_size": 0}, {"precision": "fp16"}, {"context_dropout": 1.1},
    {"threshold": -1}, {"pair_budget": 0}, {"weights": (0,) * 6},
])
def test_invalid_config(invalid):
    with pytest.raises(ValueError):
        config(**invalid)


@pytest.fixture
def saved_run(validated_config, tmp_path):
    options = config(dataset_root=validated_config.dataset_root, run_dir=tmp_path / "run",
                     device="cpu", epochs=1, pair_budget=4)
    run_comparison_experiment(options)
    return options


def artifacts(path):
    return {file.name: (file.stat().st_mtime_ns, file.read_bytes())
            for file in path.iterdir() if file.suffix in (".pt", ".json")}


def test_relocated_evaluation(saved_run, tmp_path):
    run = tmp_path / "run"
    original = artifacts(run)
    expected = evaluate_comparison_run(run, "val", device="cpu")
    relocated = copytree(saved_run.dataset_root, tmp_path / "relocated")
    assert evaluate_comparison_run(run, "val", device="cpu", dataset_root=relocated) == expected
    assert artifacts(run) == original
    assert inspect_comparison_run(run)["config"]["dataset_root"] == saved_run.dataset_root
    with pytest.raises(ValueError, match="configuration"):
        run_comparison_experiment(replace(saved_run, dataset_root=relocated), resume=True)
    for root in (relocated, tmp_path / "source"):
        image = root / "val" / "000000" / "image.png"
        with image.open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="dataset identity"):
            evaluate_comparison_run(run, "val", device="cpu", dataset_root=root)
    with pytest.raises(ValueError, match="dataset identity"):
        evaluate_comparison_run(run, "val", device="cpu")


def test_noop_resume_and_recovery(saved_run, tmp_path):
    run = tmp_path / "run"
    before = artifacts(run)
    expected = inspect_comparison_run(run)
    assert run_comparison_experiment(saved_run, resume=True) == expected
    assert artifacts(run) == before
    (run / "best.pt").unlink()
    (run / "history.json").write_text("invalid")
    assert run_comparison_experiment(saved_run, resume=True) == expected
    assert inspect_comparison_run(run, "best") == expected
    assert artifacts(run)["last.pt"] == before["last.pt"]
    assert artifacts(run)["history.json"][1] == before["history.json"][1]
    extended = replace(saved_run, epochs=2)
    run_comparison_experiment(extended, resume=True)
    with pytest.raises(ValueError, match="epoch count"):
        run_comparison_experiment(saved_run, resume=True)


@pytest.mark.parametrize("architecture", ARCHITECTURES)
def test_pair_progress(architecture, monkeypatch, capsys):
    from cell_recognition import _progress

    monkeypatch.setattr(_progress, "perf_counter", iter(range(10)).__next__)
    data = loader([[10], [11], [0, 9], [0, 1, 9, 10]])
    second = data.dataset.boards[-1]
    data.dataset.boards[-1] = replace(second, images=torch.rand(4, 3, 16, 16))
    model = ARCHITECTURES[architecture]()
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    options = config(threshold=0, context_dropout=0)
    result = train_comparison_epoch(model, data, optimizer, options, 1, description="train")
    output = capsys.readouterr().err
    assert "2/2" in output and "12×12/16×16" in output
    assert "pairs_per_s=2.0" in output
    assert f"objective={result['loss']:.4f}" in output
    assert f"accuracy={result['sampling']['positive'] / 4:.2%}" in output
    metrics = evaluate_comparison(model, data, options, description="validation")
    output = capsys.readouterr().err
    assert "2/2" in output and "pairs_per_s=2.0" in output
    assert f"accuracy={metrics['primary']['accuracy']:.2%}" in output
    assert f"objective={metrics['primary']['loss']:.4f}" in output
    if metrics["context_free"]:
        assert f"context_free_objective={metrics['context_free']['loss']:.4f}" in output
