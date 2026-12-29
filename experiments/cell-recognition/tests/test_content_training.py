from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import cross_entropy

from cell_recognition import content_runs, dataset
from cell_recognition.checkpoints import read_checkpoint
from cell_recognition.comparison_runs import read_comparison_checkpoint
from cell_recognition.data import TorchBoardDataset
from cell_recognition.data.native import prepare_native_batch
from cell_recognition.checkpoints import REFERENCE_EXTRACTOR
from cell_recognition.content_runs import (
    evaluate_content_run, inspect_content_run, load_content_model, read_content_checkpoint,
    run_content_experiment,
)
from cell_recognition.content_training import (
    ContentConfig, evaluate_content, make_content_loader, train_content_epoch,
)
from cell_recognition.labels import dedicated_targets
from cell_recognition.models import AdaptiveContentNet
from test_adaptive_data import _rewrite_resolution
from test_dataset_validation import _read, _recorded_report, _write
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.schema import config_fingerprint
from test_experiment import experiment_config


def batch(states, size, valid=None):
    targets = dedicated_targets([states], np.zeros((1, len(states)), dtype=bool))
    return SimpleNamespace(images=torch.rand(len(states), 3, size, size),
                           visible=torch.tensor(states), content=torch.tensor(targets.flatten()).long(),
                           extraction_valid=torch.tensor(valid or [True] * len(states)))


class Batches(list):
    @property
    def batch_sampler(self):
        return self

    def set_epoch(self, epoch):
        self.epoch = epoch


def test_loss_gradients_and_empty_batches():
    data = Batches([batch([0, 9, 1], 13, [True, False, True]), batch([10], 17, [False]),
                    batch([14], 21)])
    model = AdaptiveContentNet()
    initial = deepcopy(model)
    expected = cross_entropy(torch.cat([initial(b.images[b.extraction_valid]) for b in (data[0], data[2])]),
                             torch.tensor([0, 1, 10]))
    config = ContentConfig("data", "run")
    result = evaluate_content(model, data, config)
    assert result["loss"] == pytest.approx(expected.item())
    assert (result["cells"], result["excluded"]) == (3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    result = train_content_epoch(model, data, optimizer, config, 3)
    assert data.epoch == 2
    assert result["updates"] == 2
    for module, original in [(model.encoder, initial.encoder), (model.content_head, initial.content_head)]:
        assert any(p.grad.abs().sum() > 0 for p in module.parameters())
        assert any(not torch.equal(p, q) for p, q in zip(module.parameters(), original.parameters()))
    for empty in (Batches(), Batches([data[1]])):
        with pytest.raises(ValueError, match="No supervised"):
            train_content_epoch(model, empty, optimizer, config, 1)
        with pytest.raises(ValueError, match="No supervised"):
            evaluate_content(model, empty, config)


def test_taxonomy_and_diagnostics():
    cells = batch(list(range(16)), 16)
    assert cells.content.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 9, 11, 11, 13, 10, 14]
    model = AdaptiveContentNet()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    result = evaluate_content(model, Batches([cells]), ContentConfig("data", "run"))
    assert result["classes"]["mine"]["support"] == 2
    assert result["classes"]["starting_marker"]["support"] == 0
    assert result["accuracy"] == 2 / 16
    assert result["confusion_matrix"][0][0] == 2
    assert result["classes"]["none"]["precision"] == 2 / 16
    assert result["classes"]["one"]["precision"] is None
    assert result["classes"]["one"]["f1"] == 0
    assert result["macro"]["recall"] == 1 / 14
    for name in ("hidden", "revealed_empty"):
        assert result["canonical"][name]["accuracy"] == 1
    assert result["canonical"]["revealed_digits"]["support"] == 8
    assert result["canonical"]["special_states"]["support"] == 6
    absent = evaluate_content(model, Batches([batch([9], 16)]), ContentConfig("data", "run"))
    assert absent["classes"]["one"]["f1"] is None
    assert absent["canonical"]["revealed_empty"]["accuracy"] is None
    assert absent["macro"]["accuracy"] == 1


@pytest.mark.parametrize("option", [{"architecture": "other"}, {"precision": "fp16"},
                                    {"sampling_seed": -1}, {"validation_shuffle": True},
                                    {"extraction_mode": "fixed"}, {"cell_budget": 0}])
def test_config(option):
    with pytest.raises(ValueError):
        ContentConfig("data", "run", **option)


def test_sampling_and_extraction(experiment_config, monkeypatch):
    config = ContentConfig(experiment_config.dataset_root, experiment_config.run_dir, cell_budget=1)
    source = dataset.BoardDataset(config.dataset_root, "train")
    train = make_content_loader(source, config, training=True)
    train.batch_sampler.set_epoch(2)
    order = list(train.batch_sampler)
    assert order == list(train.batch_sampler)
    fixed = make_content_loader(source, config)
    expected = list(fixed.batch_sampler)
    fixed.batch_sampler.set_epoch(3)
    assert list(fixed.batch_sampler) == expected
    config = replace(config, extraction_implementation=REFERENCE_EXTRACTOR)
    fixed = make_content_loader(source, config)
    original = dataset.loader.extract_cells

    def invalid(*args, **kwargs):
        cells = original(*args, **kwargs)
        valid = cells.valid.copy()
        valid.flat[0] = False
        return replace(cells, valid=valid)

    monkeypatch.setattr(dataset.loader, "extract_cells", invalid)
    with pytest.raises(dataset.loader.InvalidBoardExtraction):
        source[0].extract()
    for mode in ("fixed", "adaptive"):
        with pytest.raises(dataset.loader.InvalidBoardExtraction):
            TorchBoardDataset(source, extraction_mode=mode)[0]
    result = evaluate_content(AdaptiveContentNet(), fixed, config)
    assert result["excluded"] == 2
    assert result["cells"] == 109


def test_mixed_resolution_loader(completed_dataset):
    root = completed_dataset[0]
    _rewrite_resolution(root, "000001", body=18, requested=13.68)
    config = ContentConfig(root, root.parent / "run")
    loader = make_content_loader(dataset.BoardDataset(root, "train"), config)
    assert [prepare_native_batch(batch, "cpu").images.shape[-1] for batch in loader] == [21, 14]
    assert evaluate_content(AdaptiveContentNet(), loader, config)["cells"] == 111


def test_saved_run(experiment_config, tmp_path):
    root = Path(experiment_config.dataset_root)
    manifest = _read(root / "dataset.json")
    manifest["generation_config"]["test"] = 1
    fingerprint = config_fingerprint(GenerationConfig.from_dict(manifest["generation_config"]))
    manifest["config_sha256"] = fingerprint
    _write(root / "dataset.json", manifest)
    copytree(root / "val/000000", root / "test/000000")
    for path in root.glob("*/*/annotation.json"):
        annotation = _read(path)
        annotation["config_sha256"] = fingerprint
        if path.parts[-3] == "test":
            annotation["split"] = "test"
            provenance = annotation["provenance"]
            provenance["attempt_seed"] = provenance["attempt_seed"].replace(":val:", ":test:")
            annotation["source"].update(board_id="board-" + "1" * 64, game_state_id="state-" + "2" * 64)
        _write(path, annotation)
    _write(root / "generation_report.json", _recorded_report(root, manifest))
    config = ContentConfig(root, experiment_config.run_dir, device="cpu",
                           epochs=1, scheduler="cosine", cell_budget=1)
    path = Path(config.run_dir)
    first = run_content_experiment(config)
    assert first == inspect_content_run(path)
    assert first["updates"] == 2
    assert first["history"][0]["train"]["classes"]["none"]["support"] == 107
    model, saved = load_content_model(path, device="cpu")
    assert saved == config and not model.training
    for reader in (read_checkpoint, read_comparison_checkpoint):
        with pytest.raises(ValueError):
            reader(path / "last.pt")
    with pytest.raises(ValueError):
        run_content_experiment(
            replace(config, seed=1), resume=True)
    before = (path / "last.pt").read_bytes()
    (path / "best.pt").unlink()
    assert run_content_experiment(config, resume=True) == first
    assert (path / "last.pt").read_bytes() == before
    assert inspect_content_run(path, "best")["best_epoch"] == 1
    expected = evaluate_content_run(path, "val", device="cpu")
    assert evaluate_content_run(path, device="cpu") == expected
    moved = copytree(config.dataset_root, tmp_path / "moved")
    assert evaluate_content_run(path, "val", device="cpu", dataset_root=moved) == expected
    assert inspect_content_run(path) == first
    with pytest.raises(ValueError, match="configuration"):
        run_content_experiment(replace(config, dataset_root=moved), resume=True)
    (moved / "val/000000/image.png").touch()
    with pytest.raises(ValueError, match="identity"):
        evaluate_content_run(path, "val", device="cpu", dataset_root=moved)
    resumed = run_content_experiment(replace(config, epochs=2), resume=True)
    direct = replace(config, epochs=2, run_dir=tmp_path / "direct")
    assert run_content_experiment(direct)["history"] == resumed["history"]
    for name in ("best.pt", "last.pt"):
        actual = read_content_checkpoint(path / name)
        reference = read_content_checkpoint(Path(direct.run_dir) / name)
        for key, value in actual["model_state"].items():
            assert torch.equal(value, reference["model_state"][key])
    (Path(config.dataset_root) / "train/000001/image.png").touch()
    with pytest.raises(ValueError, match="dataset"):
        run_content_experiment(config, resume=True)


def test_tied_best(experiment_config, monkeypatch):
    config = ContentConfig(experiment_config.dataset_root, experiment_config.run_dir, epochs=2, device="cpu")
    evaluate = content_runs.evaluate_content
    monkeypatch.setattr(content_runs, "evaluate_content", lambda *args: evaluate(*args) | {"loss": 1.0})
    assert run_content_experiment(config)["best_epoch"] == 1
    assert inspect_content_run(config.run_dir, "best")["completed_epochs"] == 1


@pytest.mark.parametrize("method", ["hybrid", "fractional"])
@pytest.mark.parametrize("invalid", ["none", "partial", "all"])
def test_native_dedicated_validity(completed_dataset, method, invalid):
    from cell_recognition.data.comparison import SurfaceComparisonDataset, SurfacePairSampler
    from cell_recognition.data.native import NativeBoardDataset, collate_native_boards
    from cell_recognition.models import BoardConditionedComparison
    from cell_recognition.comparison_training import _forward

    source = dataset.BoardDataset(completed_dataset[0], "train")
    board = source[0]
    edges = board.metadata.x_edges.copy()
    if invalid == "partial":
        edges[0] = -1
    elif invalid == "all":
        edges += board.image.shape[1]
    boards = [replace(board, metadata=replace(board.metadata, x_edges=edges))]
    options = dict(extraction_mode="adaptive", extraction_method=method, allow_invalid=True)
    reference = TorchBoardDataset(boards, **options)[0]
    native = NativeBoardDataset(boards, **options)[0]
    if invalid != "none":
        with pytest.raises(dataset.loader.InvalidBoardExtraction):
            collate_native_boards([replace(native, allow_invalid=False)])
    batch = collate_native_boards([native])
    prepared = prepare_native_batch(batch, "cpu")
    assert torch.equal(prepared.extraction_valid, reference.extraction_valid)
    assert prepared.images.is_contiguous()
    torch.testing.assert_close(prepared.images, reference.images, atol=1 / 255 + 1e-7, rtol=0)
    assert torch.equal(prepared.images, prepare_native_batch(batch, "cpu").images)
    sampler = SurfacePairSampler()
    expected = sampler.sample(reference)
    pairs = SurfaceComparisonDataset(boards, native=True, extraction_method=method)[0]
    assert torch.equal(pairs.pair_indices, expected.pair_indices)
    assert torch.equal(pairs.categories, expected.categories)
    assert pairs.capacities == expected.capacities
    assert torch.equal(pairs.prepare("cpu").images, prepared.images)
    config = ContentConfig("data", "run", extraction_method=method)
    if invalid == "all":
        assert not len(pairs.targets)
        with pytest.raises(ValueError, match="No supervised content"):
            evaluate_content(AdaptiveContentNet(), Batches([batch]), config)
        return
    result = evaluate_content(AdaptiveContentNet(), Batches([batch]), config)
    assert result["cells"] == int(reference.extraction_valid.sum())
    model = BoardConditionedComparison().eval()
    with torch.no_grad():
        primary, free = _forward(model, pairs, "cpu", True, both=True)
        assert torch.equal(primary, _forward(model, pairs, "cpu", True))
        assert torch.equal(free, _forward(model, pairs, "cpu", False))
