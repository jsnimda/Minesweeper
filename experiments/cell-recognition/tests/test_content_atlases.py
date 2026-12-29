import json
from pathlib import Path
from dataclasses import replace
from collections import Counter

import numpy as np
import pytest
import torch

from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, FONT_POOLS

from cell_recognition.checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from cell_recognition.content_runs import (
    evaluate_content_run, run_content_experiment, read_content_checkpoint, load_content_model,
)
from cell_recognition.dataset.schema import label_contract
from cell_recognition.content_training import ContentConfig, make_content_loader
from cell_recognition.data.atlases import AtlasDataset, collate_atlases
from cell_recognition.dataset import atlases
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.generator import generate_dataset
from cell_recognition.dataset.loader import BoardDataset
from cell_recognition.labels import DEDICATED_CLASSES, DEDICATED_CONTENT, VISIBLE_CLASSES
from cell_recognition.dataset.source import _neighborhood
from synthetic_scenes.minesweeper.board import get_visible_cells


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("boards")
    generate_dataset(root, GenerationConfig(policy="safe", train=2, val=1, test=1, progress=False))
    return BoardDataset(root, "train")


def test_reference_and_quotas(reference):
    counts, _, pitches = atlases._reference(reference)
    boards = [reference.load_metadata(i) for i in range(len(reference))]
    assert counts[atlases.MARKER] == sum(np.count_nonzero(b.starting_markers) for b in boards)
    assert sum(counts) == sum(pitches.values())
    states, quotas = atlases._targets([1] * 17, 35, 42)
    assert quotas == [3] + [2] * 16
    assert np.bincount(states).tolist() == quotas
    assert atlases._targets([0] * 16 + [1], 10, 42)[1] == [0] * 16 + [10]


@pytest.mark.parametrize("category", range(17))
def test_logical_neighborhood(category):
    state = atlases.STATES[category]
    marker = category == atlases.MARKER
    assert atlases.CONTENT[category] == [0, 0, 12, *range(1, 9), 9, 10, 11, 11, 13, 14][category]
    for seed in range(20):
        game = _neighborhood(state, marker, seed)
        board = game["board"]
        mines = board == -1
        visible = get_visible_cells(game)
        center = (2, 2)
        assert visible[center] == (10 if state == 15 else state)
        assert game["starting_markers"][center] == marker
        assert mines[center] == (state in (11, 12, 15))
        assert game["flags"][center] == (state in (10, 13, 15))
        assert not np.any(game["revealed"] & mines)
        for row, col in zip(*np.where(game["revealed"])):
            assert visible[row, col] == mines[max(0, row-1):row+2, max(0, col-1):col+2].sum()
        assert (game["status"] == "lost") == (state in (11, 12, 13, 15))
        if game["status"] == "lost":
            assert np.count_nonzero(visible == 12) == 1
            assert mines[game["triggered_mine"]]
        elif marker:
            assert game["status"] == "new" and not game["revealed"].any()
        else:
            assert (game["status"] == "won") == np.all(game["revealed"] | mines)


def test_marker_rendering_and_recovery(tmp_path):
    config = GenerationConfig(policy="safe", train=128, progress=False)
    packer = atlases._Packer(tmp_path, 512, 512)
    styles = {"classic", "windows7", "microsoft", "google", "flat", "rounded"}
    expected = {}
    for index in range(128):
        task = dict(index=index, category=atlases.MARKER, pitch=20)
        rgb, record = atlases._generate(task, config=config)
        if record["style"] not in styles:
            continue
        styles.remove(record["style"])
        plain, other = atlases._generate(dict(task, category=0), config=config)
        assert other["attempt"] == record["attempt"]
        assert record["starting_marker"] and not other["starting_marker"]
        assert np.count_nonzero(np.any(rgb != plain, axis=2)) > 4
        expected.setdefault(rgb.shape[:2], []).extend([rgb, plain])
        packer.add(rgb, record)
        packer.add(plain, other)
        if not styles:
            break
    assert not styles
    dataset = AtlasDataset.__new__(AtlasDataset)
    dataset.root, dataset.atlases = tmp_path, packer.atlases
    for i, size in enumerate(expected):
        packer.flush(size)
        images, visible, content = dataset[i]
        np.testing.assert_array_equal(images, expected[size])
        assert np.all(visible == atlases.HIDDEN)
        assert content.tolist() == [12, 0] * (len(images) // 2)


def test_rectangular_slots(tmp_path):
    packer = atlases._Packer(tmp_path, 17, 10)
    images = np.arange(5 * 4 * 6 * 3, dtype=np.uint8).reshape(5, 4, 6, 3)
    for i, rgb in enumerate(images):
        packer.add(rgb, dict(visible=i, content=i, starting_marker=False, appearance=VISIBLE_CLASSES[i]))
    packer.flush((4, 6))
    source = AtlasDataset.__new__(AtlasDataset)
    source.root, source.atlases = tmp_path, packer.atlases
    assert [a["count"] for a in source.atlases] == [4, 1]
    batch = collate_atlases([source[0], source[1]])
    assert torch.equal(batch.images, torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255)
    assert batch.content.tolist() == list(range(5))


@pytest.mark.parametrize("policy", [
    atlases.ExtractionAugmentation(probability=0),
    atlases.ExtractionAugmentation(max_horizontal=0, max_vertical=0),
])
def test_disabled_extraction(policy):
    assert not policy.select(42, 100).any()
    image = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    edges = [0, 18, 39.2, 60.1, 80, 100]
    board = dict(x_edges=edges, y_edges=edges)
    result, offsets = atlases._extract(image, board, 21, None, policy)
    original = atlases.extract_cells(image, edges, edges, output_height=21, output_width=21,
                                     extraction_method="hybrid", cells=[(2, 2)])
    assert offsets is None
    np.testing.assert_array_equal(result.images, original.images)


def test_fractional_boundaries():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    board = dict(x_edges=[0, 20, 40, 60, 80, 100], y_edges=[0, 20, 35, 65, 80, 100])
    policy = atlases.ExtractionAugmentation(max_vertical=0.1)
    jitter = np.array([-1, 0.25, 0.5, -0.75])
    result, offsets = atlases._extract(image, board, 20, jitter, policy)
    assert offsets == [-1, 0.25, 1.5, -2.25]
    assert result.valid.item()
    assert result.images.shape == (1, 20, 20, 3)
    np.testing.assert_allclose(result.source_rectangles[0], [39, 36.5, 60.25, 62.75])
    assert board["x_edges"][2:4] == [40, 60]
    assert board["y_edges"][2:4] == [35, 65]
    board["x_edges"][2] = 0
    with pytest.raises(ValueError, match="rectangle"):
        atlases._extract(image, board, 20, jitter, policy)


def test_generation_and_training(tmp_path, reference):
    root = tmp_path / "atlas"
    options = dict(cells=128, workers=1, width=96, height=80, progress=False)
    manifest = atlases.generate_atlases(root, reference.root, **options)
    other = atlases.generate_atlases(tmp_path / "other", reference.root, **(options | {"workers": 2}))
    assert manifest["atlases"] == other["atlases"]
    assert manifest["actual"] == other["actual"]
    assert set(manifest["actual"]["appearance"]) == set(atlases.TARGET_APPEARANCES)
    assert min(manifest["actual"]["appearance"].values()) == 7
    assert manifest["actual"]["content"]["mine"] == 14
    assert manifest["actual"]["content"]["none"] == 16
    for key in ("hidden", "visible", "content"):
        assert manifest["requested"][key] == manifest["actual"][key]
    dataset = AtlasDataset(root, reference)
    fonts = {family for pool in FONT_POOL_ELIGIBILITY["training"] for family in FONT_POOLS[pool]}
    records = [record for a in dataset.atlases
               for record in json.loads((root / (a["name"] + ".json")).read_text())]
    baseline = tmp_path / "baseline"
    plain = atlases.generate_atlases(baseline, reference.root, augmentation_probability=0, **options)
    assert plain["actual"]["augmented"] == 0
    assert manifest["requested"]["augmented"] == manifest["actual"]["augmented"]
    assert manifest["actual"]["augmented"] == sum(r["offsets"] is not None for r in records)
    assert 0 < manifest["actual"]["augmented"] < 128
    assert manifest["actual"]["resolution"] == plain["actual"]["resolution"]
    original = [record for a in plain["atlases"]
                for record in json.loads((baseline / (a["name"] + ".json")).read_text())]
    assert [r | {"offsets": None} for r in records] == original
    assert sorted(r["index"] for r in records) == list(range(128))
    assert sum(r["starting_marker"] for r in records) == manifest["actual"]["hidden"]["starting_marker"]
    assert all(r["visible"] == atlases.HIDDEN and r["content"] == DEDICATED_CLASSES.index("starting_marker")
               for r in records if r["starting_marker"])
    sampled = {r["font"] for r in records if r["font"]}
    assert len(sampled) > 1 and sampled <= fonts
    assert len({r["style"] for r in records}) > 1
    config = ContentConfig(reference.root, tmp_path / "run", atlas_root=root, device="cpu", epochs=1)
    loader = make_content_loader(dataset, config, training=True)
    sizes, visible, content = Counter(), Counter(), Counter()
    for batch in loader:
        h, w = batch.images.shape[-2:]
        sizes[f"{h}x{w}"] += len(batch.images)
        visible.update(VISIBLE_CLASSES[i] for i in batch.visible.tolist())
        content.update(DEDICATED_CLASSES[i] for i in batch.content.tolist())
    assert sizes == manifest["actual"]["resolution"]
    assert visible == Counter(manifest["actual"]["visible"])
    assert content == Counter(manifest["actual"]["content"])
    assert content["none"] == manifest["actual"]["hidden"]["plain"] + visible["revealed_empty"]
    first = run_content_experiment(config)
    assert first["history"][0]["train"]["cells"] == 128
    assert first["history"][0]["train"]["classes"]["starting_marker"]["support"] == 8
    assert first["history"][0]["train"]["classes"]["mine"]["support"] == 14
    assert first["dataset"]["atlas_train"]["cells"] == 128
    resumed = run_content_experiment(replace(config, epochs=2), resume=True)
    assert resumed["completed_epochs"] == 2
    model, saved = load_content_model(config.run_dir, device="cpu")
    assert saved == replace(config, epochs=2)
    assert model.content_mapping == DEDICATED_CONTENT
    assert model.content_classes == DEDICATED_CLASSES
    invalid = read_content_checkpoint(Path(config.run_dir) / "last.pt")
    invalid["labels"] = label_contract()
    torch.save(invalid, tmp_path / "incompatible.pt")
    with pytest.raises(ValueError, match="labels"):
        read_content_checkpoint(tmp_path / "incompatible.pt")
    invalid["format"] = "adaptive-content-v1"
    torch.save(invalid, tmp_path / "incompatible.pt")
    with pytest.raises(ValueError, match="checkpoint"):
        read_content_checkpoint(tmp_path / "incompatible.pt")
    for split in ("val", "test"):
        result = evaluate_content_run(config.run_dir, split=split, device="cpu")
        board = BoardDataset(reference.root, split).load_metadata(0)
        assert sum(c["support"] for c in result["classes"].values()) == board.visible.size
        assert result["classes"]["starting_marker"]["support"] == board.starting_markers.sum()
        assert result["classes"]["mine"]["support"] == np.isin(board.visible, [11, 12]).sum()
        assert result["content_mapping"] == DEDICATED_CONTENT
    (root / "0000000.json").write_text("[]")
    with pytest.raises(ValueError, match="Corrupt"):
        dataset[0]
    with pytest.raises(ValueError, match="Incompatible"):
        run_content_experiment(config, resume=True)


@pytest.mark.parametrize("weights", [[0] * 17, [1] * 16, [-1] + [1] * 16])
def test_invalid_weights(tmp_path, reference, weights):
    with pytest.raises(ValueError, match="weights"):
        atlases.generate_atlases(tmp_path / "atlas", reference.root, cells=17, weights=weights)


@pytest.mark.parametrize("backend", [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_board_content_training(tmp_path, reference, backend):
    config = ContentConfig(reference.root, tmp_path / "run", device="cpu", epochs=1,
                           extraction_implementation=backend)
    trained = run_content_experiment(config)
    resumed = run_content_experiment(replace(config, epochs=2), resume=True)
    assert resumed["completed_epochs"] == 2
    for split in ("train", "val", "test"):
        source = BoardDataset(reference.root, split)
        boards = [source.load_metadata(i) for i in range(len(source))]
        result = (trained["history"][0]["train"] if split == "train"
                  else evaluate_content_run(config.run_dir, split=split, device="cpu"))
        assert result["classes"]["starting_marker"]["support"] == sum(b.starting_markers.sum() for b in boards)
        assert result["classes"]["mine"]["support"] == sum(np.isin(b.visible, [11, 12]).sum() for b in boards)


def test_reject_obsolete_atlas_contract(tmp_path, reference):
    root = tmp_path / "atlas"
    manifest = atlases.generate_atlases(root, reference.root, cells=17, progress=False)
    for change in ({"format": "safe-content-atlas-v1"}, {"labels": label_contract()}):
        (root / "dataset.json").write_text(json.dumps(manifest | change))
        with pytest.raises(ValueError, match="Incompatible"):
            AtlasDataset(root, reference)


def test_retry_bound(monkeypatch):
    def reject(**kwargs):
        raise atlases.SourceRejected("rejected", reason="style")

    monkeypatch.setattr(atlases, "generate_source", reject)
    with pytest.raises(atlases.GenerationExhaustedError, match="2 attempts"):
        atlases._generate(dict(index=0, category=1, pitch=16), config=GenerationConfig(max_attempts=2))
