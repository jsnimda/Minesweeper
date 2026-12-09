"""Independent screenshot generation and validation using mocked rendering."""
from dataclasses import replace
import json
import random
import shutil

from PIL import Image
import pytest

from grid_geometry.dataset import global_dataset as module
from grid_geometry.dataset.config_identity import GENERATOR_REVISION, config_fingerprint
from grid_geometry.dataset.sampling_config import GenerationConfig
from grid_geometry.dataset.source import effective_source_policy
from grid_geometry.representation import REPRESENTATION_ID


@pytest.fixture
def dataset(tmp_path):
    config = GenerationConfig(train=1, val=1, test=1, workers=1, progress=False)
    metadata = {
        **config.to_dict(),
        "experiment": "grid-geometry",
        "generator": "phase-grid-v1",
        "generator_revision": GENERATOR_REVISION,
        "status": "complete",
        "input_size": [384, 384],
        "representation_id": REPRESENTATION_ID,
        "effective_positive_policy": effective_source_policy(config.sampling, "positive").to_dict(),
        "effective_negative_policy": effective_source_policy(config.sampling, "negative").to_dict(),
    }
    metadata = json.loads(json.dumps(metadata))
    metadata["config_sha256"] = config_fingerprint(metadata)
    (tmp_path / "config.json").write_text(json.dumps(metadata))
    (tmp_path / "statistics.json").write_text("{}")
    (tmp_path / "manifest.jsonl").write_text(json.dumps({"board_id": "existing-board"}) + "\n")
    for split in ("train", "val", "test"):
        (tmp_path / split).mkdir()
        (tmp_path / split / "existing.txt").write_text(split)
    return tmp_path, config


def fake_render(rng, category, mode, config):
    rows, columns = module._dimensions(rng, category, {"rows": 9, "columns": 9})
    width, height = columns * 2 + 20, rows * 2 + 20
    entry = {
        "category": category,
        "complete": True,
        "geometry": {
            "origin_x": 10.0,
            "origin_y": 10.0,
            "pitch_x": 2.0,
            "pitch_y": 2.0,
            "visible_box": (10.25, 10.25, width - 10.25, height - 10.25),
        },
        "board_dimensions": [rows, columns],
        "board_id": f"board-{rng.getrandbits(128)}",
        "image_size": [width, height],
        "gap": 0.5,
        "scene_mode": mode,
    }
    return Image.new("RGB", (width, height)), entry, {}


@pytest.mark.parametrize("count,expected", [
    (10, (2, 3, 5)),
    (100, (20, 30, 50)),
    (200, (40, 60, 100)),
    (1, (0, 0, 1)),
])
def test_category_counts(count, expected):
    assert tuple(module.global_category_counts(count).values()) == expected


@pytest.mark.parametrize("category", tuple(module.CATEGORY_WEIGHTS))
def test_dimensions(category):
    rng = random.Random(42)
    for _ in range(30):
        rows, columns = module._dimensions(rng, category, {"rows": 9, "columns": 9})
        assert module._category_matches(category, rows, columns)


def test_append_preserves_observations_and_validates(dataset, monkeypatch):
    root, config = dataset
    before = {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}
    monkeypatch.setattr(module, "_render_complete", fake_render)
    manifest = module.generate_global_dataset(root, 10, config)
    assert manifest == root / "global/manifest.json"
    assert not (root / "global/_INCOMPLETE").exists()
    assert module.validate_global_dataset(root) == {
        "count": 10,
        "category_counts": module.global_category_counts(10),
        "seed": config.seed,
    }
    assert all((root / path).read_bytes() == value for path, value in before.items())
    entries = json.loads(manifest.read_text())["samples"]
    assert len({entry["board_id"] for entry in entries}) == 10
    assert all(entry["complete"] for entry in entries)
    assert all(entry["board_id"] != "existing-board" for entry in entries)
    with pytest.raises(FileExistsError):
        module.generate_global_dataset(root, 10, config)
    (manifest.parent / entries[0]["image"]).unlink()
    with pytest.raises(FileNotFoundError):
        module.validate_global_dataset(root)


def test_excluded_identity_is_retried(dataset, monkeypatch):
    root, config = dataset
    calls = 0

    def render(*args):
        nonlocal calls
        calls += 1
        image, entry, details = fake_render(*args)
        if calls == 1:
            entry["board_id"] = "existing-board"
        return image, entry, details

    monkeypatch.setattr(module, "_render_complete", render)
    manifest = module.generate_global_dataset(root, 1, config)
    metadata = json.loads((manifest.parent / "generation.json").read_text())
    assert calls == 2
    assert metadata["samples"][0]["retries"] == {"identity_overlap": 1}


def test_failure_is_not_a_completed_dataset(dataset, monkeypatch):
    root, config = dataset

    def broken(*args):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(module, "_render_complete", broken)
    with pytest.raises(RuntimeError, match="renderer failed"):
        module.generate_global_dataset(root, 1, config)
    assert (root / "global/_INCOMPLETE").exists()
    assert not (root / "global/manifest.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        module.validate_global_dataset(root)


def test_missing_parent_is_not_created(tmp_path):
    root = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        module.generate_global_dataset(root, 10)
    assert not root.exists()


def fake_render_with_collisions(rng, category, mode, config):
    """Pickleable renderer for spawned workers, including deterministic retries."""
    from synthetic_scenes.generation import sample_attempt_seed
    from synthetic_scenes.source_rejection import SourceRejected

    def is_attempt(index, attempt):
        seed = sample_attempt_seed(config.seed, "global", index, attempt, "scene")
        return rng.getstate() == random.Random(seed).getstate()

    if is_attempt(2, 0):
        raise SourceRejected("synthetic source rejection", reason="source_extent")
    shared = is_attempt(0, 0) or is_attempt(1, 0)
    excluded = is_attempt(1, 1)
    image, entry, details = fake_render(rng, category, mode, config)
    image.paste(tuple(rng.randrange(256) for _ in range(3)), (0, 0, *image.size))
    if shared:
        entry["board_id"] = "shared-board"
    elif excluded:
        entry["board_id"] = "existing-board"
    return image, entry, details


def test_parallel_matches_sequential_including_identity_retries(dataset, tmp_path_factory, monkeypatch):
    root, config = dataset
    parallel = tmp_path_factory.mktemp("parallel-global")
    shutil.copytree(root, parallel, dirs_exist_ok=True)
    monkeypatch.setattr(module, "_render_complete", fake_render_with_collisions)
    sequential_manifest = module.generate_global_dataset(root, 4, config)
    parallel_manifest = module.generate_global_dataset(parallel, 4, replace(config, workers=3))
    assert sequential_manifest.read_bytes() == parallel_manifest.read_bytes()
    serial_metadata = json.loads((sequential_manifest.parent / "generation.json").read_text())
    parallel_metadata = json.loads((parallel_manifest.parent / "generation.json").read_text())
    assert serial_metadata["workers"] == 1
    assert parallel_metadata["workers"] == 3
    assert serial_metadata["samples"] == parallel_metadata["samples"]
    assert parallel_metadata["samples"][1]["attempt"] == 2
    assert parallel_metadata["samples"][1]["retries"] == {"identity_overlap": 2}
    assert parallel_metadata["samples"][2]["retries"] == {"source_extent": 1}
    for image in (sequential_manifest.parent / "images").iterdir():
        assert image.read_bytes() == (parallel_manifest.parent / "images" / image.name).read_bytes()
    assert module.validate_global_dataset(root) == module.validate_global_dataset(parallel)


def broken_worker_render(*args):
    raise RuntimeError("parallel renderer failed")


def test_parallel_failure_preserves_incomplete_marker(dataset, monkeypatch):
    root, config = dataset
    monkeypatch.setattr(module, "_render_complete", broken_worker_render)
    with pytest.raises(RuntimeError, match="parallel renderer failed"):
        module.generate_global_dataset(root, 3, replace(config, workers=2))
    assert (root / "global/_INCOMPLETE").exists()
    assert not (root / "global/manifest.json").exists()
    with pytest.raises(ValueError, match="incomplete"):
        module.validate_global_dataset(root)


def test_parallel_identity_retry_exhaustion(dataset, monkeypatch):
    root, config = dataset
    monkeypatch.setattr(module, "_render_complete", fake_render_with_collisions)
    with pytest.raises(RuntimeError, match="global/000001 after 1 attempts"):
        module.generate_global_dataset(root, 3, replace(config, workers=2, max_attempts=1))
    assert (root / "global/_INCOMPLETE").exists()
    assert not (root / "global/manifest.json").exists()
