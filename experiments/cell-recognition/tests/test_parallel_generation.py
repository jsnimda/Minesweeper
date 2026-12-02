from dataclasses import replace
import json
from pathlib import Path

import pytest

pytest.importorskip("synthetic_scenes")

from cell_recognition.dataset import validate_dataset
from cell_recognition.dataset import generator
from cell_recognition.dataset.sampling_config import preset
from cell_recognition.dataset.schema import config_fingerprint
import synthetic_scenes.generation as generation


def test_spawned_generation_matches_sequential_export(tmp_path):
    config = preset("smoke", train=3, val=2, test=1, seed=42)
    sequential = tmp_path / "one"
    parallel = tmp_path / "two"
    first = generator.generate_dataset(sequential, config, workers=1, progress=False)
    second = generator.generate_dataset(parallel, config, workers=2, progress=False)
    assert first["execution"] == {"workers": 1, "progress": False}
    assert second["execution"] == {"workers": 2, "progress": False}
    assert {k: v for k, v in first.items() if k != "execution"} == {
        k: v for k, v in second.items() if k != "execution"
    }
    assert first["config_sha256"] == second["config_sha256"] == config_fingerprint(config)
    for split in ("train", "val", "test"):
        count = getattr(config, split)
        assert sorted(p.name for p in (parallel / split).iterdir()) == [
            f"{index:06d}" for index in range(count)
        ]
        for index in range(count):
            for filename in ("image.png", "annotation.json"):
                relative = f"{split}/{index:06d}/{filename}"
                assert (sequential / relative).read_bytes() == (parallel / relative).read_bytes()
    for root in (sequential, parallel):
        result = validate_dataset(root, level="extraction")
        assert result["valid"]
        assert result["generation_report"]["status"] == "matched"
        assert not result["identities"]["board"]["cross_split_overlaps"]
    assert not (parallel / generator.INCOMPLETE_MARKER).exists()


@pytest.mark.parametrize("workers", [0, -1, True, False, 1.0, "2"])
def test_invalid_worker_count_is_rejected_before_publication(tmp_path, workers):
    root = tmp_path / "dataset"
    with pytest.raises(ValueError, match="workers must be a positive integer"):
        generator.generate_dataset(root, "smoke", workers=workers, progress=False)
    assert not root.exists()


def test_default_generation_is_sequential_and_progress_can_be_disabled(tmp_path, monkeypatch):
    def unexpected_pool(*args, **kwargs):
        pytest.fail("one worker must execute in the caller")

    monkeypatch.setattr(generation, "ProcessPoolExecutor", unexpected_pool)
    config = preset("smoke", train=1, val=0, test=0)
    report = generator.generate_dataset(tmp_path / "one", config, progress=False)
    assert report["execution"] == {"workers": 1, "progress": False}
    assert report["config_sha256"] == config_fingerprint(config)
    with pytest.raises(ValueError, match="progress must be a boolean"):
        generator.generate_dataset(tmp_path / "invalid", config, progress=1)


def test_parallel_retry_exhaustion_preserves_failure_accounting(tmp_path):
    config = preset("smoke", train=2, val=0, test=0)
    config = replace(config, limits=replace(config.limits, max_width=1), max_attempts_per_sample=2)
    root = tmp_path / "failed"
    with pytest.raises(generator.GenerationExhaustedError, match="train/000000 exhausted 2 attempts"):
        generator.generate_dataset(root, config, workers=2, progress=False)
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert (root / generator.INCOMPLETE_MARKER).exists()
    assert not (root / "dataset.json").exists()
    assert report["failure"]["sample_id"] == "000000"
    assert report["splits"]["train"]["attempts"] == 2
    assert report["splits"]["train"]["rejections"] == 2
    assert "collected results only" in report["failure"]["accounting"]


def test_splits_wait_for_prior_results_and_use_accepted_exclusions(tmp_path, monkeypatch):
    generate = generator._generate_one
    snapshots = []

    def inspect(task, *, root, config, manifest):
        split = task["split"]
        snapshot = json.loads(Path(task["excluded_path"]).read_text())
        if split == "val":
            assert (Path(root) / "train" / "000000" / "annotation.json").is_file()
        snapshots.append((split, snapshot))
        return generate(task, root=root, config=config, manifest=manifest)

    monkeypatch.setattr(generator, "_generate_one", inspect)
    config = preset("smoke", train=1, val=1, test=0)
    report = generator.generate_dataset(tmp_path / "ordered", config, progress=False)
    assert snapshots[0] == ("train", {})
    assert snapshots[1][0] == "val" and len(snapshots[1][1]) == 1
    assert report["totals"]["exported_boards"] == 2


def test_spawned_worker_exception_propagates(tmp_path):
    task = {"split": "train", "index": 0, "excluded_path": str(tmp_path / "missing-exclusion.json")}
    with generation.worker_pool(2, generator._generate_one, root=str(tmp_path),
                                config=preset("smoke"), manifest={"config_sha256": "unused"}) as collect:
        with pytest.raises(FileNotFoundError, match="missing-exclusion"):
            with collect([task], split="train", count=1, unit="board", progress=False) as results:
                list(results)


def test_font_preparation_failure_keeps_dataset_incomplete(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError('font inventory unavailable')

    monkeypatch.setattr(generator, 'prepare_fonts', fail)
    root = tmp_path / 'missing-fonts'
    with pytest.raises(ValueError, match='font inventory unavailable'):
        generator.generate_dataset(root, preset('smoke', train=1, val=0, test=0), progress=False)
    assert (root / generator.INCOMPLETE_MARKER).exists()
    assert not (root / 'dataset.json').exists()
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert report['status'] == 'failed' and report['failure']['type'] == 'ValueError'
