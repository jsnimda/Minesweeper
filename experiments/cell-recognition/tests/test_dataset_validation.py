from dataclasses import replace
from copy import deepcopy
import hashlib
import json
from shutil import copyfile

from PIL import Image
import pytest

from cell_recognition.dataset import validate_dataset
from cell_recognition.dataset import loader
from cell_recognition.dataset.generation_report import GenerationReport
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.schema import INCOMPLETE_MARKER, config_fingerprint, validate_manifest
from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _recorded_report(root, manifest):
    """Build a current report from accepted annotations and their attempt counts."""
    config = validate_manifest(manifest)
    report = GenerationReport(config, manifest["dataset_name"],
                              manifest["provenance"]["generator_revision"], manifest["config_sha256"])
    for split in ("train", "val", "test"):
        for directory in sorted((root / split).iterdir()):
            annotation = _read(directory / "annotation.json")
            rejected = annotation["provenance"]["attempt"]
            report.record(split, rejected + 1, {"source_fit": rejected} if rejected else {})
            report.accept(split, annotation)
    return report.summary("complete")


def test_appearance_report_keeps_board_phases_separate(completed_dataset):
    root, _, _, _ = completed_dataset
    sidecar = _read(root / "generation_report.json")
    distributions = sidecar["statistics"]["board_distributions"]
    assert distributions["appearance_mode"] == {"mixed": 2}
    assert distributions["style"] == {"microsoft": 2}
    assert distributions["theme"] == {"default": 2}
    assert distributions["logical_cell_size"] == {"18": 2}
    assert distributions["fitted_cell_size"] == {"18": 2}
    assert distributions["native_size"] == {"178x178": 1, "118x98": 1}
    assert distributions["final_size"] == {"187x187": 1, "125x104": 1}
    assert distributions["capture_resize_factor"] == {"1.038889": 2}


@pytest.mark.parametrize("level, images, masks", [
    ("metadata", 0, 0), ("images", 2, 0), ("extraction", 2, 2),
])
def test_validation_levels_stream_only_requested_evidence(completed_dataset, monkeypatch, level, images, masks):
    root, manifest, _, _ = completed_dataset
    opened, extracted = [], []
    decode, extract = loader._read_rgb_png, loader.BoardSample.extract

    def decode_spy(path, size):
        opened.append(path)
        return decode(path, size)

    def extract_spy(board, **kwargs):
        extracted.append(kwargs)
        return extract(board, **kwargs)

    monkeypatch.setattr(loader, "_read_rgb_png", decode_spy)
    monkeypatch.setattr(loader.BoardSample, "extract", extract_spy)
    result = validate_dataset(root, level=level, output_height=3, output_width=5)
    assert result["valid"] and not result["errors"]
    assert result["schema_version"] == 5 and result["config_sha256"] == manifest["config_sha256"]
    assert result["checks"]["annotations"] and result["checks"]["identities"]
    assert result["checks"]["images"] == bool(images) and result["checks"]["extraction"] == bool(masks)
    assert len(opened) == images and len(extracted) == masks
    assert extracted == [dict(output_height=3, output_width=5)] * masks
    assert result["splits"]["train"]["annotations_validated"] == 2
    assert result["splits"]["train"]["images_validated"] == images
    assert result["splits"]["train"]["boards_extracted"] == masks
    assert result["generation_report"]["status"] == "matched"
    assert {item["stage"] for item in result["warnings"]} == {"coverage"}
    supervision = result["statistics"]["supervision"]
    assert supervision["extraction"] == ({"masks_checked": 2, "valid": 111, "invalid": 0} if masks else None)
    assert supervision["surface_ignored"] == 0
    json.dumps(result, allow_nan=False)


def test_missing_generation_report_is_an_error(completed_dataset):
    root = completed_dataset[0]
    (root / "generation_report.json").unlink()
    report = validate_dataset(root, level="metadata")
    assert not report["valid"]
    assert report["generation_report"]["status"] == "invalid"
    assert any(item["stage"] == "generation_report" for item in report["errors"])


def test_recomputes_supervision_context_and_strata(completed_dataset):
    root, _, _, _ = completed_dataset
    report = validate_dataset(root, level="metadata")
    stats = report["statistics"]
    assert stats["boards"] == 2 and stats["cells"] == 111
    assert stats["cells_per_board"] == {"min": 30, "max": 81, "mean": 55.5}
    counts = stats["supervision"]
    assert list(counts["visible"]["counts"]) == list(VISIBLE_CLASSES)
    assert list(counts["surface"]["counts"]) == list(SURFACE_CLASSES)
    assert list(counts["content"]["counts"]) == list(CONTENT_CLASSES)
    assert counts["visible"]["counts"] == dict.fromkeys(VISIBLE_CLASSES, 0) | {
        "one": 1, "five": 1, "flag": 1, "question_mark": 1, "hidden": 107,
    }
    assert counts["visible"]["denominator"] == 111
    assert counts["surface"]["counts"] == {"revealed": 2, "unrevealed": 109}
    assert counts["surface_valid"] == counts["surface"]["denominator"] == 111
    assert counts["surface_ignored"] == 0
    assert counts["surface"]["proportions"]["revealed"] == 2 / 111
    assert counts["visible"]["proportions"]["hidden"] == 107 / 111
    assert counts["content"]["counts"] == dict.fromkeys(CONTENT_CLASSES, 0) | {
        "none": 107, "one": 1, "five": 1, "flag": 1, "question_mark": 1,
    }
    assert counts["content"]["denominator"] == 111
    assert stats["visible_board_coverage"]["hidden"] == 2
    assert stats["visible_board_coverage"]["question_mark"] == 1
    assert stats["visible_board_coverage"]["one"] == 1
    assert stats["board_context"]["counts"] == {
        "no_numbered_cells": 0, "both": 2, "only_revealed": 0,
        "only_unrevealed": 0, "no_valid_surface": 0,
    }
    context = stats["board_context"]["distributions"]
    assert context["numbered_cells"] == {"1": 2}
    assert context["revealed_surface_cells"] == {"1": 2}
    assert context["unrevealed_surface_cells"] == {"80": 1, "29": 1}
    assert stats["strata"]["style"]["microsoft"]["boards"] == 2
    assert stats["strata"]["status"]["active"]["visible_board_coverage"]["hidden"] == 2
    assert stats["strata"]["appearance_policy"]["mixed"]["cells"] == 111
    assert stats["strata"]["pitch_bin"]["[16,24)"]["cells"] == 111
    assert stats["strata"]["palette_relationship"]["unavailable"]["boards"] == 2
    assert stats["board_distributions"]["extraction_size"] == {"21": 2}
    assert stats["cell_distributions"]["extraction_size"] == {"21": 111}
    assert stats["board_distributions"]["generation_mode"] == {"balanced": 2}
    assert stats["cell_distributions"]["board_branch"] == {"beginner": 81, "variable": 30}
    assert sum(stats["realized_pitch_xy_px_rounded_6dp_cell_counts"].values()) == 111
    assert stats["board_distributions"]["board_branch"] == {"beginner": 1, "variable": 1}
    assert stats["board_distributions"]["mine_count"] == {"16": 1, "6": 1}
    assert stats["board_distributions"]["requested_progress"] == {"[80%,90%)": 2}
    assert stats["board_distributions"]["realized_progress"] == {"[0%,10%)": 2}
    assert sum(stats["realized_pitch_xy_px_rounded_6dp"].values()) == 2
    assert report["splits"]["val"]["statistics"]["supervision"]["surface"]["proportions"]["revealed"] is None


def test_bad_invocation_rejected_before_reading(tmp_path):
    with pytest.raises(ValueError, match="level"):
        validate_dataset(tmp_path, level="unknown")
    with pytest.raises(ValueError, match="positive integers"):
        validate_dataset(tmp_path, level="extraction", output_width=True)


@pytest.mark.parametrize("problem, message", [
    ("root", "root directory"), ("manifest", "Missing dataset manifest"),
    ("incomplete", "incomplete"), ("version", "schema version"), ("digest", "config_sha256"),
])
def test_invalid_publication_is_reported_without_visiting_samples(completed_dataset, problem, message):
    root, manifest, _, _ = completed_dataset
    if problem == "root":
        root = root / "absent"
    elif problem == "manifest":
        (root / "dataset.json").unlink()
    elif problem == "incomplete":
        (root / INCOMPLETE_MARKER).touch()
    else:
        manifest.update({"schema_version": 3} if problem == "version" else {"config_sha256": "f" * 64})
        _write(root / "dataset.json", manifest)
    report = validate_dataset(root, level="extraction")
    assert not report["valid"] and message in report["errors"][0]["message"]
    assert report["checks"]["manifest"] and not report["checks"]["inventory"]
    assert not report["checks"]["images"] and report["statistics"] is None


def test_bad_inventory_and_annotation_do_not_hide_other_diagnostics(completed_dataset):
    root, _, _, _ = completed_dataset
    directory = root / "train"
    (directory / "000000" / "image.png").unlink()
    (directory / "unexpected").mkdir()
    sample = directory / "000001" / "annotation.json"
    annotation = _read(sample)
    annotation["targets"]["surface_valid"][0][0] = False
    _write(sample, annotation)
    (root / "val").rmdir()
    report = validate_dataset(root)
    assert not report["valid"] and report["statistics"]["boards"] == 1
    assert not report["checks"]["images"]
    assert {(item["stage"], item["split"], item["sample_id"]) for item in report["errors"]} == {
        ("inventory", "train", None), ("inventory", "train", "000000"),
        ("annotation", "train", "000001"), ("inventory", "val", None),
    }


@pytest.mark.parametrize("failure", ["corrupt", "dimensions"])
def test_image_failures_do_not_affect_metadata_only_results(completed_dataset, failure):
    root, _, _, _ = completed_dataset
    path = root / "train" / "000000" / "image.png"
    if failure == "corrupt":
        path.write_bytes(path.read_bytes()[:26])
    else:
        Image.new("RGB", (1, 1)).save(path)
    assert validate_dataset(root, level="metadata")["valid"]
    report = validate_dataset(root)
    assert report["level"] == "images" and not report["valid"]
    assert report["splits"]["train"]["images_validated"] == 1
    assert report["statistics"]["boards"] == 2
    assert report["errors"][0]["stage"] == "image" and report["errors"][0]["sample_id"] == "000000"


@pytest.mark.parametrize("failure", ["mask", "rectangles", "shape"])
def test_extraction_failure_is_reported_per_board(completed_dataset, monkeypatch, failure):
    root, _, _, _ = completed_dataset
    extract = loader.extract_cells

    def damaged(*args, **kwargs):
        result = extract(*args, **kwargs)
        if (result.rows, result.columns) != (9, 9):
            return result
        if failure == "mask":
            result.valid[0, 0] = False
            return result
        if failure == "rectangles":
            result.source_rectangles[0, 0, 2] += .25
            return result
        return replace(result, images=result.images[..., :2])

    monkeypatch.setattr(loader, "extract_cells", damaged)
    report = validate_dataset(root, level="extraction")
    assert report["extraction_size"] == [32, 32]
    assert not report["valid"] and report["splits"]["train"]["boards_extracted"] == 1
    assert report["errors"][0]["stage"] == "extraction" and report["errors"][0]["sample_id"] == "000000"
    counts = report["statistics"]["supervision"]["extraction"]
    assert counts["invalid"] == (1 if failure == "mask" else 0)
    assert counts["valid"] == (110 if failure == "mask" else 111)


def test_within_split_observation_duplicates_are_allowed(completed_dataset):
    root, manifest, first, _ = completed_dataset
    train = root / "train"
    duplicate = deepcopy(first)
    duplicate["sample_id"] = "000001"
    duplicate["provenance"]["attempt_seed"] = f"{manifest['generation_config']['seed']}:train:1:0:scene"
    _write(train / "000001" / "annotation.json", duplicate)
    copyfile(train / "000000" / "image.png", train / "000001" / "image.png")
    _write(root / "generation_report.json", _recorded_report(root, manifest))
    report = validate_dataset(root)
    assert report["valid"] and report["generation_report"]["status"] == "matched"
    for kind, key in (("board", "board_id"), ("game_state", "game_state_id")):
        identities = report["identities"][kind]
        assert identities["unique"] == identities["unique_by_split"]["train"] == 1
        assert identities["within_split_duplicates"]["train"] == {first["source"][key]: ["000000", "000001"]}
    assert report["statistics"]["visible_board_coverage"]["five"] == 2


def test_cross_split_board_and_game_state_overlaps_are_integrity_errors(completed_dataset):
    root, manifest, first, _ = completed_dataset
    config = replace(GenerationConfig.from_dict(manifest["generation_config"]), train=1, val=1, test=0)
    digest = config_fingerprint(config)
    manifest.update(generation_config=config.to_dict(), config_sha256=digest)
    _write(root / "dataset.json", manifest)
    train, val = root / "train" / "000000", root / "val" / "000000"
    (root / "train" / "000001").rename(val)
    first = first | {"config_sha256": digest}
    _write(train / "annotation.json", first)
    validation = deepcopy(first)
    validation["split"] = "val"
    validation["provenance"]["attempt_seed"] = f"{config.seed}:val:0:0:scene"
    _write(val / "annotation.json", validation)
    copyfile(train / "image.png", val / "image.png")
    sidecar = _recorded_report(root, manifest)
    sidecar["identities"]["cross_split_isolated"] = False
    _write(root / "generation_report.json", sidecar)
    report = validate_dataset(root)
    assert not report["valid"]
    assert report["generation_report"]["status"] == "matched"
    assert report["splits"]["train"]["annotations_validated"] == 1
    assert report["splits"]["val"]["annotations_validated"] == 1
    assert {issue["stage"] for issue in report["errors"]} == {"identities"}
    for kind, key in (("board", "board_id"), ("game_state", "game_state_id")):
        assert report["identities"][kind]["cross_split_overlaps"] == {
            first["source"][key]: {"train": ["000000"], "val": ["000000"]},
        }
    assert len([issue for issue in report["errors"] if issue["stage"] == "identities"]) == 2


def test_generation_report_accounting_is_checked_and_validation_is_read_only(completed_dataset):
    root, manifest, _, _ = completed_dataset
    path = root / "train" / "000000" / "annotation.json"
    annotation = _read(path)
    annotation["provenance"]["attempt"] = 1
    annotation["provenance"]["attempt_seed"] = f"{manifest['generation_config']['seed']}:train:0:1:scene"
    _write(path, annotation)
    sidecar = _recorded_report(root, manifest)
    _write(root / "generation_report.json", sidecar)
    assert sidecar["splits"]["train"]["attempts"] == sidecar["totals"]["attempts"] == 3
    assert sidecar["splits"]["train"]["rejections"] == sidecar["totals"]["rejections"] == 1
    assert sidecar["splits"]["train"]["rejection_reasons"] == {"source_fit": 1}

    def snapshot():
        return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob("*") if path.is_file()}

    before = snapshot()
    report = validate_dataset(root, level="extraction", output_height=2, output_width=2)
    comparison = report["generation_report"]
    assert report["valid"] and comparison["status"] == "matched"
    assert comparison["not_reconstructible"] == ["individual rejection reasons", "elapsed generation time"]
    assert {"splits.train.attempts", "splits.train.rejections", "totals.attempts", "totals.rejections"} <= set(comparison["compared_fields"])
    assert snapshot() == before

    sidecar["totals"]["attempts"] += 1
    _write(root / "generation_report.json", sidecar)
    invalid = validate_dataset(root, level="metadata")
    assert not invalid["valid"] and invalid["generation_report"]["status"] == "mismatch"
    assert "totals.attempts" in {item["field"] for item in invalid["generation_report"]["mismatches"]}

    sidecar["totals"]["attempts"] -= 1
    sidecar["splits"]["train"]["rejection_reasons"] = {"source_fit": 2}
    _write(root / "generation_report.json", sidecar)
    invalid = validate_dataset(root, level="metadata")
    assert not invalid["valid"] and invalid["generation_report"]["status"] == "mismatch"
    assert any("rejection accounting" in issue["message"] for issue in invalid["errors"])


def test_generation_report_statistics_mismatch_is_error(completed_dataset):
    root = completed_dataset[0]
    sidecar = _read(root / "generation_report.json")
    sidecar["splits"]["train"]["statistics"]["supervision"]["visible"]["counts"]["hidden"] = 1
    _write(root / "generation_report.json", sidecar)
    report = validate_dataset(root, level="metadata")
    comparison = report["generation_report"]
    assert not report["valid"] and comparison["status"] == "mismatch"
    assert [item["field"] for item in comparison["mismatches"]] == ["splits.train.statistics"]


def test_partial_annotation_scan_does_not_compare_unavailable_statistics(completed_dataset):
    root = completed_dataset[0]
    (root / "train" / "000000" / "annotation.json").unlink()
    report = validate_dataset(root, level="metadata")
    comparison = report["generation_report"]
    assert not report["valid"] and comparison["status"] == "partial"
    assert not comparison["mismatches"]
    assert "splits.train.statistics" not in comparison["compared_fields"]
    assert "statistics" not in comparison["compared_fields"]
    assert "splits.val.statistics" in comparison["compared_fields"]


# Explicit projection of the pre-CR.4e saved-report contract, independent of
# DatasetStatistics.summary's compatibility implementation.
def _revision_one_statistics(stats):
    stats.pop("cell_distributions")
    stats.pop("realized_pitch_xy_px_rounded_6dp_cell_counts")
    for key in ("pitch_path", "requested_pitch_bin", "fitted_pitch_bin", "pitch_bin",
                "extraction_size", "generation_mode", "gameplay_state", "capture_resampling",
                "color_mode", "colorfulness", "palette_relationship", "all_hidden"):
        stats["board_distributions"].pop(key, None)
    for key in ("extraction_size", "pitch_path", "generation_mode", "gameplay_state"):
        stats["strata"].pop(key)
    for key in ("pitch_bin", "palette_relationship"):
        stats["strata"][key] = {}


def test_legacy_report_is_validated_and_enriched_without_rewriting(completed_dataset):
    root = completed_dataset[0]
    path = root / "generation_report.json"
    saved = _read(path)
    assert saved.pop("statistics_revision") == 3
    for stats in [saved["statistics"], *(entry["statistics"] for entry in saved["splits"].values())]:
        _revision_one_statistics(stats)
    _write(path, saved)
    before = path.read_bytes()
    result = validate_dataset(root, level="extraction")
    assert result["valid"] and result["generation_report"]["statistics_revision"] == 1
    assert result["statistics"]["cell_distributions"]["pitch_path"] == {"scaled": 111}
    assert path.read_bytes() == before
    saved["statistics"]["board_distributions"]["style"]["microsoft"] = 99
    _write(path, saved)
    assert not validate_dataset(root, level="metadata")["valid"]


@pytest.mark.parametrize("revision", [None, True, 4, "2"])
def test_invalid_statistics_revision_is_rejected(completed_dataset, revision):
    root = completed_dataset[0]
    path = root / "generation_report.json"
    saved = _read(path)
    saved["statistics_revision"] = revision
    _write(path, saved)
    result = validate_dataset(root, level="metadata")
    assert not result["valid"]
    assert any("unsupported statistics revision" in issue["message"] for issue in result["errors"])


def test_new_statistics_are_checked_not_just_legacy_fields(completed_dataset):
    root = completed_dataset[0]
    path = root / "generation_report.json"
    saved = _read(path)
    saved["statistics"]["cell_distributions"]["pitch_path"]["scaled"] = 2
    _write(path, saved)
    result = validate_dataset(root, level="metadata")
    assert not result["valid"]
    assert result["generation_report"]["mismatches"][0]["field"] == "statistics"
