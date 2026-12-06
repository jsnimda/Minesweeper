from dataclasses import replace
import hashlib
import json
from shutil import copyfile
from types import SimpleNamespace

from PIL import Image
import pytest

from cell_recognition.dataset import validate_dataset
from cell_recognition.dataset import loader
from cell_recognition.dataset.generation_report import GenerationReport
from cell_recognition.dataset.sampling_config import LegacySamplingConfig
from cell_recognition.dataset.schema import INCOMPLETE_MARKER, config_fingerprint, validate_manifest
from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _recorded_report(root, manifest):
    """Construct an exporter sidecar from the test fixture, without rendering."""
    report = GenerationReport(validate_manifest(manifest))
    for directory in sorted((root / "train").iterdir()):
        annotation = _read(directory / "annotation.json")
        source, provenance = annotation["source"], annotation["provenance"]
        request = SimpleNamespace(
            **provenance, rows=source["rows"], columns=source["columns"], status=source["status"],
            style=source["rendering"]["style"],
        )
        report.attempt("train", request)
        report.accept("train", request, annotation)
    return report.summary("complete", manifest["config_sha256"])


def test_appearance_report_keeps_board_phases_separate(completed_dataset):
    root, manifest, _, _ = completed_dataset
    sidecar = _recorded_report(root, manifest)
    groups = {(g['phase'], g['outcome'], g['unit']): g
              for g in sidecar['appearance_statistics']['overall']['groups']}
    assert groups['requested', 'accepted', 'board']['observations'] == 2
    assert groups['resolved', 'accepted', 'board']['observations'] == 2
    assert groups['capture', 'accepted', 'board']['observations'] == 2
    assert ('sampled', 'attempted', 'board') not in groups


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
    assert result["schema_version"] == 2 and result["config_sha256"] == manifest["config_sha256"]
    assert result["checks"]["annotations"] and result["checks"]["identities"]
    assert result["checks"]["images"] == bool(images) and result["checks"]["extraction"] == bool(masks)
    assert len(opened) == images and len(extracted) == masks
    assert extracted == [dict(output_height=3, output_width=5)] * masks
    assert result["splits"]["train"]["annotations_validated"] == 2
    assert result["splits"]["train"]["images_validated"] == images
    assert result["splits"]["train"]["boards_extracted"] == masks
    assert result["generation_report"]["status"] == "missing"
    assert {item["stage"] for item in result["warnings"]} == {"coverage", "generation_report"}
    supervision = result["statistics"]["supervision"]
    assert supervision["extraction"] == ({"masks_checked": 2, "valid": 111, "invalid": 0} if masks else None)
    assert supervision["surface_ignored"] == 1
    json.dumps(result, allow_nan=False)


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
        "five": 1, "flag": 1, "question_mark": 1, "hidden": 108,
    }
    assert counts["surface"]["counts"] == {"revealed": 1, "unrevealed": 109}
    assert counts["surface_valid"] == counts["surface"]["denominator"] == 110
    assert counts["surface"]["proportions"]["revealed"] == 1 / 110
    assert counts["visible"]["proportions"]["hidden"] == 108 / 111
    assert counts["content"]["counts"]["none"] == 108 and counts["content"]["denominator"] == 111
    assert stats["visible_board_coverage"]["hidden"] == 2
    assert stats["visible_board_coverage"]["question_mark"] == 1
    assert stats["visible_board_coverage"]["one"] == 0
    assert stats["board_context"]["counts"] == {
        "no_numbered_cells": 1, "both": 1, "only_revealed": 0,
        "only_unrevealed": 1, "no_valid_surface": 0,
    }
    context = stats["board_context"]["distributions"]
    assert context["numbered_cells"] == {"0": 1, "1": 1}
    assert context["revealed_surface_cells"] == {"0": 1, "1": 1}
    assert context["unrevealed_surface_cells"] == {"79": 1, "30": 1}
    assert stats["strata"]["style"]["microsoft"]["boards"] == 2
    assert stats["strata"]["pitch_bin"]["2"]["cells"] == 111
    assert stats["strata"]["status"]["new"]["visible_counts"]["hidden"] == 30
    assert stats["strata"]["status"]["active"]["visible_board_coverage"]["hidden"] == 1
    assert stats["board_distributions"]["observed_target"] == {"number_5": 1}
    assert stats["board_distributions"]["visible_question_marks"] == {"0": 1, "1": 1}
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
        manifest.update({"schema_version": 4} if problem == "version" else {"config_sha256": "f" * 64})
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
    root, _, first, _ = completed_dataset
    train = root / "train"
    _write(train / "000001" / "annotation.json", first | {"sample_id": "000001"})
    copyfile(train / "000000" / "image.png", train / "000001" / "image.png")
    report = validate_dataset(root)
    assert report["valid"]
    for kind, key in (("board", "board_id"), ("game_state", "game_state_id")):
        identities = report["identities"][kind]
        assert identities["unique"] == identities["unique_by_split"]["train"] == 1
        assert identities["within_split_duplicates"]["train"] == {first["source"][key]: ["000000", "000001"]}
    assert report["statistics"]["visible_board_coverage"]["five"] == 2


def test_cross_split_board_and_game_state_overlaps_are_integrity_errors(completed_dataset, historical_config):
    root, manifest, first, _ = completed_dataset
    config = replace(historical_config, train=1, val=1, test=0)
    digest = config_fingerprint(config)
    manifest.update(sampling_config=config.to_dict(), config_sha256=digest)
    _write(root / "dataset.json", manifest)
    train, val = root / "train" / "000000", root / "val" / "000000"
    (root / "train" / "000001").rename(val)
    first = first | {"config_sha256": digest}
    _write(train / "annotation.json", first)
    _write(val / "annotation.json", first | {"split": "val"})
    copyfile(train / "image.png", val / "image.png")
    report = validate_dataset(root)
    assert not report["valid"]
    for kind, key in (("board", "board_id"), ("game_state", "game_state_id")):
        assert report["identities"][kind]["cross_split_overlaps"] == {
            first["source"][key]: {"train": ["000000"], "val": ["000000"]},
        }
    assert len([issue for issue in report["errors"] if issue["stage"] == "identities"]) == 2


def test_generation_report_agreement_is_read_only_and_attempts_remain_unverified(completed_dataset):
    root, manifest, _, _ = completed_dataset
    sidecar = _recorded_report(root, manifest)
    sidecar["totals"]["attempts"] = 999
    _write(root / "generation_report.json", sidecar)

    def snapshot():
        return {path.relative_to(root): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in root.rglob("*") if path.is_file()}

    before = snapshot()
    report = validate_dataset(root, level="extraction", output_height=2, output_width=2)
    assert report["valid"] and report["generation_report"]["status"] == "matched"
    assert "attempts" in report["generation_report"]["not_reconstructible"]
    assert "totals.attempts" not in report["generation_report"]["compared_fields"]
    assert snapshot() == before


def test_generation_report_mismatch_is_error_and_partial_scan_skips_missing_counts(completed_dataset):
    root, manifest, _, _ = completed_dataset
    sidecar = _recorded_report(root, manifest)
    sidecar["splits"]["train"]["cell_counts"]["visible"]["hidden"] = 1
    _write(root / "generation_report.json", sidecar)
    report = validate_dataset(root, level="metadata")
    comparison = report["generation_report"]
    assert not report["valid"] and comparison["status"] == "mismatch"
    assert [item["field"] for item in comparison["mismatches"]] == ["splits.train.cell_counts"]
    (root / "train" / "000000" / "annotation.json").unlink()
    report = validate_dataset(root, level="metadata")
    assert not report["valid"] and report["generation_report"]["status"] == "partial"
    assert report["generation_report"]["skipped_splits"] == ["train"]


def test_pre_strong_schema_v1_manifest_and_report_keep_original_fingerprint(completed_dataset):
    root, manifest, _, _ = completed_dataset
    snapshot = LegacySamplingConfig(train=2, val=0, test=0,
        appearance_weights=dict(faithful=.50, moderate=.50, strong=0.0)).to_dict()
    del snapshot["strong_palette"]
    snapshot["appearance_weights"] = dict(faithful=.50, moderate=.50, strong=0.0)
    payload = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    manifest.update(schema_version=1, sampling_config=snapshot, config_sha256=digest)
    _write(root / "dataset.json", manifest)
    for path in (root / "train").glob("*/annotation.json"):
        annotation = _read(path)
        annotation.update(schema_version=1, config_sha256=digest)
        annotation['provenance']['appearance_policy'] = 'moderate'
        del annotation['provenance']['requested_appearance']
        _write(path, annotation)
    sidecar = _recorded_report(root, manifest)
    _write(root / "generation_report.json", sidecar)
    report = validate_dataset(root)
    assert report["valid"] and report["schema_version"] == 1 and report["config_sha256"] == digest
    assert report["generation_report"]["status"] == "matched"
    assert report["statistics"]["strata"]["palette_relationship"] == {}
