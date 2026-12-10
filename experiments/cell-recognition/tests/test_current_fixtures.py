"""Contracts for the shared, deterministic schema-4 test dataset."""

import json

import numpy as np

from cell_recognition.dataset import BoardDataset, validate_dataset
from cell_recognition.dataset.schema import config_fingerprint, validate_annotation, validate_manifest


def test_shared_records_are_current(record_v4, records):
    assert records == record_v4
    manifest, annotation = records
    assert manifest["schema_version"] == annotation["schema_version"] == 4
    assert "generation_config" in manifest and "sampling_config" not in manifest
    assert config_fingerprint(validate_manifest(manifest)) == manifest["config_sha256"]
    validate_annotation(annotation, manifest=manifest)


def test_completed_dataset_and_report(completed_dataset):
    root, manifest, first, images = completed_dataset
    dataset = BoardDataset(root, "train")
    assert len(dataset) == 2 and len(BoardDataset(root, "val")) == len(BoardDataset(root, "test")) == 0
    boards = list(dataset)
    assert [(board.metadata.rows, board.metadata.columns) for board in boards] == [(9, 9), (5, 6)]
    assert boards[0].metadata.annotation == first
    assert len({board.metadata.board_id for board in boards}) == 2
    assert len({board.metadata.game_state_id for board in boards}) == 2
    for board in boards:
        assert any(value % 1 for value in board.metadata.x_edges[1:-1])
        np.testing.assert_array_equal(board.image, images[board.metadata.sample_id])
    report = validate_dataset(root, level="extraction")
    assert report["valid"] and report["generation_report"]["status"] == "matched"
    assert report["config_sha256"] == manifest["config_sha256"]
    sidecar = json.loads((root / "generation_report.json").read_text())
    assert sidecar["totals"]["attempts"] == sidecar["totals"]["exported_boards"] == 2


def test_missing_current_report_is_detected(completed_dataset):
    root = completed_dataset[0]
    (root / "generation_report.json").unlink()
    report = validate_dataset(root, level="metadata")
    assert not report["valid"] and report["generation_report"]["status"] == "invalid"
    assert any(item["stage"] == "generation_report" for item in report["errors"])
