"""Notebook reporting must support local-only and saved global evaluation."""
from types import SimpleNamespace

import matplotlib.pyplot as plt
from PIL import Image
import pytest

from grid_geometry.evaluation.diagnostics import DiagnosticGallery, failure_selection
from grid_geometry.evaluation.global_diagnostics import global_failure_groups, plot_global_record, select_global_examples
from grid_geometry.evaluation.reporting import grouped_evaluation, recognition_summary
from grid_geometry.evaluation.runs import file_hash, require_evaluation_identity


def test_local_only_reports_do_not_invent_global_decisions(capsys):
    record = {
        "sample_id": "a",
        "positive": True,
        "complete": True,
        "local_correct": True,
        "local_geometry_correct": True,
        "local_accepted": True,
        "local_boundaries": {
            "left": {
                "eligible": True,
                "position": 2.0,
                "expected_index": 0,
                "predicted_index": 1,
                "integer_error": 1,
            },
        },
    }
    summary = recognition_summary([record])
    assert summary["counts"]["Local lattice recall"] == (1, 1)
    assert "Complete board recall" not in summary["counts"]
    assert summary["complete_board"] is None
    assert summary["dimensions"]["joint"] is None
    metadata = {"a": {}}
    groups = grouped_evaluation([record], metadata, {})
    assert all("Complete board recall" not in group["counts"] for values in groups.values() for group in values.values())
    assert failure_selection([record], metadata, "boundary_incorrect") == [record]
    assert failure_selection([record], metadata, "complete_missing") == []
    gallery = DiagnosticGallery(SimpleNamespace(), [record], metadata, "test", "cpu", visualize=False)
    gallery.show([record])
    assert "Saved physical sides" in capsys.readouterr().out
    assert gallery.model is None


def test_shared_report_identity(tmp_path):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"checkpoint")
    settings = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "dataset_root": str(tmp_path / "dataset"),
        "training_dataset_identity": "training",
    }
    require_evaluation_identity(settings, checkpoint, tmp_path / "dataset", "training")
    with pytest.raises(ValueError, match="different inputs"):
        require_evaluation_identity(settings, checkpoint, tmp_path / "other", "training")
    with pytest.raises(ValueError, match="different inputs"):
        require_evaluation_identity(settings, checkpoint, tmp_path / "dataset", "other")
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different inputs"):
        require_evaluation_identity(settings, checkpoint, tmp_path / "dataset", "training")


def test_global_failure_selection_is_bounded_and_distinct():
    records = [
        {"sample_id": i, "category": "small" if i < 3 else "large", "candidate": candidate, "correct": correct, "accepted": accepted}
        for i, (candidate, correct, accepted) in enumerate((
            (None, False, False), ({}, False, False), ({}, False, True), ({}, True, False), ({}, True, True),
        ))
    ]
    assert [len(v) for v in global_failure_groups(records).values()] == [1, 1, 1, 1]
    chosen = select_global_examples(records, seed=42, failure_limit=1)
    assert chosen == select_global_examples(list(reversed(records)), seed=42, failure_limit=1)
    assert set(range(4)) <= set(chosen)
    assert len(select_global_examples(records, seed=42, failure_limit=0)) == 2


def test_global_plot_uses_saved_known_extents(tmp_path):
    (tmp_path / "global").mkdir()
    Image.new("RGB", (40, 30)).save(tmp_path / "global" / "example.png")
    record = {
        "image": "example.png",
        "sample_id": 1,
        "category": "small",
        "status": "accepted",
        "correct": True,
        "accepted": True,
        "target_geometry": {"visible_box": [4, 4, 36, 26]},
        "detection_box": [6, 6, 35, 25],
        "candidate": {"physical_box": [4, 4, 36, 26], "lattice_box": [4, 4, 36, 26], "rows": 2, "columns": 4},
        "boundaries": {},
        "model_calls": {"total": 3},
        "search": {
            "selected_scale": 1,
            "initial_indices": [0],
            "coverage_observations": 1,
            "observations": [
                {"known_source_box": [5, 5, 30, 25]},
                {"known_source_box": [0, 5, 15, 25]},
                {"known_source_box": [0, 0, 15, 15]},
            ],
        },
    }
    fig = plot_global_record(tmp_path, record)
    try:
        geometry_ax, search_ax = fig.axes
        assert geometry_ax.get_xlim() == (0, 40)
        assert geometry_ax.get_ylim() == (30, 0)
        assert len(geometry_ax.collections) == 1
        assert [p.get_label() for p in search_ax.patches] == [
            "Ground truth", "Perturbed detection", "Initial tile", "Retry tile", "Coverage tile",
        ]
        assert search_ax.patches[-1].get_xy() == (0, 0)
    finally:
        plt.close(fig)
    record["candidate"] = None
    record["boundaries"] = {"left": {"position": 4.0}}
    fig = plot_global_record(tmp_path, record)
    try:
        assert len(fig.axes[0].lines) == 1
    finally:
        plt.close(fig)
