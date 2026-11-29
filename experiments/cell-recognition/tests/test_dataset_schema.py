import json

import pytest

from cell_recognition.dataset.sampling_config import SourceLimits, preset
from cell_recognition.dataset.schema import (
    EVALUATION_POLICY, SCHEMA_VERSION, config_fingerprint, label_contract,
    validate_annotation, validate_manifest,
)
from cell_recognition.labels import encode_cell_targets


@pytest.fixture
def records():
    config = preset("smoke")
    digest = config_fingerprint(config)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "smoke",
        "evaluation_policy": EVALUATION_POLICY,
        "labels": label_contract(),
        "sampling_config": config.to_dict(),
        "config_sha256": digest,
        "provenance": {
            "generator_revision": "generator-1", "renderer_revision": "renderer-1",
            "source_revision": "commit-id", "environment": {"python": "3.13.18"},
        },
    }
    states = [[9] * 9 for _ in range(9)]
    states[0][:3] = [5, 10, 14]
    opened = [[False] * 9 for _ in range(9)]
    opened[0][0] = True
    edges = [0] + [(index * 20 - 1) * 187 / 178 for index in range(1, 9)] + [187]
    annotation = {
        "schema_version": SCHEMA_VERSION,
        "split": "train",
        "sample_id": "000000",
        "config_sha256": digest,
        "source": {
            "board_id": "board-" + "a" * 64, "game_state_id": "state-" + "b" * 64,
            "status": "active", "rows": 9, "columns": 9, "image_size": [187, 187],
            "x_edges": edges.copy(), "y_edges": edges.copy(), "cell_states": states,
            "opened_surfaces": opened,
            "rendering": {
                "style": "microsoft", "theme": "default", "renderer": "microsoft_hd",
                "mode": "grid", "native_size": [178, 178],
                "style_parameters": {
                    "pitch": 20, "pitch_x": 20, "pitch_y": 20, "gap": 2,
                    "cell_size": 18, "base_cell_size": 18, "cell_width": 18, "cell_height": 18,
                    "zoom": 1.0, "font_family": "Arial", "font_scale": .72, "bold": True,
                    "mine_variant": "classic", "digit_palette": ["#012345"] * 8,
                },
            },
        },
        "provenance": {
            "sample_seed": 111, "game_seed": 222, "scene_seed": 333, "appearance_seed": 444,
            "board_category": "beginner", "pitch_bin": 2, "requested_pitch": 21,
            "appearance_policy": "moderate", "progress_category": "middle",
            "requested_progress": .20, "realized_progress": 1 / 71, "mine_count": 10,
            "elapsed_seconds": 7, "generation_mode": "targeted", "target_category": "number_5",
            "target_position": [0, 0], "target_observed": True,
            "requested_question_marks": 1, "visible_question_marks": 1,
        },
    }
    _set_targets(annotation)
    return manifest, annotation


def _set_targets(annotation):
    source = annotation["source"]
    labels = encode_cell_targets(source["cell_states"], opened_surfaces=source["opened_surfaces"])
    annotation["targets"] = {name: getattr(labels, name).tolist()
                             for name in ("surface", "content", "surface_valid")}


def test_versioned_contract_and_fractional_annotation_round_trip(records):
    manifest, annotation = json.loads(json.dumps(records))
    assert config_fingerprint(validate_manifest(manifest)) == annotation["config_sha256"]
    assert manifest["labels"]["visible"][14] == "question_mark"
    assert manifest["labels"]["surface"] == ["unrevealed", "revealed"]
    assert manifest["labels"]["content"][9:11] == ["flag", "question_mark"]
    assert annotation["source"]["x_edges"][1] == 19 * 187 / 178
    validate_annotation(annotation, manifest=manifest)


def test_unrecorded_surface_uses_explicit_ignored_flag_target(records):
    manifest, annotation = records
    annotation["source"]["opened_surfaces"] = None
    _set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
    assert annotation["targets"]["surface"][0][1] == -1
    assert not annotation["targets"]["surface_valid"][0][1]
    annotation["targets"]["surface_valid"][0][1] = True
    with pytest.raises(ValueError, match="surface_valid"):
        validate_annotation(annotation, manifest=manifest)


def test_lost_game_can_record_fewer_visible_marks_than_requested(records):
    manifest, annotation = records
    source = annotation["source"]
    source["status"] = "lost"
    source["cell_states"][1][0] = 12
    source["opened_surfaces"][1][0] = True
    annotation["provenance"].update(progress_category=None, requested_question_marks=2)
    _set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize("section, key, value, message", [
    ("source", "board_id", "not-a-board", "board_id"),
    ("source", "game_state_id", "not-a-state", "game_state_id"),
    ("source", "x_edges", [0, 1], "one more edge"),
    ("source", "x_edges", [0, 1, 1, 3, 4, 5, 6, 7, 8, 9], "strictly increasing"),
    ("source", "x_edges", [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9], "inside"),
    ("source", "y_edges", [0, 1, 2, 3, 4, 5, 6, 7, 8, 188], "inside"),
    ("source", "y_edges", [0, 1, 2, 3, 4, 5, 6, 7, 8, float("inf")], "finite"),
    ("source", "cell_states", [[15] * 9] * 9, "canonical integer IDs"),
    ("source", "opened_surfaces", [[True]], "opened_surfaces"),
    ("targets", "content", [[14] * 9] * 9, "content targets"),
    ("targets", "surface", [[-1] * 9] * 9, "surface targets"),
    ("provenance", "game_seed", True, "game_seed"),
    ("provenance", "target_position", [1, 1], "requested target"),
    ("provenance", "target_observed", False, "requested target"),
    ("provenance", "target_category", "wrong_flag", "unsupported target"),
    ("provenance", "visible_question_marks", 0, "question mark counts"),
    ("provenance", "realized_progress", .2, "realized_progress"),
    ("provenance", "progress_category", "early", "active category"),
    ("provenance", "pitch_bin", 1, "selected pitch bin"),
])
def test_invalid_board_annotations(records, section, key, value, message):
    manifest, annotation = records
    annotation[section][key] = value
    with pytest.raises(ValueError, match=message):
        validate_annotation(annotation, manifest=manifest)


def test_annotation_requires_consistent_board_shape_and_provenance(records):
    manifest, annotation = records
    states = annotation["source"]["cell_states"]
    opened = annotation["source"]["opened_surfaces"]
    last_state_row, last_surface_row = states.pop(), opened.pop()
    with pytest.raises(ValueError, match="board dimensions"):
        validate_annotation(annotation, manifest=manifest)
    states.append(last_state_row)
    opened.append(last_surface_row)
    del annotation["provenance"]["appearance_seed"]
    with pytest.raises(ValueError, match="sample provenance"):
        validate_annotation(annotation, manifest=manifest)


def test_manifest_and_annotation_identity_requirements(records):
    manifest, annotation = records
    annotation["config_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="does not match manifest"):
        validate_annotation(annotation, manifest=manifest)
    annotation["config_sha256"] = manifest["config_sha256"]
    annotation["sample_id"] = "000040"
    with pytest.raises(ValueError, match="outside the manifest split count"):
        validate_annotation(annotation, manifest=manifest)
    manifest["sampling_config"]["seed"] = 17
    with pytest.raises(ValueError, match="does not match sampling_config"):
        validate_manifest(manifest)
    del manifest["provenance"]["renderer_revision"]
    with pytest.raises(ValueError, match="dataset provenance"):
        validate_manifest(manifest)


def test_manifest_rejects_reordered_classes(records):
    manifest, _ = records
    manifest["labels"]["visible"].reverse()
    with pytest.raises(ValueError, match="class contract"):
        validate_manifest(manifest)


def test_manifest_resource_limits_apply_to_native_and_final_canvases(records):
    manifest, annotation = records
    config = preset("smoke", limits=SourceLimits(max_width=186))
    manifest.update(sampling_config=config.to_dict(), config_sha256=config_fingerprint(config))
    annotation["config_sha256"] = manifest["config_sha256"]
    with pytest.raises(ValueError, match="exceeds source limits"):
        validate_annotation(annotation, manifest=manifest)


def test_mixed_integer_and_boolean_state_labels_are_rejected(records):
    _, annotation = records
    annotation["source"]["cell_states"][0][0] = True
    with pytest.raises(ValueError, match="cell_states"):
        validate_annotation(annotation)
