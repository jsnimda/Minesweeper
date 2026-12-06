from dataclasses import replace
import json

import pytest

from cell_recognition.dataset.sampling_config import SourceLimits
from cell_recognition.dataset.schema import config_fingerprint, validate_annotation, validate_manifest


def test_versioned_contract_and_fractional_annotation_round_trip(records):
    manifest, annotation = json.loads(json.dumps(records))
    assert config_fingerprint(validate_manifest(manifest)) == annotation["config_sha256"]
    assert manifest["labels"]["visible"][14] == "question_mark"
    assert manifest["labels"]["surface"] == ["unrevealed", "revealed"]
    assert manifest["labels"]["content"][9:11] == ["flag", "question_mark"]
    assert annotation["source"]["x_edges"][1] == 19 * 187 / 178
    validate_annotation(annotation, manifest=manifest)


def test_shared_symbol_only_palette_is_valid_in_saved_annotations(records):
    manifest, annotation = records
    parameters = annotation['source']['rendering']['style_parameters']
    parameters['palette_override'] = {'mine_body': '#123456'}
    parameters['effective_palette'] = {'surfaces': None, 'symbol_overrides': {'mine_body': '#123456'},
                                       'question_mark': parameters['digit_palette'][6]}
    annotation['provenance']['requested_appearance']['palette_override'] = {'mine_body': '#123456'}
    restored = json.loads(json.dumps(annotation))
    validate_annotation(restored, manifest=manifest)


@pytest.mark.parametrize('axis', ['x_edges', 'y_edges'])
def test_schema_v2_rejects_inaccurate_interior_cell_boundaries(records, axis):
    manifest, annotation = records
    annotation['source'][axis][1] += .25
    with pytest.raises(ValueError, match='cell boundaries'):
        validate_annotation(annotation, manifest=manifest)


def test_schema_v2_rejects_native_size_inconsistent_with_pitch(records):
    manifest, annotation = records
    annotation['source']['rendering']['native_size'][0] += 1
    with pytest.raises(ValueError, match='native dimensions'):
        validate_annotation(annotation, manifest=manifest)


def test_unrecorded_surface_uses_explicit_ignored_flag_target(records, set_targets):
    manifest, annotation = records
    annotation["source"]["opened_surfaces"] = None
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
    assert annotation["targets"]["surface"][0][1] == -1
    assert not annotation["targets"]["surface_valid"][0][1]
    annotation["targets"]["surface_valid"][0][1] = True
    with pytest.raises(ValueError, match="surface_valid"):
        validate_annotation(annotation, manifest=manifest)


def test_lost_game_can_record_fewer_visible_marks_than_requested(records, set_targets):
    manifest, annotation = records
    source = annotation["source"]
    source["status"] = "lost"
    source["cell_states"][1][0] = 12
    source["opened_surfaces"][1][0] = True
    annotation["provenance"].update(progress_category=None, requested_question_marks=2)
    set_targets(annotation)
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


def test_manifest_resource_limits_apply_to_native_and_final_canvases(records, historical_config):
    manifest, annotation = records
    config = replace(historical_config, limits=SourceLimits(max_width=186))
    manifest.update(sampling_config=config.to_dict(), config_sha256=config_fingerprint(config))
    annotation["config_sha256"] = manifest["config_sha256"]
    with pytest.raises(ValueError, match="exceeds source limits"):
        validate_annotation(annotation, manifest=manifest)


def test_mixed_integer_and_boolean_state_labels_are_rejected(records):
    _, annotation = records
    annotation["source"]["cell_states"][0][0] = True
    with pytest.raises(ValueError, match="cell_states"):
        validate_annotation(annotation)
