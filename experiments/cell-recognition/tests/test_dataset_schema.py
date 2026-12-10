import json

import pytest

from cell_recognition.dataset.schema import config_fingerprint, validate_annotation, validate_manifest


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_unsupported_schema_versions_are_rejected(records, version):
    manifest, annotation = records
    manifest["schema_version"] = version
    with pytest.raises(ValueError, match="unsupported dataset schema version"):
        validate_manifest(manifest)
    annotation["schema_version"] = version
    with pytest.raises(ValueError, match="unsupported dataset schema version"):
        validate_annotation(annotation)


def test_unsupported_generator_revision_is_rejected(records):
    manifest, _ = records
    manifest["provenance"]["generator_revision"] = "cell-recognition-board-export-v4"
    with pytest.raises(ValueError, match="generator revision"):
        validate_manifest(manifest)


def test_versioned_contract_and_fractional_annotation_round_trip(records):
    manifest, annotation = json.loads(json.dumps(records))
    assert config_fingerprint(validate_manifest(manifest)) == annotation["config_sha256"]
    assert manifest["labels"]["visible"][14] == "question_mark"
    assert manifest["labels"]["surface"] == ["unrevealed", "revealed"]
    assert manifest["labels"]["content"][9:11] == ["flag", "question_mark"]
    assert annotation["source"]["x_edges"][1] == 20 * (187 / 180)
    validate_annotation(annotation, manifest=manifest)


def test_shared_symbol_only_palette_is_valid_in_saved_annotations(records):
    manifest, annotation = records
    override = {"mine_body": "#123456"}
    parameters = annotation['source']['rendering']['style_parameters']
    parameters["palette_override"] = override.copy()
    parameters["effective_palette"] = {"surfaces": None, "symbol_overrides": override.copy(),
                                       'question_mark': parameters['digit_palette'][6]}
    for name in ("requested_scene", "fitted_scene", "resolved_scene"):
        annotation["provenance"][name]["windows"][0]["content"]["appearance"]["palette_override"] = override.copy()
    validate_annotation(json.loads(json.dumps(annotation)), manifest=manifest)


@pytest.mark.parametrize("palette", [
    ["#000000"] * 7,
    ["#000000"] * 7 + ["not-a-color"],
    ["#000000"] * 7 + [None],
])
def test_invalid_digit_palettes_are_rejected(records, palette):
    manifest, annotation = records
    annotation["source"]["rendering"]["style_parameters"]["digit_palette"] = palette
    with pytest.raises(ValueError, match="digit_palette"):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize('axis', ['x_edges', 'y_edges'])
def test_schema5_rejects_inaccurate_interior_cell_boundaries(records, axis):
    manifest, annotation = records
    annotation['source'][axis][1] += .25
    with pytest.raises(ValueError, match='cell boundaries'):
        validate_annotation(annotation, manifest=manifest)


def test_schema5_rejects_native_size_inconsistent_with_pitch(records):
    manifest, annotation = records
    annotation['source']['rendering']['native_size'][0] += 1
    with pytest.raises(ValueError, match='native dimensions'):
        validate_annotation(annotation, manifest=manifest)


def test_schema5_requires_opened_surfaces_and_checks_targets(records, set_targets):
    manifest, annotation = records
    assert annotation["targets"]["surface"][0][1] == 0
    assert annotation["targets"]["surface_valid"][0][1]
    annotation["targets"]["surface_valid"][0][1] = False
    with pytest.raises(ValueError, match="surface_valid"):
        validate_annotation(annotation, manifest=manifest)
    annotation["source"]["opened_surfaces"] = None
    set_targets(annotation)
    assert annotation["targets"]["surface"][0][1] == 0
    assert annotation["targets"]["surface_valid"][0][1]
    with pytest.raises(ValueError, match="requires grid mode and opened surfaces"):
        validate_annotation(annotation, manifest=manifest)


def test_lost_game_question_mark_accounting(records, set_targets):
    manifest, annotation = records
    source, provenance = annotation["source"], annotation["provenance"]
    source["status"] = "lost"
    source["cell_states"][1][0] = 12
    source["opened_surfaces"][1][0] = True
    provenance["sampling"]["games"][0]["gameplay_category"] = "finished"
    for name in ("requested_scene", "fitted_scene", "resolved_scene"):
        provenance[name]["windows"][0]["content"]["status"] = "lost"
    set_targets(annotation)
    validate_annotation(annotation, manifest=manifest)
    assert provenance["visible_question_marks"] == 1
    assert annotation["targets"]["content"][0][2] == 10
    provenance["visible_question_marks"] = 0
    with pytest.raises(ValueError, match="visible counts or realized progress"):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize("path, value, message", [
    (("source", "board_id"), "not-a-board", "board_id"),
    (("source", "game_state_id"), "not-a-state", "game_state_id"),
    (("source", "x_edges"), [0, 1], "one more edge"),
    (("source", "x_edges"), [0, 1, 1, 3, 4, 5, 6, 7, 8, 9], "strictly increasing"),
    (("source", "x_edges"), [-1, 1, 2, 3, 4, 5, 6, 7, 8, 9], "inside"),
    (("source", "y_edges"), [0, 1, 2, 3, 4, 5, 6, 7, 8, 188], "inside"),
    (("source", "y_edges"), [0, 1, 2, 3, 4, 5, 6, 7, 8, float("inf")], "finite"),
    (("source", "cell_states"), [[16] * 9] * 9, "canonical integer IDs"),
    (("source", "opened_surfaces"), [[True]], "opened_surfaces"),
    (("targets", "content"), [[14] * 9] * 9, "content targets"),
    (("targets", "surface"), [[-1] * 9] * 9, "surface targets"),
    (("provenance", "attempt_seed"), "bad-seed", "invalid attempt seed"),
    (("provenance", "visible_question_marks"), 0, "visible counts or realized progress"),
    (("provenance", "realized_progress"), .2, "visible counts or realized progress"),
    (("provenance", "sampling", "games", 0, "gameplay_category"), "finished", "finished category requires"),
    (("provenance", "sampling", "games", 0, "board", "cell_size_category"), "normal", "sampled cell size outside policy"),
    (("provenance", "final_pitch"), [1, 1], "final_pitch disagrees"),
])
def test_invalid_board_annotations(records, path, value, message):
    manifest, annotation = records
    target = annotation
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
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
    del annotation["provenance"]["attempt_seed"]
    with pytest.raises(ValueError, match="schema 5 provenance fields"):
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
    manifest["generation_config"]["seed"] = 17
    with pytest.raises(ValueError, match="does not match generation_config"):
        validate_manifest(manifest)
    del manifest["provenance"]["renderer_revision"]
    with pytest.raises(ValueError, match="dataset provenance"):
        validate_manifest(manifest)


def test_manifest_rejects_reordered_classes(records):
    manifest, _ = records
    manifest["labels"]["visible"].reverse()
    with pytest.raises(ValueError, match="class contract"):
        validate_manifest(manifest)


@pytest.mark.parametrize("budget", [
    {"max_dimension": 177, "max_pixels": 100000},  # native dimension
    {"max_dimension": 180, "max_pixels": 100000},  # captured dimension
    {"max_dimension": 1000, "max_pixels": 178 * 178 - 1},  # native pixels
    {"max_dimension": 1000, "max_pixels": 33000},  # captured pixels
])
def test_manifest_image_budgets_apply_to_native_and_captured_canvases(records, budget):
    manifest, annotation = records
    manifest["generation_config"]["standalone_source_budget"] = budget
    class Snapshot:
        def to_dict(self):
            return manifest["generation_config"]
    manifest["config_sha256"] = config_fingerprint(Snapshot())
    annotation["config_sha256"] = manifest["config_sha256"]
    with pytest.raises(ValueError, match="exceeds image budget"):
        validate_annotation(annotation, manifest=manifest)


def test_mixed_integer_and_boolean_state_labels_are_rejected(records):
    _, annotation = records
    annotation["source"]["cell_states"][0][0] = True
    with pytest.raises(ValueError, match="cell_states"):
        validate_annotation(annotation)


def test_flag_on_mine_schema_roundtrip_and_flag_accounting(records, set_targets):
    manifest, annotation = records
    source, provenance = annotation['source'], annotation['provenance']
    source['status'] = 'lost'
    source['rendering'].update(style='windows7', renderer='windows7_hd', theme='blue')
    source['cell_states'][0][1] = 15
    source['opened_surfaces'][0][1] = True
    source['cell_states'][1][0] = 12
    source['opened_surfaces'][1][0] = True
    provenance['sampling']['games'][0]['gameplay_category'] = 'finished'
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        game = provenance[name]['windows'][0]['content']
        game['status'] = 'lost'
        game['appearance'].update(style='windows7', theme='blue')
    set_targets(annotation)
    restored = json.loads(json.dumps(annotation))
    validate_annotation(restored, manifest=manifest)
    assert restored['targets']['content'][0][1] == 14
    assert restored['targets']['surface'][0][1] == 1
    assert provenance['flag_count'] == 1
    source['cell_states'][0][1] = 10
    source['opened_surfaces'][0][1] = False
    set_targets(annotation)
    with pytest.raises(ValueError, match='must be annotated flag_on_mine'):
        validate_annotation(annotation, manifest=manifest)
