"""Saved schema 5 contracts, independent of synthetic rendering at read time."""
from copy import deepcopy
import json
import subprocess
import sys

from PIL import Image
import pytest

from cell_recognition.dataset.loader import BoardDataset
from cell_recognition.dataset.schema import (
    config_fingerprint, validate_annotation, validate_manifest, SavedGenerationConfig, build_annotation,
)
from cell_recognition.labels import encode_cell_targets



def test_schema5_roundtrip_and_progress_undershoot(record_v5):
    manifest, annotation = record_v5
    assert annotation['provenance']['generation_mode'] == 'normal'
    assert annotation['provenance']['requested_scene']['windows'][0]['content']['generation_mode'] == 'normal'
    assert config_fingerprint(validate_manifest(manifest)) == manifest['config_sha256']
    validate_annotation(annotation, manifest=manifest)
    assert annotation['provenance']['realized_progress'] < annotation['provenance']['requested_progress']
    assert 'native_annotations' not in annotation['provenance']
    assert annotation['source']['x_edges'][-1] == 187
    snapshot = deepcopy(manifest['generation_config'])
    snapshot.update(workers=2, progress=False, png_compression=9)
    assert config_fingerprint(_Snapshot(snapshot)) == manifest['config_sha256']


def test_annotation_uses_renderer_mode_and_validation_checks_request(record_v5):
    manifest, annotation = record_v5
    source = annotation['source']
    rendering = source['rendering']
    board = {key: deepcopy(source[key]) for key in (
        'board_id', 'game_state_id', 'status', 'rows', 'columns', 'x_edges', 'y_edges',
        'cell_states', 'opened_surfaces', 'starting_markers',
    )}
    board.update(renderer=rendering['renderer'], style=rendering['style'], theme=rendering['theme'],
                 style_parameters=deepcopy(rendering['style_parameters']), boxes={'grid': [0, 0, 187, 187]},
                 generation_mode='random')
    provenance = deepcopy(annotation['provenance'])
    provenance['native_size'] = rendering['native_size']
    result = build_annotation(Image.new('RGB', (187, 187)), {'boards': [board]}, provenance,
                              split='train', sample_id='000000', config_sha256=manifest['config_sha256'], attempt=0)
    assert result['provenance']['generation_mode'] == 'random'
    assert result['provenance']['requested_scene']['windows'][0]['content']['generation_mode'] == 'normal'
    with pytest.raises(ValueError, match='game request disagrees|Random visual|random'):
        validate_annotation(result, manifest=manifest)


@pytest.mark.parametrize('mutation', [
    lambda a: a['source']['x_edges'].__setitem__(1, 0),
    lambda a: a['source']['x_edges'].__setitem__(-1, 186),
    lambda a: a['provenance']['capture_transform'].__setitem__('resize_factor', .9),
    lambda a: a['provenance']['final_pitch'].__setitem__(0, 1),
    lambda a: a['provenance'].__setitem__('generation_mode', 'balanced'),
    lambda a: a['provenance'].__setitem__('mine_count', 1),
    lambda a: a['targets']['surface'][0].__setitem__(0, 0),
    lambda a: a['provenance'].__setitem__('realized_progress', .5),
    lambda a: a['provenance']['fitted_scene']['windows'][0]['content'].__setitem__('seed', 99),
])
def test_reject_inconsistent_annotations(record_v5, mutation):
    manifest, annotation = record_v5
    mutation(annotation)
    with pytest.raises(ValueError):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize('dimension', [170, 180])
def test_budget_and_fingerprint(record_v5, dimension):
    manifest, annotation = record_v5
    manifest['generation_config']['standalone_source_budget']['max_dimension'] = dimension
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    with pytest.raises(ValueError, match='budget'):
        validate_annotation(annotation, manifest=manifest)
    manifest['config_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='config_sha256'):
        validate_manifest(manifest)


@pytest.mark.parametrize('status,revealed,progress', [('active', 20, .1), ('won', 71, 1.), ('lost', 20, .1)])
def test_gameplay_visible_evidence_and_progress(record_v5, status, revealed, progress):
    manifest, annotation = record_v5
    states = [0] * revealed + [9] * (81 - revealed)
    if status == 'won':
        states = [0] * 71 + [10] * 10
    if status == 'lost':
        states[-1] = 12
    matrix = [states[i:i+9] for i in range(0, 81, 9)]
    opened = [[value <= 8 or value == 12 for value in row] for row in matrix]
    source, p = annotation['source'], annotation['provenance']
    source.update(status=status, cell_states=matrix, opened_surfaces=opened)
    encoded = encode_cell_targets(matrix, opened_surfaces=opened)
    annotation['targets'] = {name: getattr(encoded, name).tolist() for name in ('surface', 'content', 'surface_valid')}
    p.update(requested_progress=progress, realized_progress=revealed / 71,
             revealed_count=revealed, flag_count=10 if status == 'won' else 0, visible_question_marks=0)
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[name]['windows'][0]['content'].update(status=status, progress=progress)
    p['sampling']['games'][0]['gameplay_category'] = 'early' if status == 'active' else 'finished'
    validate_annotation(annotation, manifest=manifest)
    if status == 'active':
        assert p['realized_progress'] > p['requested_progress']
    if status == 'lost':
        source['cell_states'][-1][-1] = 9
        with pytest.raises(ValueError):
            validate_annotation(annotation, manifest=manifest)


class _Snapshot:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


def test_loader_and_reader_without_generation_package(record_v5, tmp_path):
    manifest, annotation = record_v5
    (tmp_path / 'dataset.json').write_text(json.dumps(manifest))
    for split in ('train', 'val', 'test'):
        (tmp_path / split).mkdir()
    sample = tmp_path / 'train' / '000000'
    sample.mkdir()
    (sample / 'annotation.json').write_text(json.dumps(annotation))
    Image.new('RGB', (187, 187)).save(sample / 'image.png')
    board = BoardDataset(tmp_path, 'train')[0]
    assert board.extract().extraction.images.shape == (9, 9, 32, 32, 3)
    script = '''import builtins, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == "synthetic_scenes" or name.startswith("synthetic_scenes."):
        raise AssertionError("renderer package imported")
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from cell_recognition.dataset.loader import BoardDataset
assert BoardDataset(sys.argv[1], "train")[0].extract().extraction.valid.all()
'''
    subprocess.run([sys.executable, '-c', script, str(tmp_path)], check=True)


def test_read_earlier_v10_mode_weights_without_changing_fingerprint(record_v5):
    manifest, annotation = record_v5
    data = manifest["generation_config"]
    gameplay = data["sampling"]["gameplay"]
    gameplay["gameplay_mode_weights"] = data.pop("gameplay_mode_weights")
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    validate_annotation(annotation, manifest=manifest)
    assert validate_manifest(manifest).to_dict() == data
    data["gameplay_mode_weights"] = {"normal": 1}
    with pytest.raises(ValueError, match="gameplay_mode_weights"):
        SavedGenerationConfig(data)


def test_saved_target_pitch_policy(record_v5):
    manifest, _ = record_v5
    data = manifest["generation_config"]
    data["sampling"]["board"]["target_pitch"] = False
    with pytest.raises(ValueError, match="target pitch"):
        SavedGenerationConfig(data)


@pytest.mark.parametrize("domain,field", [
    ("board", "board_dimension_distribution"), ("board", "use_standard_mine_counts"),
    ("board", "min_effective_cell_size"), ("gameplay", "remote_flag_probability"),
    ("gameplay", "question_mark_probability"), ("gameplay", "question_mark_ratio_range"),
    ("capture", "resize_probability"),
])
def test_saved_generation_config_requires_current_policy_fields(record_v5, domain, field):
    manifest, _ = record_v5
    data = manifest["generation_config"]
    del data["sampling"][domain][field]
    with pytest.raises(ValueError, match=field):
        SavedGenerationConfig(data)


def test_saved_generation_config_accepts_explicit_current_options(record_v5):
    manifest, _ = record_v5
    data = manifest["generation_config"]
    policy = data["sampling"]
    policy["board"]["min_effective_cell_size"] = None
    policy["board"]["use_standard_mine_counts"] = False
    data["gameplay_mode_weights"] = {"normal": 1}
    policy["gameplay"]["question_mark_probability"] = 0
    policy["capture"]["resize_probability"] = 0
    before = deepcopy(data)
    restored = SavedGenerationConfig(data)
    assert restored.to_dict() == before == data


@pytest.mark.parametrize('probability', [True, -.1, 1.1, float('nan'), '0.5'])
def test_saved_capture_rejects_invalid_probability(record_v5, probability):
    manifest, _ = record_v5
    manifest['generation_config']['sampling']['capture']['resize_probability'] = probability
    with pytest.raises(ValueError, match='resize_probability'):
        SavedGenerationConfig(manifest['generation_config'])


def test_saved_policy_rejects_modified_resolution(record_v5):
    manifest, _ = record_v5
    data = manifest["generation_config"]
    data["sampling"]["board"]["min_native_cell_size"] = 64
    with pytest.raises(ValueError, match="target pitch"):
        SavedGenerationConfig(data)


def test_legibility_metadata_checked_without_rendering(record_v5):
    manifest, annotation = record_v5
    manifest['generation_config']['sampling']['legibility'].update(min_flag_size=[3, 5], min_mine_size=[5, 5])
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    provenance = annotation['provenance']
    provenance['sampling']['games'][0].update(min_flag_size=[3, 5], min_mine_size=[5, 5])
    scale = provenance['capture_transform']['actual_scale']
    for name in ('fitted_scene', 'resolved_scene'):
        provenance[name]['windows'][0]['content']['appearance'].update(min_flag_size=[3, 5], min_mine_size=[5, 5])
    params = annotation['source']['rendering']['style_parameters']
    params['symbol_legibility'] = {
        kind: dict(multiplier=1., sampled_scale=params.get(f'{kind}_scale', 1.),
                   effective_scale=params.get(f'{kind}_scale', 1.),
                   original_dimensions=[6., 6.], native_dimensions=[6., 6.], minimum_stage_dimensions=[6., 6.],
                   final_dimensions=[6.*s for s in scale],
                   minimum_dimensions=[3., 5.] if kind != 'mine' else [5., 5.],
                   minimum_met=True, within_safe_extent=True)
        for kind in ('font', 'flag', 'mine')}
    font = params['symbol_legibility']['font']
    del font['minimum_dimensions']
    font.update(minimum_glyph_height=5., sampled_scale=.72, effective_scale=.72)
    validate_annotation(annotation, manifest=manifest)
    for key, value in [('minimum_stage_dimensions', [5., 6.]), ('original_dimensions', [5., 6.]), ('minimum_met', False), ('effective_scale', 2.), ('final_dimensions', [1., 1.]), ('multiplier', .5)]:
        bad = deepcopy(annotation)
        bad['source']['rendering']['style_parameters']['symbol_legibility']['font'][key] = value
        with pytest.raises(ValueError):
            validate_annotation(bad, manifest=manifest)
    bad = deepcopy(annotation)
    del bad['source']['rendering']['style_parameters']['symbol_legibility']
    with pytest.raises(ValueError):
        validate_annotation(bad, manifest=manifest)


@pytest.mark.parametrize('probability', [0., .5, 1.])
def test_probability_activation_metadata(record_v5, probability):
    manifest, annotation = record_v5
    manifest['provenance']['generator_revision'] = 'cell-recognition-board-export-v10'
    manifest['generation_config']['sampling']['legibility'].update(
        probability=probability, glyph_requires_symbol_activation=False, min_flag_size=[3, 5], min_mine_size=[5, 5])
    _historical_legibility(annotation)
    annotation['provenance']['sampling']['games'][0].update(min_flag_size=[3, 5], min_mine_size=[5, 5])
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    sampled = annotation['provenance']['sampling']['games'][0]
    sampled['symbol_legibility_enabled'] = False
    if probability == 1.:
        with pytest.raises(ValueError, match='legibility'):
            validate_annotation(annotation, manifest=manifest)
    else:
        validate_annotation(annotation, manifest=manifest)
    sampled['symbol_legibility_enabled'] = True
    with pytest.raises(ValueError, match='legibility'):
        validate_annotation(annotation, manifest=manifest)


def test_active_request_won_realized_roundtrip_and_statistics(record_v5):
    from cell_recognition.dataset.generation_report import _metadata
    from cell_recognition.dataset.statistics import DatasetStatistics

    manifest, annotation = record_v5
    source, p = annotation['source'], annotation['provenance']
    cells = [0] * 71 + [10] * 10
    matrix = [cells[i:i+9] for i in range(0, 81, 9)]
    opened = [[value <= 8 for value in row] for row in matrix]
    source.update(status='won', cell_states=matrix, opened_surfaces=opened)
    encoded = encode_cell_targets(matrix, opened_surfaces=opened)
    annotation['targets'] = {name: getattr(encoded, name).tolist() for name in ('surface', 'content', 'surface_valid')}
    p.update(requested_progress=.8, realized_progress=1., revealed_count=71, flag_count=10, visible_question_marks=0)
    assert p['requested_scene']['windows'][0]['content']['status'] == 'active'
    assert p['sampling']['games'][0]['gameplay_category'] == 'late'
    restored = json.loads(json.dumps(annotation))
    validate_annotation(restored, manifest=manifest)
    stats = DatasetStatistics()
    stats.observe(_metadata(restored))
    result = stats.summary(extraction_requested=False)
    assert result['board_distributions']['gameplay_state'] == {'won': 1}
    assert result['cell_distributions']['gameplay_state'] == {'won': 81}
    restored['source']['status'] = 'lost'
    with pytest.raises(ValueError, match='game request disagrees|Random visual|random'):
        validate_annotation(restored, manifest=manifest)


def test_previous_export_remains_readable(record_v5):
    manifest, annotation = record_v5
    manifest["provenance"]["generator_revision"] = "cell-recognition-board-export-v7"
    data = manifest["generation_config"]
    data.update(native_probability=.5, pitch_distribution=[[16, 24, 1]])
    board = data["sampling"]["board"]
    _legacy_policy(data, annotation)
    del board["target_pitch"]
    board["cell_size_distribution"] = {"small": {"range": [8, 19], "weight": 1}}
    provenance = annotation["provenance"]
    provenance["sampling"]["games"][0]["board"]["cell_size_category"] = "small"
    provenance["pitch_sampling"]["path"] = "scaled"
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    validate_annotation(annotation, manifest=manifest)
    provenance["pitch_sampling"]["path"] = "native"
    with pytest.raises(ValueError, match="unit scale"):
        validate_annotation(annotation, manifest=manifest)

def _historical_legibility(annotation):
    provenance = annotation['provenance']
    sampled = provenance['sampling']['games'][0]
    del sampled['min_flag_size'], sampled['min_mine_size']
    sampled['symbol_legibility_enabled'] = False
    for name in ('fitted_scene', 'resolved_scene'):
        del provenance[name]['windows'][0]['content']['appearance']['legibility_capture_scale']
        del provenance[name]['windows'][0]['content']['appearance']['legibility_pitch_scale']
    font = annotation['source']['rendering']['style_parameters']['symbol_legibility']['font']
    del font['minimum_stage_dimensions']
    font['final_dimensions'] = font.pop('original_dimensions')


def _legacy_gameplay(data, annotation):
    _historical_legibility(annotation)
    data['sampling']['legibility'] = dict(probability=0., min_glyph_height=5., glyph_requires_symbol_activation=False)
    del data["gameplay_mode_weights"]
    policy = data["sampling"]["gameplay"]
    normal = {key: policy[key] for key in ("progress_category_weights", "progress_ranges",
              "finished_status_weights", "lost_progress_range", "elapsed_seconds_range",
              "question_mark_probability")}
    normal.update(generation_mode="normal", question_mark_count_range=[1, 3])
    data.update(normal_probability=.6, random_probability=0, normal_gameplay=normal,
                normal_mine_density_range=[.05, .25], normal_use_standard_mine_counts=True)
    data["sampling"]["gameplay"] = dict(normal, generation_mode="balanced")
    data["sampling"]["board"].update(use_standard_mine_counts=False, mine_density_range=[.1, .4])
    del annotation["source"]["starting_markers"]
    provenance = annotation["provenance"]
    provenance["generation_mode"] = "balanced"
    provenance["sampling"]["games"][0]["generation_mode"] = "balanced"
    for key in ("requested_scene", "fitted_scene", "resolved_scene"):
        content = provenance[key]["windows"][0]["content"]
        content["generation_mode"] = "balanced"
        del content["gameplay_options"]


def test_v9_balanced_export_remains_readable(record_v5):
    manifest, annotation = record_v5
    manifest["provenance"]["generator_revision"] = "cell-recognition-board-export-v9"
    data = manifest["generation_config"]
    _legacy_gameplay(data, annotation)
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    validate_annotation(annotation, manifest=manifest)
    assert annotation["provenance"]["generation_mode"] == "balanced"


def _legacy_policy(data, annotation):
    _legacy_gameplay(data, annotation)
    board = data["sampling"]["board"]
    for name in ("min_native_cell_size", "min_target_pitch", "native_cell_size_distribution", "target_pitch_distribution", "resolution_caps"):
        del board[name]
    data["sampling"]["legibility"] = {"probability": 0., "glyph_mode": "extended"}


def test_v9_original_native_minimum_remains_readable(record_v5):
    manifest, annotation = record_v5
    data = manifest["generation_config"]
    board = data["sampling"]["board"]
    board["min_native_size"] = board.pop("min_native_cell_size")
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    assert validate_manifest(manifest).to_dict() == data
    validate_annotation(annotation, manifest=manifest)
    board["min_native_cell_size"] = board["min_native_size"]
    with pytest.raises(ValueError, match="Conflicting native cell size"):
        SavedGenerationConfig(data)


def test_v8_snapshot_remains_readable(record_v5):
    manifest, annotation = record_v5
    manifest["provenance"]["generator_revision"] = "cell-recognition-board-export-v8"
    data = manifest["generation_config"]
    _legacy_policy(data, annotation)
    data["sampling"]["board"]["resolution"] = {
        "native_minimum": 10, "target_minimum": {"safe": 10, "extended": 8},
        "bands": [[8, 10], [10, 12], [12, 16], [16, 24], [24, 32], [32, 48], [48, 64]],
        "caps": [[19, 64], [39, 48], [69, 32], [100, 24]],
    }
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    validate_annotation(annotation, manifest=manifest)
    manifest["provenance"]["generator_revision"] = "cell-recognition-board-export-v9"
    with pytest.raises(ValueError, match="generator revision"):
        validate_manifest(manifest)


@pytest.mark.parametrize("field,band", [
    ("native_cell_size_distribution", [16, 24]),
    ("target_pitch_distribution", [16, 24]),
])
def test_saved_distributions_exclude_disabled_bands(record_v5, field, band):
    manifest, annotation = record_v5
    data = manifest["generation_config"]
    entries = data["sampling"]["board"][field]
    for entry in entries:
        if list(entry[0]) == band:
            entry[1] = 0
    manifest["config_sha256"] = annotation["config_sha256"] = config_fingerprint(_Snapshot(data))
    with pytest.raises(ValueError, match="outside"):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize("single", [False, True])
def test_historical_pillow_capture_metadata(record_v5, single):
    manifest, annotation = record_v5
    capture = manifest["generation_config"]["sampling"]["capture"]
    for field in ("upsampling_weights", "downsampling_weights"):
        capture[field] = {name.upper(): weight for name, weight in capture[field].items() if name != "mipmap"}
    if single:
        capture["resampling_weights"] = capture.pop("upsampling_weights")
        del capture["downsampling_weights"]
    provenance = annotation["provenance"]
    provenance["capture_transform"]["resampling"] = "LANCZOS"
    provenance["sampling"]["capture"]["resampling"] = "LANCZOS"
    digest = config_fingerprint(SavedGenerationConfig(manifest["generation_config"]))
    manifest["config_sha256"] = annotation["config_sha256"] = digest
    snapshot = deepcopy((manifest, annotation))
    validate_annotation(annotation, manifest=manifest)
    assert (manifest, annotation) == snapshot


def test_v11_native_diagnostics_remain_readable(record_v5):
    manifest, annotation = record_v5
    manifest['provenance']['generator_revision'] = 'cell-recognition-board-export-v11'
    font = annotation['source']['rendering']['style_parameters']['symbol_legibility']['font']
    del font['minimum_stage_dimensions']
    for name in ('fitted_scene', 'resolved_scene'):
        del annotation['provenance'][name]['windows'][0]['content']['appearance']['legibility_pitch_scale']
    validate_annotation(annotation, manifest=manifest)
    manifest['provenance']['generator_revision'] = 'cell-recognition-board-export-v12'
    with pytest.raises(ValueError, match='legibility pitch scale'):
        validate_annotation(annotation, manifest=manifest)
    for name in ('fitted_scene', 'resolved_scene'):
        appearance = annotation['provenance'][name]['windows'][0]['content']['appearance']
        appearance['legibility_pitch_scale'] = appearance['legibility_capture_scale']
    with pytest.raises(ValueError, match='minimum_stage_dimensions'):
        validate_annotation(annotation, manifest=manifest)
