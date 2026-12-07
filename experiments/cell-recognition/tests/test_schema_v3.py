"""Saved schema 3 contracts, independent of synthetic rendering at read time."""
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



def test_schema3_roundtrip_and_progress_undershoot(record_v3):
    manifest, annotation = record_v3
    assert annotation['provenance']['generation_mode'] == 'balanced'
    assert annotation['provenance']['requested_scene']['windows'][0]['content']['generation_mode'] == 'balanced'
    assert config_fingerprint(validate_manifest(manifest)) == manifest['config_sha256']
    validate_annotation(annotation, manifest=manifest)
    assert annotation['provenance']['realized_progress'] < annotation['provenance']['requested_progress']
    assert 'native_annotations' not in annotation['provenance']
    assert annotation['source']['x_edges'][-1] == 187
    snapshot = deepcopy(manifest['generation_config'])
    snapshot.update(workers=2, progress=False, png_compression=9)
    assert config_fingerprint(_Snapshot(snapshot)) == manifest['config_sha256']


def test_annotation_uses_renderer_mode_and_validation_checks_request(record_v3):
    manifest, annotation = record_v3
    source = annotation['source']
    rendering = source['rendering']
    board = {key: deepcopy(source[key]) for key in (
        'board_id', 'game_state_id', 'status', 'rows', 'columns', 'x_edges', 'y_edges',
        'cell_states', 'opened_surfaces',
    )}
    board.update(renderer=rendering['renderer'], style=rendering['style'], theme=rendering['theme'],
                 style_parameters=deepcopy(rendering['style_parameters']), boxes={'grid': [0, 0, 187, 187]},
                 generation_mode='normal')
    provenance = deepcopy(annotation['provenance'])
    provenance['native_size'] = rendering['native_size']
    result = build_annotation(Image.new('RGB', (187, 187)), {'boards': [board]}, provenance,
                              split='train', sample_id='000000', config_sha256=manifest['config_sha256'], attempt=0)
    assert result['provenance']['generation_mode'] == 'normal'
    assert result['provenance']['requested_scene']['windows'][0]['content']['generation_mode'] == 'balanced'
    with pytest.raises(ValueError, match='game request disagrees'):
        validate_annotation(result, manifest=manifest)


@pytest.mark.parametrize('mutation', [
    lambda a: a['source']['x_edges'].__setitem__(1, 0),
    lambda a: a['source']['x_edges'].__setitem__(-1, 186),
    lambda a: a['provenance']['capture_transform'].__setitem__('resize_factor', .9),
    lambda a: a['provenance']['final_pitch'].__setitem__(0, 1),
    lambda a: a['provenance'].__setitem__('generation_mode', 'normal'),
    lambda a: a['provenance'].__setitem__('mine_count', 1),
    lambda a: a['targets']['surface'][0].__setitem__(0, 0),
    lambda a: a['provenance'].__setitem__('realized_progress', .5),
    lambda a: a['provenance']['fitted_scene']['windows'][0]['content'].__setitem__('seed', 99),
])
def test_reject_inconsistent_annotations(record_v3, mutation):
    manifest, annotation = record_v3
    mutation(annotation)
    with pytest.raises(ValueError):
        validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize('dimension', [170, 180])
def test_budget_and_fingerprint(record_v3, dimension):
    manifest, annotation = record_v3
    manifest['generation_config']['standalone_source_budget']['max_dimension'] = dimension
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    with pytest.raises(ValueError, match='budget'):
        validate_annotation(annotation, manifest=manifest)
    manifest['config_sha256'] = 'f' * 64
    with pytest.raises(ValueError, match='config_sha256'):
        validate_manifest(manifest)


@pytest.mark.parametrize('status,revealed,progress', [('active', 20, .1), ('won', 65, 1.), ('lost', 20, .1)])
def test_gameplay_visible_evidence_and_progress(record_v3, status, revealed, progress):
    manifest, annotation = record_v3
    states = [0] * revealed + [9] * (81 - revealed)
    if status == 'won':
        states = [0] * 65 + [10] * 16
    if status == 'lost':
        states[-1] = 12
    matrix = [states[i:i+9] for i in range(0, 81, 9)]
    opened = [[value <= 8 or value == 12 for value in row] for row in matrix]
    source, p = annotation['source'], annotation['provenance']
    source.update(status=status, cell_states=matrix, opened_surfaces=opened)
    encoded = encode_cell_targets(matrix, opened_surfaces=opened)
    annotation['targets'] = {name: getattr(encoded, name).tolist() for name in ('surface', 'content', 'surface_valid')}
    p.update(requested_progress=progress, realized_progress=revealed / 65,
             revealed_count=revealed, flag_count=16 if status == 'won' else 0, visible_question_marks=0)
    for name in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        p[name]['windows'][0]['content'].update(status=status, progress=progress)
    p['sampling']['games'][0]['gameplay_category'] = 'mid' if status == 'active' else 'finished'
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


def test_loader_and_reader_without_generation_package(record_v3, tmp_path):
    manifest, annotation = record_v3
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


@pytest.mark.parametrize('probability,native,resize_range,allowed', [
    (0, True, [1.04, 1.06], True), (0, False, [1.04, 1.06], False),
    (1, True, [1.04, 1.06], False), (1, False, [1.04, 1.06], True),
    (.5, True, [1.04, 1.06], True), (.5, False, [1.04, 1.06], True),
    (1, False, [.7, .8], False),
    (.5, False, [.7, .8], False),
])
def test_saved_capture_resize_branches(record_v3, probability, native, resize_range, allowed):
    manifest, annotation = record_v3
    capture_policy = manifest['generation_config']['sampling']['capture']
    if native:
        source = annotation['source']
        source['image_size'] = [178, 178]
        edges = [0., *(float(index * 20 - 1) for index in range(1, 9)), 178.]
        source['x_edges'] = edges.copy()
        source['y_edges'] = edges.copy()
        provenance = annotation['provenance']
        provenance['capture_transform']['resize_factor'] = 1.
        provenance['capture_transform']['actual_scale'] = [1., 1.]
        provenance['sampling']['capture']['resize_factor'] = 1.
        provenance['final_pitch'] = [20., 20.]

    # Check all other contracts with a policy that permits both fixture captures.
    capture_policy.update(resize_probability=.5, resize_range=[1.04, 1.06])
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    validate_annotation(annotation, manifest=manifest)

    capture_policy['resize_range'] = resize_range
    capture_policy['resize_probability'] = probability
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    if allowed:
        validate_annotation(annotation, manifest=manifest)
    else:
        with pytest.raises(ValueError, match='resize_factor'):
            validate_annotation(annotation, manifest=manifest)


@pytest.mark.parametrize("domain,field", [
    ("board", "board_dimension_distribution"), ("board", "use_standard_mine_counts"),
    ("board", "min_effective_cell_size"), ("gameplay", "generation_mode"),
    ("gameplay", "question_mark_probability"), ("gameplay", "question_mark_count_range"),
    ("capture", "resize_probability"),
])
def test_saved_generation_config_requires_current_policy_fields(record_v3, domain, field):
    manifest, _ = record_v3
    data = manifest["generation_config"]
    del data["sampling"][domain][field]
    with pytest.raises(ValueError, match=field):
        SavedGenerationConfig(data)


def test_saved_generation_config_accepts_explicit_current_options(record_v3):
    manifest, _ = record_v3
    data = manifest["generation_config"]
    policy = data["sampling"]
    policy["board"]["min_effective_cell_size"] = None
    policy["board"]["use_standard_mine_counts"] = False
    policy["board"].pop("cell_size_weights_by_longest_dimension")
    policy["gameplay"]["generation_mode"] = "balanced"
    policy["gameplay"]["question_mark_probability"] = 0
    policy["capture"]["resize_probability"] = 0
    before = deepcopy(data)
    restored = SavedGenerationConfig(data)
    assert restored.to_dict() == before == data


@pytest.mark.parametrize('probability', [True, -.1, 1.1, float('nan'), '0.5'])
def test_saved_capture_rejects_invalid_probability(record_v3, probability):
    manifest, _ = record_v3
    manifest['generation_config']['sampling']['capture']['resize_probability'] = probability
    with pytest.raises(ValueError, match='resize_probability'):
        SavedGenerationConfig(manifest['generation_config'])


def test_schema3_checks_conditional_cell_size_weights(record_v3):
    manifest, annotation = record_v3
    policy = manifest['generation_config']['sampling']['board']
    weights = policy['cell_size_weights_by_longest_dimension'][0]['weights']
    weights['small'] = 0
    weights['normal'] = 100
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    with pytest.raises(ValueError, match='sampled cell size outside policy'):
        validate_annotation(annotation, manifest=manifest)
    policy.pop('cell_size_weights_by_longest_dimension')
    manifest['config_sha256'] = config_fingerprint(_Snapshot(manifest['generation_config']))
    annotation['config_sha256'] = manifest['config_sha256']
    validate_annotation(annotation, manifest=manifest)


def test_schema3_rejects_invalid_conditional_policy(record_v3):
    manifest, _ = record_v3
    data = manifest['generation_config']
    data['sampling']['board']['cell_size_weights_by_longest_dimension'][1]['range'][0] = 21
    with pytest.raises(ValueError, match='conditional cell size range'):
        SavedGenerationConfig(data)
