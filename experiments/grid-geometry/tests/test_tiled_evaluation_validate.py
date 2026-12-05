"""Integrity checks against tiny generated test fixtures, without inference."""
import json
import hashlib

from PIL import Image
import pytest

from grid_geometry.dataset import tiled_evaluation_validate as validator


def fixture(root, monkeypatch, category='small_complete'):
    root.mkdir()
    Image.new('RGB', (80, 60)).save(root/'image.png')
    identity = f'tiled-eval-v2:smoke:42:{category}:0'
    digest = hashlib.sha256(identity.encode()).hexdigest()
    sample_id = f'smoke-{category}-0000-{digest[:16]}'
    planned = {'sample_id': sample_id, 'category': category, 'category_index': 0, 'split': 'smoke',
               'scene_identity': identity, 'planning_seed_sha256': digest,
               'crop_intent': {'margin_pitches': 10., 'clipping': 'one_side' if category == 'partial' else None}}
    entry = {'sample_id': sample_id, 'split': 'val', 'category': category, 'image': 'image.png',
             'image_size': [80, 60], 'known_box': [0, 0, 80, 60], 'crop_box': [0, 0, 80, 60],
             'complete': True, 'geometry': {'origin_x': 10., 'origin_y': 10., 'pitch_x': 10.,
             'pitch_y': 10., 'visible_box': [10., 10., 50., 40.]},
             'board_dimensions': [3, 4], 'board_id': 'board-1'}
    counts = {name: int(name == category) for name in validator.CATEGORIES}
    metadata = {'version': 1, 'planner_config': {'split': 'smoke', 'seed': 42, 'counts': counts},
                'planning_split': 'smoke', 'evaluator_split': 'val',
                'samples': [{'sample_id': sample_id, 'plan': planned, 'board_id': 'board-1'}]}
    def write():
        (root/'manifest.json').write_text(json.dumps({'samples': [entry]}))
        (root/'generation.json').write_text(json.dumps(metadata))
    write()
    return entry, metadata, write


def test_valid_margins_and_serialization(tmp_path, monkeypatch):
    root = tmp_path/'data'; fixture(root, monkeypatch)
    result = validator.validate(root, tile=32, overlap=8)
    assert result['status'] == 'valid' and result['multi_tile'] == 1
    margins = result['samples'][0]['exterior_margins']
    assert margins['left'] == {'pixels': 10., 'cells': 1.}
    assert margins['right'] == {'pixels': 30., 'cells': 3.}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('change', ['missing', 'dimensions', 'geometry', 'complete', 'crop', 'category', 'large'])
def test_invalid_data(tmp_path, monkeypatch, change):
    root = tmp_path/'data'; e, meta, write = fixture(root, monkeypatch)
    if change == 'missing': (root/'image.png').unlink()
    elif change == 'dimensions': e['image_size'] = [1, 1]
    elif change == 'geometry': e['geometry']['pitch_x'] = 12.
    elif change == 'complete': e['complete'] = False
    elif change == 'crop': e['crop_box'] = [90, 0, 100, 40]
    elif change == 'category': e['category'] = 'negative'
    elif change == 'large':
        e['category'] = 'large_complete'; meta['samples'][0]['plan']['category'] = 'large_complete'
    write()
    result = validator.validate(root, tile=384, overlap=96)
    assert result['errors'] and result['status'] == 'invalid'


def test_identity_sources_and_empty_warning(tmp_path, monkeypatch):
    root = tmp_path/'data'; fixture(root, monkeypatch)
    source = tmp_path/'ids.json'; source.write_text(json.dumps(['board-1']))
    empty = tmp_path/'empty.json'; empty.write_text('[]')
    result = validator.validate(root, identity_sources=[source, empty])
    assert result['identity_sources'][0]['sample_ids'] == [json.loads((root/'manifest.json').read_text())['samples'][0]['sample_id']]
    assert result['identity_sources'][0]['overlap'] == 1
    assert result['identity_sources'][1]['identities'] == 0
    assert result['errors'] and any('no usable' in x for x in result['warnings'])


def test_partial_excluded_sides_and_single_tile(tmp_path, monkeypatch):
    root = tmp_path/'data'; e, meta, write = fixture(root, monkeypatch, 'partial')
    e['complete'] = False
    e['crop_box'] = [20, 0, 80, 60]
    write()
    result = validator.validate(root)
    assert result['status'] == 'valid' and result['single_tile'] == 1
    assert result['samples'][0]['excluded_sides'] == ['left']


def test_duplicate_sample_identity_rejected(tmp_path, monkeypatch):
    root = tmp_path/'data'; e, _, _ = fixture(root, monkeypatch)
    (root/'manifest.json').write_text(json.dumps({'samples': [e, e]}))
    result = validator.validate(root)
    assert any('duplicate sample' in error for error in result['errors'])


def test_version_two_validation_uses_saved_plan_without_sampling(tmp_path, monkeypatch):
    root = tmp_path/'data'; e, metadata, write = fixture(root, monkeypatch)
    e.pop('known_box')
    e['board_dimensions'] = [5, 5]
    e['geometry']['visible_box'] = [10., 10., 60., 60.]
    metadata.update(version=2, excluded_board_ids=['excluded-board'], sampling_policy={'board': {}})
    planned = metadata['samples'][0]['plan']
    planned['crop_intent'] = {'margin_pitches': 1., 'clipping': None}
    planned['font_split'] = 'val'
    e['crop_box'] = [0, 0, 70, 60]
    planned['scene'] = {'mode': 'game', 'windows': [{'type': 'minesweeper', 'content': {
        'rows': 5, 'columns': 5, 'appearance': {'cell_size': 20, 'zoom': 1.}}}]}
    planned['evaluation_overrides'] = {'rows': 5, 'columns': 5, 'cell_size': 20}
    write()
    import synthetic_scenes.sampling_next.scene as scene
    monkeypatch.setattr(scene, 'sample_game_content', lambda *args, **kwargs: pytest.fail('sampling during validation'))
    assert validator.validate(root)['status'] == 'valid'
    metadata['excluded_board_ids'] = ['board-1']; write()
    assert any('overlaps saved exclusions' in e for e in validator.validate(root)['errors'])


def test_historical_known_box_remains_effective(tmp_path, monkeypatch):
    root = tmp_path/'data'; e, _, write = fixture(root, monkeypatch)
    e['known_box'] = [5, 0, 75, 60]
    write()
    report = validator.validate(root, tile=32, overlap=8)
    assert report['status'] == 'valid'
    assert report['samples'][0]['crop'] == (5, 0, 75, 60)
