import json
from hashlib import sha256
from copy import deepcopy
from collections import Counter
import subprocess
import sys

from PIL import Image
import pytest

from grid_geometry.dataset.config_identity import GENERATOR_REVISION, config_fingerprint
from grid_geometry.dataset.sampling_config import GenerationConfig
from grid_geometry.dataset.source import effective_source_policy
from grid_geometry.dataset.validation import validate_dataset, validate_saved_dataset, validate_training_dataset


@pytest.fixture
def dataset(tmp_path, request):
    settings = GenerationConfig(train=1, val=1, test=1, seed=42).to_dict()
    sampling = GenerationConfig.from_dict(settings).sampling
    positive = effective_source_policy(sampling, "positive").to_dict()
    negative = effective_source_policy(sampling, "negative").to_dict()
    config = dict(
        **settings,
        experiment="grid-geometry",
        generator="phase-grid-v1",
        generator_revision=GENERATOR_REVISION,
        status="complete",
        input_size=[384, 384],
        representation_id="directional-phase-occupancy-boundary-v1",
        effective_positive_policy=positive,
        effective_negative_policy=negative,
    )
    legacy = getattr(request, "param", False)
    if legacy:
        for policy in (config["sampling"]["policy"], positive, negative):
            capture = policy["capture"]
            for field in ("upsampling_weights", "downsampling_weights"):
                capture[field] = {k.upper(): v for k, v in capture[field].items() if k != "mipmap"}
            if legacy == "single":
                capture["resampling_weights"] = capture.pop("upsampling_weights")
                del capture["downsampling_weights"]
    config = json.loads(json.dumps(config))
    config['config_sha256'] = config_fingerprint(config)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    records = []
    for split in ('train', 'val', 'test'):
        directory = tmp_path / split
        directory.mkdir()
        record = dict(known_box=[0, 0, 384, 384], known_pixel_fraction=1., split=split, sample_id='000000', board_id=None, board_dimensions=None, geometry=None,
                      objective='negative', category='negative', scene_mode='desktop', final_size=[384, 384],
                      attempt=0, attempt_seed=f'42:{split}:0:0:scene', selection_seed=f'42:{split}:0:0:selection',
                      retries={}, source={'scene_mode': 'desktop', 'native_size': [384, 384],
                                          'captured_size': [384, 384]},
                      preprocessing={"objective": "negative", "actual_scale": [1., 1.], "nominal_scale": 1.,
                                     "source_crop": [0, 0, 384, 384], "interpolation": "NEAREST" if legacy else "nearest"},
                      observation_intent={"objective": "negative", "pitch_band": [16., 24.],
                                          "reference_pitch": 20., "reference_cell_size": 20},
                      grid_occupancy_fraction=0., grid_coverage_fraction=None, phase_supervision_fraction=None)
        if split == 'train':
            geometry = {'origin_x': -20., 'origin_y': -20., 'pitch_x': 16., 'pitch_y': 16.,
                        'visible_box': [-20., -20., 404., 404.]}
            record.update(objective='interior', category='interior', board_id='board-a',
                          board_dimensions=[24, 24], geometry=geometry, effective_pitch_x=16.,
                          effective_pitch_y=16., grid_occupancy_fraction=1., grid_coverage_fraction=1.,
                          phase_supervision_fraction=1.)
            record["preprocessing"].update(
                objective="interior",
                anchor_side=None,
                captured_geometry=geometry,
                visible_periods=[24., 24.],
            )
            record["observation_intent"] = {
                "objective": "interior",
                "pitch_band": [16., 24.],
                "desired_pitch": 16.,
            }
            record['source']['native_board'] = {'board_id': 'board-a', 'rows': 24, 'columns': 24}
        elif split == 'val':
            record.update(objective='hard_negative', category='hard_negative')
            record['preprocessing']['objective'] = 'hard_negative'
            record['observation_intent']['objective'] = 'hard_negative'
            record["source"]["designated_application"] = {
                "type": "fixture",
                "captured_visible_bounds": [10, 10, 200, 200],
            }
            record["preprocessing"]["visible_application_overlap"] = [190, 190]
        records.append(record)
        Image.new('RGB', (384, 384)).save(directory / '000000.png')
        (directory / '000000.json').write_text(json.dumps(record))
    (tmp_path / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    write_statistics(tmp_path, records)
    return tmp_path



def write_statistics(root, records):
    splits = ('train', 'val', 'test')
    per_split = {split: [record for record in records if record['split'] == split] for split in splits}
    attempts = lambda count: {'attempted': count, 'accepted': count, 'rejected': 0}
    statistics = {
        'splits': {split: {'samples': len(items), 'objectives': dict(Counter(item['objective'] for item in items)),
                           'retries': {}} for split, items in per_split.items()},
        'accepted': {'splits': {split: {'totals': {'images': len(items)}} for split, items in per_split.items()},
                     'overall': {'totals': {'images': len(records)}}},
        'attempts': {'splits': {split: attempts(len(items)) for split, items in per_split.items()},
                     'overall': attempts(len(records))},
    }
    (root / 'statistics.json').write_text(json.dumps(statistics))

def write_records(root, records):
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))


@pytest.mark.parametrize("dataset", [False, True, "single"], indirect=True)
def test_valid_and_lightweight_validation(dataset):
    assert validate_saved_dataset(dataset)['status'] == 'complete'
    assert validate_training_dataset(dataset)['split_counts'] == {'train': 1, 'val': 1, 'test': 1}
    (dataset / 'train/000000.png').unlink()
    validate_saved_dataset(dataset)
    with pytest.raises(ValueError, match='unpaired'):
        validate_training_dataset(dataset)


def test_saved_reader_does_not_import_synthetic_scenes(dataset):
    script = """import builtins, sys
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name == 'synthetic_scenes' or name.startswith('synthetic_scenes.'):
        raise AssertionError('generation dependency imported')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from grid_geometry.dataset.validation import validate_dataset
assert validate_dataset(sys.argv[1])['split_counts']['train'] == 1
"""
    subprocess.run([sys.executable, '-c', script, str(dataset)], check=True)


@pytest.mark.parametrize('revision', [1, 2, 3, 4, 5, 6, 8, 9, 99])
def test_unsupported_revision_rejected(dataset, revision):
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config['generator_revision'] = revision
    config['config_sha256'] = config_fingerprint(config)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='generator_revision'):
        validate_saved_dataset(dataset)


def test_missing_generator_revision_is_rejected(dataset):
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    del config['generator_revision']
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='generator_revision'):
        validate_saved_dataset(dataset)


@pytest.mark.parametrize('digest', [None, '', '0' * 64, 123])
def test_missing_or_invalid_fingerprint_rejected(dataset, digest):
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    if digest is None: config.pop('config_sha256')
    else: config['config_sha256'] = digest
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='config_sha256'):
        validate_saved_dataset(dataset)


def test_current_fingerprint_matches_independent_reference(dataset):
    config = json.loads((dataset / 'config.json').read_text())
    excluded = {'config_sha256', 'dataset_name', 'workers', 'progress', 'png_compression', 'provenance', 'status'}
    expected = sha256(json.dumps({k: v for k, v in config.items() if k not in excluded},
                                 sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    assert config['config_sha256'] == expected == config_fingerprint(config)
    changed = dict(config, workers=3, progress=True, png_compression=9, dataset_name='other', status='other')
    assert config_fingerprint(changed) == expected
    changed = dict(config, seed=config['seed'] + 1)
    assert config_fingerprint(changed) != expected
    changed = dict(config, generator_revision=8)
    assert config_fingerprint(changed) != expected
    with pytest.raises(ValueError, match='Duplicate JSON key'):
        config_fingerprint({'sampling': {1: 'one', '1': 'duplicate'}})
    assert config_fingerprint({'sampling': {1: ('x', 'y')}}) == config_fingerprint({'sampling': {'1': ['x', 'y']}})


def test_effective_policy_mismatch_is_rejected(dataset):
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config['effective_negative_policy']['board']['board_count_weights'] = [[1, 1]]
    config['config_sha256'] = config_fingerprint(config)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='effective_negative_policy'):
        validate_saved_dataset(dataset)


@pytest.mark.parametrize('key,value', [('experiment', 'other'), ('generator', 'other'),
                                      ('generator_revision', 1), ('generator_revision', 8), ('generator_revision', True),
                                      ('status', 'generating')])
def test_saved_identity(dataset, key, value):
    path = dataset / 'config.json'
    config = json.loads(path.read_text())
    config[key] = value
    if key in ('experiment', 'generator'):
        config['config_sha256'] = config_fingerprint(config)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=key):
        validate_saved_dataset(dataset)


def test_required_files(dataset):
    (dataset / 'statistics.json').unlink()
    with pytest.raises(FileNotFoundError):
        validate_saved_dataset(dataset)


@pytest.mark.parametrize('damage,match', [('metadata', 'manifest metadata differs'),
                                         ('coverage', 'manifest and sample files differ'),
                                         ('statistics', 'accepted images'),
                                         ('target', 'known_box'),
                                         ('count', 'sample count'),
                                         ('input_size', 'input_size')])
def test_training_integrity(dataset, damage, match):
    manifest = dataset / 'manifest.jsonl'
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    if damage == 'metadata':
        records[0]['extra'] = 'different'
        write_records(dataset, records)
    elif damage == 'coverage':
        write_records(dataset, records[:-1])
    elif damage == 'statistics':
        path = dataset / 'statistics.json'
        statistics = json.loads(path.read_text())
        totals = statistics['accepted']['overall']['totals']
        assert totals['images'] == len(records)
        totals['images'] = len(records) + 1
        assert totals['images'] != len(records)
        path.write_text(json.dumps(statistics))
    elif damage == 'target':
        records[0]['known_box'] = [0, 0, 500, 384]
        (dataset / 'train/000000.json').write_text(json.dumps(records[0]))
        write_records(dataset, records)
    else:
        path = dataset / 'config.json'
        config = json.loads(path.read_text())
        config['train' if damage == 'count' else 'input_size'] = 2 if damage == 'count' else [32, 32]
        config['config_sha256'] = config_fingerprint(config)
        path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match=match):
        validate_training_dataset(dataset)



@pytest.mark.parametrize('split,path,value,message', [
    ('train', ('attempt_seed',), 'wrong', 'deterministic seed'),
    ('train', ('selection_seed',), 'wrong', 'deterministic seed'),
    ('train', ('retries',), {'rejected': 1}, 'retry counts'),
    ('train', ('source', 'native_size'), [0, 384], 'native_size'),
    ('train', ('preprocessing', 'actual_scale'), [0, 1], 'preprocessing scales'),
    ('train', ('preprocessing', 'nominal_scale'), 99, 'nominal preprocessing scale'),
    ('train', ('effective_pitch_x',), 17, 'effective pitches'),
    ('train', ('grid_occupancy_fraction',), .5, 'grid_occupancy_fraction'),
    ('train', ('phase_supervision_fraction',), .5, 'phase_supervision_fraction'),
    ('train', ('source', 'native_board', 'rows'), 99, 'board dimensions'),
    ('val', ('source', 'designated_application'), None, 'designated application'),
])
def test_current_record_provenance_and_supervision_are_checked(dataset, split, path, value, message):
    manifest = dataset / 'manifest.jsonl'
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    record = next(item for item in records if item['split'] == split)
    target = record
    for key in path[:-1]: target = target[key]
    target[path[-1]] = value
    (dataset / split / '000000.json').write_text(json.dumps(record))
    write_records(dataset, records)
    with pytest.raises(ValueError, match=message):
        validate_training_dataset(dataset)

def test_cross_split_board_isolation(dataset):
    records = [json.loads(line) for line in (dataset / 'manifest.jsonl').read_text().splitlines()]
    geometry = dict(origin_x=10, origin_y=10, pitch_x=16, pitch_y=16,
                    visible_box=[10, 10, 100, 100])
    for record in records[:2]:
        record.update(board_id='same-board', geometry=geometry)
        (dataset / record['split'] / '000000.json').write_text(json.dumps(record))
    write_records(dataset, records)
    with pytest.raises(ValueError, match='identity overlap'):
        validate_training_dataset(dataset)


def test_evaluation_only_integrity_and_training_readiness(dataset):
    from grid_geometry.dataset.validation import validate_dataset

    config_path = dataset / 'config.json'
    config = json.loads(config_path.read_text())
    for split in ('train', 'val'):
        config[split] = 0
        for path in (dataset / split).iterdir():
            path.unlink()
    config['config_sha256'] = config_fingerprint(config)
    config_path.write_text(json.dumps(config))
    records = [json.loads(line) for line in (dataset / 'manifest.jsonl').read_text().splitlines()]
    records = [r for r in records if r['split'] == 'test']
    write_records(dataset, records)
    write_statistics(dataset, records)
    assert validate_dataset(dataset)['split_counts'] == {'train': 0, 'val': 0, 'test': 1}
    with pytest.raises(ValueError, match='nonempty train, val and test'):
        validate_training_dataset(dataset)
    (dataset / 'val').rmdir()
    with pytest.raises(ValueError, match='missing required split'):
        validate_dataset(dataset)


def test_unexpectedly_empty_split_fails_integrity(dataset):
    from grid_geometry.dataset.validation import validate_dataset

    for path in (dataset / 'val').iterdir():
        path.unlink()
    with pytest.raises(ValueError, match='sample count'):
        validate_dataset(dataset)


def test_saved_policy_validation_respects_custom_distributions(dataset):
    path = dataset / "config.json"
    config = json.loads(path.read_text())
    for policy in (
        config["sampling"]["policy"],
        config["effective_positive_policy"],
        config["effective_negative_policy"],
    ):
        policy["game_ui"]["game_zoom_weights"] = [[1.25, 1]]
        policy["desktop"]["resolution_category_weights"] = {
            "full_hd": 1,
        }
    config["config_sha256"] = config_fingerprint(config)
    path.write_text(json.dumps(config))
    validated = validate_saved_dataset(dataset)
    assert validated["effective_negative_policy"]["game_ui"]["game_zoom_weights"] == [[1.25, 1]]


def test_saved_policy_validation_rejects_independent_resize(dataset):
    path = dataset / "config.json"
    config = json.loads(path.read_text())
    for policy in (
        config["sampling"]["policy"],
        config["effective_positive_policy"],
        config["effective_negative_policy"],
    ):
        policy["capture"]["resize_probability"] = 0.5
    config["config_sha256"] = config_fingerprint(config)
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="resize_probability"):
        validate_saved_dataset(dataset)


def test_ordinary_validation_does_not_construct_dense_samples(dataset, monkeypatch):
    from grid_geometry.dataset import loader, targets

    def forbidden(*args, **kwargs):
        raise AssertionError("ordinary validation constructed dense data")

    monkeypatch.setattr(loader.PhaseDataset, "__init__", forbidden)
    monkeypatch.setattr(loader.PhaseDataset, "load_sample", forbidden)
    monkeypatch.setattr(targets, "phase_targets", forbidden)
    monkeypatch.setattr(targets, "known_mask_from_metadata", forbidden)
    assert validate_dataset(dataset) == {
        "split_counts": {"train": 1, "val": 1, "test": 1},
        "unique_board_ids": {"train": 1, "val": 0, "test": 0},
        "board_identity_overlap": {"train:val": 0, "train:test": 0, "val:test": 0},
    }


@pytest.mark.parametrize("format,size", [("JPEG", (384, 384)), ("PNG", (10, 10))])
def test_validation_rejects_image_header_mismatch(dataset, format, size):
    Image.new("RGB", size).save(dataset / "train/000000.png", format=format)
    with pytest.raises(ValueError, match="format or dimensions"):
        validate_dataset(dataset)


def test_validation_rejects_duplicate_manifest_identity(dataset):
    manifest = dataset / "manifest.jsonl"
    lines = manifest.read_text().splitlines()
    manifest.write_text("\n".join(lines + [lines[0]]) + "\n")
    with pytest.raises(ValueError, match="duplicate identity"):
        validate_dataset(dataset)


@pytest.mark.parametrize("change", [
    {"known_box": [0, 0, 0, 384]},
    {"known_pixel_fraction": 0.5},
    {"known_mask": []},
])
def test_validation_rejects_invalid_known_metadata(dataset, change):
    manifest = dataset / "manifest.jsonl"
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    records[0].update(change)
    (dataset / "train/000000.json").write_text(json.dumps(records[0]))
    write_records(dataset, records)
    with pytest.raises(ValueError, match="known_"):
        validate_dataset(dataset)
