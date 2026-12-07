"""Production generation orchestration and revision-four contracts."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

from PIL import Image
import pytest

from grid_geometry.dataset import generator
from grid_geometry.dataset.loader import PhaseDataset, inspect_dataset
from grid_geometry.dataset.sampling_config import GenerationConfig, GeometrySamplingConfig
from synthetic_scenes.source_rejection import SourceRejected
from grid_geometry.dataset.targets import PhaseGeometry
from grid_geometry.dataset.validation import validate_saved_dataset, validate_training_dataset

REAL_WORKER = generator._generate_one


def fake_source(rng, *, split, config, objective):
    assert objective == 'positive'
    identity = 'board-' + str(rng.getrandbits(64))
    board = {'board_id': identity, 'game_state_id': 'state', 'rows': 8, 'columns': 8,
             'style': 'classic', 'theme': 'default', 'status': 'new',
             'boxes': {'grid': (20., 20., 180., 180.)},
             'style_parameters': {'pitch': 20., 'pitch_x': 20., 'pitch_y': 20., 'gap': 0.}}
    game = {'rows': 8, 'columns': 8, 'mine_count': 10, 'status': 'new', 'appearance': {'cell_size': 20}}
    scene = {'windows': [{'type': 'minesweeper', 'content': game}]}
    provenance = {'scene_mode': 'game', 'native_annotations': {'boards': [board]}, 'board_ids': [identity],
                  'native_size': (200, 200), 'captured_size': (200, 200), 'capture_transform': {'actual_scale': (1, 1)},
                  'sampling': {'games': [{'gameplay_category': 'new'}]}, 'fitted_scene': scene,
                  'requested_scene': deepcopy(scene), 'resolved_scene': {}}
    return Image.new('RGB', (200, 200)), {'boards': [board]}, provenance


def fake_positive(image, annotations, provenance, rng):
    geometry = PhaseGeometry(20., 20., 20., 20., (20., 20., 180., 180.))
    metadata = {'objective': 'positive', 'nominal_scale': 1., 'actual_scale': (1., 1.),
                'requested_crop': (0, 0, 200, 200), 'selected_tile_box': (0, 0, 200, 200),
                'visible_periods': (8., 8.), 'truncated_sides': dict.fromkeys(('left', 'top', 'right', 'bottom'), False)}
    return Image.new('RGB', (384, 384)), geometry, metadata


def fake_worker(task, *, config):
    # This module-level operation is importable in a spawned worker.
    old_source, old_positive = generator.generate_source, generator.preprocess_positive
    try:
        generator.generate_source = fake_source
        generator.preprocess_positive = fake_positive
        return REAL_WORKER(task, config=config)
    finally:
        generator.generate_source, generator.preprocess_positive = old_source, old_positive


def config(**kwargs):
    return GenerationConfig(sampling=GeometrySamplingConfig(negative_fraction=0), progress=False, **kwargs)


def test_config_round_trip_defensive_copy_and_rejects_obsolete_fields():
    sampling = GeometrySamplingConfig(scene_mode={'game': 1})
    original = config(train=1)
    copy = GenerationConfig.from_dict(json.loads(json.dumps(original.to_dict())))
    assert json.loads(json.dumps(copy.to_dict())) == json.loads(json.dumps(original.to_dict()))
    value = GenerationConfig(sampling=sampling)
    sampling.scene_mode['game'] = 2
    assert value.sampling.scene_mode['game'] == 1
    with pytest.raises(TypeError):
        GenerationConfig(pitch_bins=())


@pytest.mark.parametrize('mode', ['smooth', 'pixel_coverage'])
def test_export_determinism_split_isolation_and_targets(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(generator, '_generate_one', fake_worker)
    roots = [tmp_path / 'one', tmp_path / 'two']
    for root, workers in zip(roots, (1, 2)):
        generator.generate_dataset(root, config(train=2, val=1, test=1, workers=workers,
                                                occupancy_target_mode=mode))
    assert (roots[0] / 'manifest.jsonl').read_bytes() == (roots[1] / 'manifest.jsonl').read_bytes()
    assert all((roots[0] / p.relative_to(roots[1])).read_bytes() == p.read_bytes() for p in roots[1].rglob('*.png'))
    assert validate_saved_dataset(roots[0])['generator_revision'] == 7
    assert not any(inspect_dataset(roots[0])['board_identity_overlap'].values())
    validate_training_dataset(roots[0])
    sample = PhaseDataset(roots[0], 'train').load_sample(0)
    assert sample.occupancy_mask.all() and sample.phase_mask.any()
    assert 'known_box' not in sample.metadata
    assert sample.metadata['grid_occupancy_fraction'] == pytest.approx(sample.targets[4].mean().item())
    one = json.loads((roots[0] / 'config.json').read_text())
    two = json.loads((roots[1] / 'config.json').read_text())
    assert one['config_sha256'] == two['config_sha256']
    one['sampling']['negative_fraction'] = .4
    (roots[0] / 'config.json').write_text(json.dumps(one))
    with pytest.raises(ValueError, match='config_sha256'):
        validate_saved_dataset(roots[0])


def test_objective_is_fixed_across_retry_and_unexpected_errors_escape(monkeypatch, tmp_path):
    (tmp_path / 'train').mkdir()
    exclusion = tmp_path / 'excluded.json'; exclusion.write_text('[]')
    task = {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(exclusion)}
    objectives = []
    def fail_once(rng, **kwargs):
        objectives.append(kwargs['objective'])
        if len(objectives) == 1:
            raise SourceRejected('retry')
        return fake_source(rng, **kwargs)
    monkeypatch.setattr(generator, 'generate_source', fail_once)
    monkeypatch.setattr(generator, 'preprocess_positive', fake_positive)
    result = generator._generate_one(task, config=config(max_attempts=3))
    assert objectives == ['positive', 'positive']
    assert result['record']['attempt'] == 1 and result['record']['retries'] == {'observation': 1}
    monkeypatch.setattr(generator, 'generate_source', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('bug')))
    with pytest.raises(ValueError, match='bug'):
        generator._generate_one(task, config=config(max_attempts=3))


def test_failure_keeps_incomplete_marker(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise RuntimeError('worker failed')
    monkeypatch.setattr(generator, '_generate_one', fail)
    root = tmp_path / 'failed'
    with pytest.raises(RuntimeError, match='worker failed'):
        generator.generate_dataset(root, config(train=1, val=0, test=0))
    assert (root / '_INCOMPLETE').exists()
    assert json.loads((root / 'config.json').read_text())['status'] == 'incomplete'


def test_cross_split_identity_rejection_resamples(monkeypatch, tmp_path):
    (tmp_path / 'val').mkdir()
    exclusion = tmp_path / 'excluded.json'
    attempted = []
    def first_excluded(rng, **kwargs):
        result = fake_source(rng, **kwargs)
        attempted.append(result[2]['board_ids'][0])
        return result
    import random
    from synthetic_scenes.generation import sample_attempt_seed
    first = fake_source(random.Random(sample_attempt_seed(42, 'val', 0, 0, 'scene')),
                        split='val', config=None, objective='positive')
    exclusion.write_text(json.dumps(first[2]['board_ids']))
    monkeypatch.setattr(generator, 'generate_source', first_excluded)
    monkeypatch.setattr(generator, 'preprocess_positive', fake_positive)
    task = {'root': str(tmp_path), 'split': 'val', 'index': 0, 'excluded_path': str(exclusion)}
    record = generator._generate_one(task, config=config(max_attempts=3))['record']
    assert len(attempted) == 2 and record['board_id'] == attempted[1]
    assert record['retries'] == {'identity_overlap': 1}


def test_retry_limit_and_negative_objective_persistence(monkeypatch, tmp_path):
    (tmp_path / 'train').mkdir()
    exclusion = tmp_path / 'excluded.json'; exclusion.write_text('[]')
    task = {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(exclusion)}
    objectives = []
    def reject(rng, **kwargs):
        objectives.append(kwargs['objective'])
        raise SourceRejected('unusable')
    monkeypatch.setattr(generator, 'generate_source', reject)
    settings = GenerationConfig(sampling=GeometrySamplingConfig(negative_fraction=1), max_attempts=3)
    with pytest.raises(RuntimeError, match='after 3 attempts'):
        generator._generate_one(task, config=settings)
    assert len(objectives) == 3 and len(set(objectives)) == 1 and objectives[0] in ('negative', 'hard_negative')


def test_large_soft_transition_cannot_supervise_black_padding():
    _, geometry, metadata = fake_positive(None, None, None, None)
    generator._reject_padding_occupancy((200, 200), geometry, metadata, .25, 'smooth')
    with pytest.raises(SourceRejected, match='artificial padding'):
        generator._reject_padding_occupancy((200, 200), geometry, metadata, 4., 'smooth')
    generator._reject_padding_occupancy((200, 200), geometry, metadata, 4., 'pixel_coverage')


@pytest.mark.parametrize('objective', ['negative', 'hard_negative'])
def test_negative_export_and_validation(monkeypatch, tmp_path, objective):
    def fake_negative_source(rng, *, split, config, objective):
        app = {'type': 'sudoku', 'window_index': 0, 'seed': 1} if objective == 'hard_negative' else None
        scene = {'windows': [], 'screen': {}, 'desktop': {}, 'wallpaper': {}, 'cleanliness': 'clean'}
        provenance = {'scene_mode': 'desktop', 'native_annotations': {'boards': []}, 'board_ids': [],
                      'native_size': (200, 200), 'captured_size': (200, 200), 'capture_transform': {'actual_scale': (1, 1)},
                      'sampling': {'games': []}, 'fitted_scene': scene, 'requested_scene': scene, 'resolved_scene': {},
                      'designated_application': app}
        return Image.new('RGB', (200, 200)), {'boards': []}, provenance
    def fake_negative(image, annotations, provenance, rng):
        return Image.new('RGB', (384, 384)), None, {'objective': objective, 'nominal_scale': 1., 'actual_scale': (1., 1.)}
    monkeypatch.setattr(generator, 'generate_source', fake_negative_source)
    monkeypatch.setattr(generator, 'preprocess_negative', fake_negative)
    monkeypatch.setattr(generator, 'choose_negative_objective', lambda rng: objective)
    root = tmp_path / objective
    settings = GenerationConfig(train=1, val=1, test=1, progress=False,
                                sampling=GeometrySamplingConfig(negative_fraction=1))
    generator.generate_dataset(root, settings)
    validate_training_dataset(root)
    sample = PhaseDataset(root, 'train').load_sample(0)
    assert sample.metadata['objective'] == objective and sample.occupancy_mask.all()
    assert not sample.targets.any() and not sample.phase_mask.any()


def test_evaluation_only_generation_preserves_empty_split_statistics(monkeypatch, tmp_path):
    from grid_geometry.dataset.validation import validate_dataset

    monkeypatch.setattr(generator, '_generate_one', fake_worker)
    root = tmp_path / 'evaluation_only'
    settings = config(train=0, val=0, test=1, seed=44)
    result = generator.generate_dataset(root, settings)
    assert all((root / split).is_dir() for split in ('train', 'val', 'test'))
    assert result['splits']['train']['samples'] == result['splits']['val']['samples'] == 0
    assert result['splits']['test']['samples'] == 1
    for split in ('train', 'val'):
        assert result['attempts']['splits'][split]['attempted'] == 0
        assert result['attempts']['splits'][split]['acceptance_rate'] is None
        assert result['accepted']['splits'][split]['totals']['images'] == 0
    assert validate_dataset(root)['split_counts'] == {'train': 0, 'val': 0, 'test': 1}
    with pytest.raises(ValueError, match='nonempty train, val and test'):
        validate_training_dataset(root)
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root, settings)


def test_notebook_evaluation_only_preset_and_saved_preview_seed():
    import ast
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'notebooks' / '03_dataset_v2.ipynb').read_text())
    cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    tree = ast.parse(next(cell for cell in cells if 'PRESETS = {' in cell))
    presets = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and len(node.targets) == 1
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'PRESETS')
    assert presets['evaluation_only'] == {'train': 0, 'val': 0, 'test': 1000, 'seed': 44}
    assert presets['smoke']['seed'] == 42
    assert presets['development']['seed'] == 43
    assert any('random.Random(metadata["seed"])' in cell for cell in cells)
    assert any('validate_dataset(destination)' in cell for cell in cells)


def test_worker_uses_shared_rgb_png_export(monkeypatch, tmp_path):
    (tmp_path / 'train').mkdir()
    exclusion = tmp_path / 'excluded.json'
    exclusion.write_text('[]')
    calls = []
    original = generator.export_png
    def export(image, path, **kwargs):
        calls.append((image.mode, path, kwargs))
        return original(image, path, **kwargs)
    monkeypatch.setattr(generator, 'generate_source', fake_source)
    monkeypatch.setattr(generator, 'preprocess_positive', fake_positive)
    monkeypatch.setattr(generator, 'export_png', export)
    task = {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(exclusion)}
    generator._generate_one(task, config=config(png_compression=4))
    assert calls == [('RGB', tmp_path / 'train' / '000000.png', {'encoder': 'pillow', 'compression': 4})]
    with Image.open(calls[0][1]) as image:
        assert image.mode == 'RGB'
