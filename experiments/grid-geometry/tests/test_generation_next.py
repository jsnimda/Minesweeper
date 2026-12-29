"""Production generation orchestration and revision-10 contracts."""
from copy import deepcopy
from dataclasses import replace
import json

from PIL import Image
import pytest

from grid_geometry.dataset import generator
from grid_geometry.dataset.loader import PhaseDataset, inspect_dataset
from grid_geometry.dataset.sampling_config import GenerationConfig, GeometrySamplingConfig
from grid_geometry.sampling import ObservationPolicy
from synthetic_scenes.source_rejection import SourceRejected
from grid_geometry.dataset.targets import PhaseGeometry
from grid_geometry.dataset.validation import validate_saved_dataset, validate_training_dataset

REAL_WORKER = generator._generate_one


def fake_source(rng, *, split, config, objective, wallpaper_assets=None):
    assert objective in ('boundary', 'interior')
    identity = 'board-' + str(rng.getrandbits(64))
    board = {'board_id': identity, 'game_state_id': 'state', 'rows': 20, 'columns': 20,
             'style': 'classic', 'theme': 'default', 'status': 'new',
             'boxes': {'grid': (20., 20., 420., 420.)},
             'style_parameters': {'pitch': 20., 'pitch_x': 20., 'pitch_y': 20., 'gap': 0.}}
    game = {'rows': 20, 'columns': 20, 'mine_count': 10, 'status': 'new', 'appearance': {'cell_size': 20}}
    scene = {'windows': [{'type': 'minesweeper', 'content': game}]}
    provenance = {'scene_mode': 'game', 'native_annotations': {'boards': [board]}, 'board_ids': [identity],
                  'native_size': (440, 440), 'captured_size': (440, 440), 'capture_transform': {'actual_scale': (1, 1)},
                  'sampling': {'games': [{'gameplay_category': 'new'}]}, 'fitted_scene': scene,
                  'requested_scene': deepcopy(scene), 'resolved_scene': {},
                  'observation_downsampling_weights': config.policy.capture.downsampling_weights,
                  'capture_parameters': {'resampling': "bilinear"}}
    return Image.new('RGB', (440, 440)), {'boards': [board]}, provenance


def fake_worker(task, *, config, wallpaper_assets):
    # This module-level operation is importable in a spawned worker.
    old_source = generator.generate_source
    try:
        generator.generate_source = fake_source
        return REAL_WORKER(task, config=config, wallpaper_assets=wallpaper_assets)
    finally:
        generator.generate_source = old_source


def config(**kwargs):
    return GenerationConfig(sampling=GeometrySamplingConfig(observation=ObservationPolicy(negative_probability=0)), progress=False, **kwargs)


def test_config_round_trip_defensive_copy_and_rejects_obsolete_fields():
    sampling = GeometrySamplingConfig()
    original = config(train=1)
    copy = GenerationConfig.from_dict(json.loads(json.dumps(original.to_dict())))
    assert json.loads(json.dumps(copy.to_dict())) == json.loads(json.dumps(original.to_dict()))
    value = GenerationConfig(sampling=sampling)
    sampling.observation.source_mode_weights['interior']['game'] = 2
    assert value.sampling.observation.source_mode_weights['interior']['game'] == 30
    with pytest.raises(TypeError):
        GenerationConfig(pitch_bins=())


def test_export_determinism_split_isolation_and_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(generator, '_generate_one', fake_worker)
    roots = [tmp_path / 'one', tmp_path / 'two']
    for root, workers in zip(roots, (1, 2)):
        generator.generate_dataset(root, config(train=2, val=1, test=1, workers=workers))
    assert (roots[0] / 'manifest.jsonl').read_bytes() == (roots[1] / 'manifest.jsonl').read_bytes()
    assert all((roots[0] / p.relative_to(roots[1])).read_bytes() == p.read_bytes() for p in roots[1].rglob('*.png'))
    assert validate_saved_dataset(roots[0])['generator_revision'] == 11
    assert not any(inspect_dataset(roots[0])['board_identity_overlap'].values())
    validate_training_dataset(roots[0])
    sample = PhaseDataset(roots[0], 'train').load_sample(0)
    assert sample.occupancy_mask.any() and sample.phase_mask.any()
    assert sample.metadata['known_pixel_fraction'] > 0
    assert sample.metadata['grid_occupancy_fraction'] == pytest.approx((sample.targets[4] * sample.occupancy_mask).mean().item())
    one = json.loads((roots[0] / 'config.json').read_text())
    two = json.loads((roots[1] / 'config.json').read_text())
    assert one['config_sha256'] == two['config_sha256']
    one['sampling']['observation']['negative_probability'] = .4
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
    result = generator._generate_one(task, config=config(max_attempts=3))
    assert len(objectives) == 2 and objectives[0] == objectives[1]
    assert result['record']['observation_intent']['objective'] == objectives[0]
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
    import random
    from synthetic_scenes.generation import sample_attempt_seed

    (tmp_path / "val").mkdir()
    exclusion = tmp_path / "excluded.json"
    attempted = []
    selections = []
    original_select = generator.select_observation

    def select_once(rng, policy):
        intent = original_select(rng, policy)
        selections.append(deepcopy(intent))
        return intent

    def first_excluded(rng, **kwargs):
        _, annotations, provenance = fake_source(rng, **kwargs)
        attempted.append((provenance["board_ids"][0], kwargs["objective"]))
        # Leave room for exterior evidence and for boundary anchors to fall
        # strictly inside the configured position range at every pitch.
        for board in (annotations["boards"][0], provenance["native_annotations"]["boards"][0]):
            board["boxes"]["grid"] = (220.0, 220.0, 620.0, 620.0)
        provenance["native_size"] = (840, 840)
        provenance["captured_size"] = (840, 840)
        return Image.new("RGB", (840, 840)), annotations, provenance

    first = fake_source(
        random.Random(sample_attempt_seed(42, "val", 0, 0, "scene")),
        split="val",
        config=GeometrySamplingConfig(),
        objective="interior",
    )
    exclusion.write_text(json.dumps(first[2]["board_ids"]))
    monkeypatch.setattr(generator, "generate_source", first_excluded)
    monkeypatch.setattr(generator, "select_observation", select_once)
    task = {
        "root": str(tmp_path),
        "split": "val",
        "index": 0,
        "excluded_path": str(exclusion),
    }
    record = generator._generate_one(task, config=config(max_attempts=3))["record"]
    assert len(selections) == 1
    assert len(attempted) == 2
    assert attempted[0][0] == first[2]["board_ids"][0]
    assert attempted[1][0] != attempted[0][0]
    assert [objective for _, objective in attempted] == [selections[0]["objective"]] * 2
    assert record["board_id"] == attempted[1][0]
    assert record["board_id"] not in first[2]["board_ids"]
    assert record["observation_intent"] == selections[0]
    assert record["effective_pitch_x"] == pytest.approx(selections[0]["desired_pitch"])
    assert record["effective_pitch_y"] == pytest.approx(selections[0]["desired_pitch"])
    assert record["attempt"] == 1
    assert record["retries"] == {
        "identity_overlap": 1,
    }


def test_retry_limit_and_negative_objective_persistence(monkeypatch, tmp_path):
    (tmp_path / 'train').mkdir()
    exclusion = tmp_path / 'excluded.json'; exclusion.write_text('[]')
    task = {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(exclusion)}
    objectives = []
    def reject(rng, **kwargs):
        objectives.append(kwargs['objective'])
        raise SourceRejected('unusable')
    monkeypatch.setattr(generator, 'generate_source', reject)
    settings = GenerationConfig(sampling=GeometrySamplingConfig(observation=ObservationPolicy(negative_probability=1)), max_attempts=3)
    with pytest.raises(RuntimeError, match='after 3 attempts'):
        generator._generate_one(task, config=settings)
    assert len(objectives) == 3 and len(set(objectives)) == 1 and objectives[0] in ('negative', 'hard_negative')


@pytest.mark.parametrize('objective', ['negative', 'hard_negative'])
def test_negative_export_and_validation(monkeypatch, tmp_path, objective):
    def fake_negative_source(rng, *, split, config, objective, wallpaper_assets=None):
        app = {'type': 'sudoku', 'window_index': 0, 'seed': 1, 'captured_visible_bounds': (20, 20, 180, 180)} if objective == 'hard_negative' else None
        scene = {'windows': [], 'screen': {}, 'desktop': {}, 'wallpaper': {}, 'cleanliness': 'clean'}
        provenance = {'scene_mode': 'desktop', 'native_annotations': {'boards': []}, 'board_ids': [],
                      'native_size': (200, 200), 'captured_size': (200, 200), 'capture_transform': {'actual_scale': (1, 1)},
                      'sampling': {'games': []}, 'fitted_scene': scene, 'requested_scene': scene, 'resolved_scene': {},
                      'designated_application': app, 'capture_parameters': {'resampling': "bilinear"},
                      'observation_downsampling_weights': config.policy.capture.downsampling_weights}
        return Image.new('RGB', (200, 200)), {'boards': []}, provenance
    monkeypatch.setattr(generator, 'generate_source', fake_negative_source)
    monkeypatch.setattr(generator, 'select_observation', lambda rng, policy: {
        "objective": objective,
        "pitch_band": (16., 24.),
        "reference_pitch": 20.,
        "reference_cell_size": 20,
    })
    root = tmp_path / objective
    settings = GenerationConfig(train=1, val=1, test=1, progress=False,
                                sampling=GeometrySamplingConfig(observation=ObservationPolicy(negative_probability=1)))
    generator.generate_dataset(root, settings)
    validate_training_dataset(root)
    sample = PhaseDataset(root, 'train').load_sample(0)
    assert sample.metadata['objective'] == objective and not sample.occupancy_mask.all()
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
    monkeypatch.setattr(generator, 'export_png', export)
    task = {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(exclusion)}
    generator._generate_one(task, config=config(png_compression=4))
    assert calls == [('RGB', tmp_path / 'train' / '000000.png', {'encoder': 'pillow', 'compression': 4})]
    with Image.open(calls[0][1]) as image:
        assert image.mode == 'RGB'


def test_pitch_and_objective_are_preserved_when_observation_retries(monkeypatch, tmp_path):
    (tmp_path / "train").mkdir()
    exclusion = tmp_path / "excluded.json"
    exclusion.write_text("[]")
    task = {
        "root": str(tmp_path),
        "split": "train",
        "index": 0,
        "excluded_path": str(exclusion),
    }
    original = generator.preprocess_observation
    observed = []

    def fail_once(image, annotations, provenance, rng, selection, policy):
        observed.append(deepcopy(selection))
        if len(observed) == 1:
            raise SourceRejected("retry")
        return original(image, annotations, provenance, rng, selection, policy)

    monkeypatch.setattr(generator, "generate_source", fake_source)
    monkeypatch.setattr(generator, "preprocess_observation", fail_once)
    record = generator._generate_one(task, config=config(max_attempts=3))["record"]
    assert len(observed) == 2
    assert observed[0] == observed[1] == record["observation_intent"]
    assert record["attempt"] == 1


def test_standalone_generation_skips_wallpapers(monkeypatch):
    observation = ObservationPolicy(negative_probability=0, source_mode_weights={
        'boundary': {'game': 1}, 'interior': {'game': 1}, 'negative': {'desktop': 1}})
    settings = GenerationConfig(train=1, sampling=GeometrySamplingConfig(observation=observation))
    calls = []
    monkeypatch.setattr(generator, 'prepare_generation_assets', lambda **kwargs: calls.append(kwargs))
    generator._prepare_assets(settings)
    assert calls == [{'wallpapers': ()}]
