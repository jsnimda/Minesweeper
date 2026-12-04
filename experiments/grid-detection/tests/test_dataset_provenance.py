"""Dataset identity and passive run-level provenance."""
from copy import deepcopy
import json
import random

import pytest
from grid_detection.dataset import generator


@pytest.mark.parametrize('workers', [0, -1, True, False, 1.0, '2'])
def test_invalid_workers_do_not_create_destination(tmp_path, workers):
    destination = tmp_path / 'dataset'
    with pytest.raises(ValueError, match='workers'):
        generator.generate_dataset(destination, train=0, val=0, workers=workers, progress=False)
    assert not destination.exists()


def test_snapshot_and_completion(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: calls.append(args) or {'source': {'commit': 'test'}})
    monkeypatch.setitem(generator.SAMPLING_CONFIG, 'display_scale', {1.: 1})
    before = deepcopy(generator.SAMPLING_CONFIG)
    before_rng = random.getstate()
    def splits(*args, **kwargs):
        config = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
        assert config['status'] == 'incomplete'
        assert kwargs['workers'] == config['workers']
        assert config['provenance']['source']['commit'] == 'test'
        return {}
    monkeypatch.setattr(generator, 'run_splits', splits)
    generator.generate_dataset(tmp_path / 'dataset', train=0, val=0, workers=3, progress=False)
    result = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
    assert result['experiment'] == 'grid-detection' and result['dataset_name'] == 'dataset'
    assert result['generator_revision'] == 8 and result['status'] == 'complete'
    assert result['workers'] == 3
    performance = json.loads((tmp_path / 'dataset' / 'statistics.json').read_text())['performance']
    assert performance['accepted_image_count'] == 0
    assert performance['asset_preparation_seconds'] >= 0
    assert performance['overall_generation_seconds'] >= performance['sample_generation_export_seconds']
    assert performance['sample_generation_images_per_second'] == 0
    assert result['sampling_scope']['display_scale'] == {'1.0': 1}
    assert result['source_policy']['display_scale_policy'] == 'global'
    assert result['source_policy']['capture_augmentation']['resize_range'] == [.65, 1.25]
    assert result['provenance']['source']['commit'] == 'test' and len(calls) == 1
    assert generator.SAMPLING_CONFIG == before and random.getstate() == before_rng


def test_conditional_policy_and_procedural_only(monkeypatch, tmp_path):
    monkeypatch.setitem(generator.SAMPLING_CONFIG, 'wallpaper_type', {'procedural': 1})
    monkeypatch.setattr(generator, 'get_wallpapers', lambda *args: pytest.fail('external assets requested'))
    monkeypatch.setattr(generator, 'prepare_fonts', lambda *args, **kwargs: {'supported_bold': {}})
    monkeypatch.setattr(generator, 'run_splits', lambda *args, **kwargs: {})
    generator.generate_dataset(tmp_path / 'procedural', train=1, val=0, progress=False)
    result = json.loads((tmp_path / 'procedural' / 'config.json').read_text())
    assert result['source_policy']['display_scale_policy'] == 'conditional_by_resolution'
    assert result['provenance']['wallpaper_assets']['status'] == 'not_applicable'


def test_failure_leaves_incomplete_config(monkeypatch, tmp_path):
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {'source': {'commit': 'test'}})
    monkeypatch.setattr(generator, 'run_splits', lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError('failed')))
    with pytest.raises(RuntimeError, match='failed'):
        generator.generate_dataset(tmp_path / 'failed', train=0, val=0, progress=False)
    saved = json.loads((tmp_path / 'failed' / 'config.json').read_text())
    assert saved['status'] == 'incomplete' and saved['provenance']['source']['commit'] == 'test'
    assert not (tmp_path / 'failed' / 'statistics.json').exists()


def test_asset_inventory_reuses_actual_prepared_paths(monkeypatch, tmp_path):
    wallpaper = tmp_path / 'wallpaper.png'; wallpaper.write_bytes(b'fixture')
    calls = []
    def get_assets(category):
        calls.append(category)
        return (wallpaper,)
    monkeypatch.setattr(generator, 'get_wallpapers', get_assets)
    monkeypatch.setattr(generator, 'prepare_fonts', lambda *args, **kwargs: {'supported_bold': {}})
    captured = []
    def splits(*args, **kwargs):
        captured.append(kwargs['assets'])
        return {}
    monkeypatch.setattr(generator, 'run_splits', splits)
    generator.generate_dataset(tmp_path / 'dataset', train=1, val=0, progress=False)
    saved = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
    assert calls == ['artwork', 'photographs'] and len(captured) == 1
    inventory = saved['provenance']['wallpaper_assets']
    assert inventory['status'] == 'available'
    assert inventory['categories']['artwork']['identifiers'] == ['wallpaper.png']
    assert len(inventory['fingerprint']) == 64


def test_provenance_does_not_change_seeded_game_sampling(monkeypatch, tmp_path, font_faces):
    from grid_detection.dataset import sampler
    expected = sampler.sample_game(random.Random(31), faces=font_faces)
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {'source': {'commit': 'test'}})
    monkeypatch.setattr(generator, 'run_splits', lambda *args, **kwargs: {})
    generator.generate_dataset(tmp_path / 'dataset', train=0, val=0, progress=False)
    assert sampler.sample_game(random.Random(31), faces=font_faces) == expected
