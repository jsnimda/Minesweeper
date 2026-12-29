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
    before_rng = random.getstate()
    def splits(*args, **kwargs):
        config = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
        assert config['status'] == 'incomplete'
        assert kwargs['workers'] == config['workers']
        assert kwargs['png_encoder'] == config['png_encoder'] == 'fpng'
        assert config['provenance']['source']['commit'] == 'test'
        return {}
    monkeypatch.setattr(generator, 'run_splits', splits)
    generator.generate_dataset(tmp_path / 'dataset', train=0, val=0, workers=3, progress=False, png_encoder='fpng')
    result = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
    assert result['experiment'] == 'grid-detection' and result['dataset_name'] == 'dataset'
    assert result['generator_revision'] == 15 and result['status'] == 'complete'
    assert result['workers'] == 3
    performance = json.loads((tmp_path / 'dataset' / 'statistics.json').read_text())['performance']
    assert performance['accepted_image_count'] == 0
    assert performance['asset_preparation_seconds'] >= 0
    assert performance['overall_generation_seconds'] >= performance['sample_generation_export_seconds']
    assert performance['sample_generation_images_per_second'] == 0
    from synthetic_scenes.sampling.policy import SamplingPolicy
    assert result['sampling_scope']['policy'] == json.loads(json.dumps(SamplingPolicy().to_dict()))
    assert result['source_policy']['game_region_annotation'] == 'complete_game_panel_including_padding_and_structural_borders'
    assert result['source_policy']['game_content_annotation'] == 'bounding_rectangle_of_grid_mine_counter_optional_reset_button_and_timer'
    assert result['source_policy']['display_scale_policy'] == 'conditional_by_resolution'
    assert result['source_policy']['capture_augmentation'] == result['sampling_scope']['policy']['capture']
    assert result['provenance']['source']['commit'] == 'test' and len(calls) == 1
    assert random.getstate() == before_rng


def test_wallpaper_preparation_keeps_common_pool_for_procedural_policy(monkeypatch, tmp_path):
    from synthetic_scenes.sampling.policy import SamplingPolicy
    from synthetic_scenes.sampling.policies.desktop import DesktopPolicy
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    wallpaper = tmp_path / 'wallpaper.png'; wallpaper.write_bytes(b'fixture')
    calls = []
    from synthetic_scenes.assets.wallpapers import getters
    monkeypatch.setattr(getters, 'resolve_wallpapers', lambda category: calls.append(category) or (wallpaper,))
    monkeypatch.setattr(generator, 'prepare_fonts', lambda *args, **kwargs: {'supported_bold': {}})
    monkeypatch.setattr(generator, 'run_splits', lambda *args, **kwargs: {})
    policy = SamplingPolicy(desktop=DesktopPolicy(wallpaper_type_weights={'procedural': 1}))
    generator.generate_dataset(tmp_path / 'procedural', train=1, val=0, progress=False,
                               sampling=DetectionSamplingConfig(policy=policy))
    result = json.loads((tmp_path / 'procedural' / 'config.json').read_text())
    assert calls == ['artwork', 'photographs']
    assert result['provenance']['wallpaper_assets']['status'] == 'available'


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
    from synthetic_scenes.assets.wallpapers import getters
    monkeypatch.setattr(getters, 'resolve_wallpapers', get_assets)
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


def test_provenance_does_not_change_seeded_scene_sampling(monkeypatch, tmp_path, font_faces):
    from grid_detection.dataset import sampler
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    config = DetectionSamplingConfig(scene_mode={'game': 1})
    expected = sampler.sample_scene(31, config=config, faces=font_faces)
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {'source': {'commit': 'test'}})
    monkeypatch.setattr(generator, 'run_splits', lambda *args, **kwargs: {})
    generator.generate_dataset(tmp_path / 'dataset', train=0, val=0, progress=False)
    assert sampler.sample_scene(31, config=config, faces=font_faces) == expected
