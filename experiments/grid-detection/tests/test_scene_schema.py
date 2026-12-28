"""Sampling and retry boundaries for the public scene schema."""
import random

import pytest
from PIL import Image
from pydantic import ValidationError

from grid_detection.dataset import generator
from grid_detection.dataset.sampler import sample_scene
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from synthetic_scenes.schema import SceneSpec
from synthetic_scenes.preparation import prepare_scene
from synthetic_scenes.source_rejection import SourceRejected


def test_sampled_game_appearance_matches_public_schema(prepared_fonts):
    config = DetectionSamplingConfig(scene_mode={'game': 1})
    for seed in range(100):
        # Native glyph measurement requires the real weight inventory. Keep capture
        # rejection separate from this public appearance schema check.
        scene = sample_scene(seed, config=config, capture_enabled=False)
        SceneSpec.model_validate(scene)


def test_generator_does_not_retry_invalid_scene(tmp_path, monkeypatch):
    calls = []

    def invalid_scene(seed, *, sampling_metadata, prepared, capture_enabled, **kwargs):
        calls.append(seed)
        request = {'mode': 'desktop', 'seed': object(), 'layout_seed': 7,
                   'screen': {'width': 800, 'height': 600, 'scale': 1},
                   'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
                   'wallpaper': {'category': 'procedural', 'seed': 9}, 'windows': []}
        prepared['scene'] = prepare_scene(request, capture_parameters={'resize_factor': 1.0, 'resampling': Image.Resampling.LANCZOS,
                                'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None},
            minimum_cell_size=8, minimum_fit_size=8,
            native_budget={'max_dimension': 4096, 'max_pixels': 12_000_000},
            capture_enabled=capture_enabled)
        return request

    monkeypatch.setattr(generator, 'sample_scene', invalid_scene)
    excluded = tmp_path / 'excluded.json'
    excluded.write_text('[]')
    task = {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': False}
    with pytest.raises(ValidationError):
        generator._generate_one(task)
    assert len(calls) == 1


def test_placement_retries_remain_bounded(tmp_path, monkeypatch):
    from synthetic_scenes.render import PlacementError

    calls = []

    def cannot_place(seed, *, sampling_metadata, prepared, capture_enabled, **kwargs):
        calls.append(seed)
        request = {'mode': 'desktop', 'seed': 5, 'layout_seed': 7,
                   'screen': {'width': 1, 'height': 1, 'scale': 1},
                   'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
                   'wallpaper': {'category': 'procedural', 'seed': 9}, 'windows': []}
        prepare_scene(request, capture_parameters={'resize_factor': 1.0, 'resampling': Image.Resampling.LANCZOS,
                                'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None},
            minimum_cell_size=8, minimum_fit_size=8,
            native_budget={'max_dimension': 4096, 'max_pixels': 12_000_000},
            capture_enabled=capture_enabled)
        raise AssertionError('placement unexpectedly succeeded')

    monkeypatch.setattr(generator, 'sample_scene', cannot_place)
    excluded = tmp_path / 'excluded.json'
    excluded.write_text('[]')
    task = {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': False}
    with pytest.raises(RuntimeError, match='Failed to generate') as exc:
        generator._generate_one(task)
    assert isinstance(exc.value.__cause__, SourceRejected)
    assert exc.value.__cause__.reason == 'placement'
    assert isinstance(exc.value.__cause__.__cause__, PlacementError)
    assert len(calls) == 3


def test_standalone_budget_accounts_for_game_zoom(monkeypatch):
    from grid_detection.dataset import sampler
    from synthetic_scenes.minesweeper.geometry import measure_game_region

    game = {'rows': 4, 'columns': 5, 'mine_count': 3, 'status': 'new', 'progress': 0., 'seed': 42, 'appearance': {
        'style': 'classic', 'cell_size': 64, 'zoom': 2.0,
    }}
    from synthetic_scenes.render import fit_standalone
    fit_standalone(game, 'game', {'max_dimension': 400, 'max_pixels': 160000}, 8)
    cell = game['appearance']['cell_size']
    assert cell < 64 and game['appearance']['zoom'] == 2.0
    width, height = measure_game_region(4, 5, 'classic', cell, 2.0)
    assert max(width, height) <= 400 and width * height <= 160000
