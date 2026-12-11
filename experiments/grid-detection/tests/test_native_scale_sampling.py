"""Native scale sampling, placement and compact manifest contracts."""
from copy import deepcopy
import random

import pytest
from PIL import Image

from grid_detection.dataset import generator, sampler
from synthetic_scenes.render import game_from_content, measure_content, render_scene
from synthetic_scenes.preparation import prepare_scene
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from synthetic_scenes.schema import SceneSpec

def _game(cell_size=20, zoom=1.25, style='microsoft', seed=10):
    return {'rows': 4, 'columns': 5, 'mine_count': 2, 'status': 'new',
            'progress': 0., 'seed': seed, 'appearance': {
                'style': style, 'cell_size': cell_size, 'zoom': zoom}}


def _desktop(games=(), scale=1.5):
    return {'mode': 'desktop', 'seed': 5, 'layout_seed': 7,
            'screen': {'width': 800, 'height': 600, 'scale': scale},
            'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
            'wallpaper': {'category': 'procedural', 'seed': 9},
            'windows': [{'type': 'minesweeper', 'content': game} for game in games]}


def _task(tmp_path, *, augment=False):
    excluded = tmp_path / 'excluded.json'
    excluded.write_text('[]')
    return {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': augment, 'mode': 'render'}


def _budget_for(game, cell):
    width, height = measure_content(game, cell, 'game')
    return {'max_dimension': max(width, height), 'max_pixels': width * height}


def _generate(monkeypatch, tmp_path, request, sampled_sizes, *, augment=False, budget=None):
    def fixed_scene(seed, *, sampling_metadata, prepared, **kwargs):
        sampling_metadata['sampled_cell_sizes'] = sampled_sizes
        sampling_metadata['games'] = [{'appearance': {'appearance_mode': 'default'}, 'board': {'branch': 'variable'}, 'gameplay_category': 'hidden'} for _ in sampled_sizes]
        sampling_metadata['capture'] = {'resize_factor': 0.75}
        sampling_metadata['capture_parameters'] = {'resize_factor': 0.75, 'resampling': Image.Resampling.LANCZOS, 'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None}
        sampled = deepcopy(request)
        config = sampler.resolve_sampling(kwargs.get('config'))
        minimum = min(item['range'][0] for item in config.policy.board.cell_size_distribution.values())
        prepared['request'] = sampled
        prepared['scene'] = prepare_scene(
            sampled, capture_parameters=sampling_metadata['capture_parameters'],
            minimum_cell_size=config.policy.board.min_effective_cell_size,
            minimum_fit_size=minimum, native_budget=config.standalone_image_budget,
            capture_enabled=kwargs['capture_enabled'])
        return sampled

    monkeypatch.setattr(generator, 'sample_scene', fixed_scene)
    config = DetectionSamplingConfig(standalone_image_budget=budget) if budget is not None else None
    return generator._generate_one(_task(tmp_path, augment=augment), config=config)['record']


@pytest.mark.usefixtures("prepared_fonts")
def test_negative_desktop_manifest(monkeypatch, tmp_path):
    record = _generate(monkeypatch, tmp_path, _desktop(), [])
    assert record['display_scale'] == 1.5
    assert record['boards'] == [] and record['board_ids'] == []
    assert record['negative'] and record['board_count'] == 0
    assert record['native_size'] == record['final_size'] == (800, 600)
    assert 'resolved_scene' not in record


@pytest.mark.usefixtures("prepared_fonts")
def test_native_metadata_and_augmentation_for_multiple_boards(monkeypatch, tmp_path):
    request = _desktop([_game(20, 1.25, seed=10), _game(17, .75, seed=11)])
    raw = _generate(monkeypatch, tmp_path, request, [20, 17])
    augmented = _generate(monkeypatch, tmp_path, request, [20, 17], augment=True)
    for original, transformed in zip(raw['boards'], augmented['boards'], strict=True):
        assert {k: v for k, v in original.items() if k != 'final_grid_box'} == {
            k: v for k, v in transformed.items() if k != 'final_grid_box'}
        sx, sy = augmented['augmentation']['actual_scale']
        assert transformed['final_grid_box'] == pytest.approx(tuple(
            value * (sx if index % 2 == 0 else sy)
            for index, value in enumerate(original['final_grid_box'])))
    assert [board['board_id'] for board in raw['boards']] == raw['board_ids']
    assert [board['sampled_cell_size'] for board in raw['boards']] == [20, 17]
    for board, zoom in zip(raw['boards'], (1.25, .75), strict=True):
        assert board['game_state_id'] and board['native_grid_box'] == board['final_grid_box']
        assert board['requested_zoom'] == zoom
        assert board['requested_display_scale'] == 1.5
        assert board['requested_effective_scale'] == zoom * 1.5
        assert board['cell_width'] == board['cell_height'] == round(board['resolved_cell_size'] * zoom * 1.5)
        assert board['pitch_x'] == board['pitch_y'] > board['cell_width']
        sx, sy = augmented['augmentation']['actual_scale']
        assert board['pitch_x'] * sx > board['cell_width'] * sx
        assert board['pitch_y'] * sy > board['cell_height'] * sy


@pytest.mark.usefixtures("prepared_fonts")
def test_standalone_fitting_preserves_sampled_size_in_manifest(monkeypatch, tmp_path):
    budget = _budget_for(_game(64, 2.0), 20)
    game = _game(64, 2.0)
    original = deepcopy(game)
    request = {'mode': 'game', 'seed': 5, 'windows': [{'type': 'minesweeper', 'content': game}]}
    board = _generate(monkeypatch, tmp_path, request, [64], budget=budget)['boards'][0]
    assert board['sampled_cell_size'] == 64
    assert board['requested_cell_size'] == board['resolved_cell_size'] == 20
    assert board['requested_zoom'] == original['appearance']['zoom'] == 2.0
    assert board['requested_display_scale'] == 1.0
    assert (game['rows'], game['columns'], game['mine_count']) == (4, 5, 2)


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fitting_preserves_scales_and_original_size(monkeypatch, tmp_path):
    request = _desktop([_game(90, 1.25)], scale=1.5)
    # Force fitting with a board that is too wide at the original size.
    request['windows'][0]['content'].update(rows=9, columns=9, mine_count=10)
    record = _generate(monkeypatch, tmp_path, request, [90])
    board = record['boards'][0]
    assert board['sampled_cell_size'] == board['requested_cell_size'] == 90
    assert board['resolved_cell_size'] < 90
    assert board['requested_zoom'] == 1.25 and board['requested_display_scale'] == 1.5


def test_standalone_sampler_fits_without_changing_board(monkeypatch):
    from grid_detection.dataset.sampling_config import DetectionSamplingConfig
    game = _game(64, 2.0)
    original = deepcopy(game)
    budget = _budget_for(game, 20)
    sampled = {'scene': {'mode': 'game', 'seed': 5, 'windows': [{'type': 'minesweeper', 'content': game}]},
               'capture': {'resize_factor': 1.0, 'blur': 0., 'brightness': 1., 'contrast': 1.,
                           'jpeg_quality': None, 'resampling': Image.Resampling.LANCZOS},
               'metadata': {'games': [{'board': {'branch': 'variable'}, 'symbol_legibility_enabled': False}], 'capture': {}}}
    monkeypatch.setattr(sampler, 'sample_shared_scene', lambda *args, **kwargs: sampled)
    metadata = {}
    request = sampler.sample_scene(5, config=DetectionSamplingConfig(scene_mode={'game': 1},
                                    standalone_image_budget=budget), sampling_metadata=metadata)
    fitted = request['windows'][0]['content']
    assert metadata['sampled_cell_sizes'] == [64]
    assert fitted['appearance']['cell_size'] < 64
    assert fitted['appearance']['zoom'] == 2.0
    assert (fitted['rows'], fitted['columns'], fitted['mine_count']) == (original['rows'], original['columns'], original['mine_count'])
    assert (game_from_content(fitted)['board'] == game_from_content(original)['board']).all()
    width, height = measure_content(fitted, fitted['appearance']['cell_size'], 'game')
    assert max(width, height) <= budget['max_dimension'] and width * height <= budget['max_pixels']


@pytest.mark.usefixtures('prepared_fonts')
def test_augmentation_uses_capture_from_sampled_scene(monkeypatch, tmp_path):
    from synthetic_scenes.augmentation import augment_scene
    calls = []
    def capture(image, annotations, **parameters):
        calls.append(parameters)
        return augment_scene(image, annotations, **parameters)
    monkeypatch.setattr(generator, 'augment_scene', capture)
    result = _generate(monkeypatch, tmp_path, _desktop([_game()]), [20], augment=True)
    assert len(calls) == 1 and calls[0]['resize_factor'] == .75
    assert result['sampling_capture']['resize_factor'] == .75
    assert result['augmentation']['resize_factor'] == .75
