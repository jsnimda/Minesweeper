"""Detection policy composition and scene sampling contracts."""
from copy import deepcopy

import pytest

from grid_detection.dataset import generator, sampler
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from synthetic_scenes.sampling.constants.appearance.font import pool_families
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy


def test_detection_defaults_use_shared_policies():
    config = DetectionSamplingConfig()
    assert config.scene_mode == {'desktop': 80, 'game': 20}
    assert config.standalone_image_budget == {'max_dimension': 4096, 'max_pixels': 12_000_000}
    assert config.policy.to_dict() == SamplingPolicy().to_dict()


@pytest.mark.parametrize('weights', [{}, {'grid': 1}, {'desktop': -1}, {'game': 0}, {'game': True}])
def test_invalid_scene_modes(weights):
    with pytest.raises(ValueError):
        DetectionSamplingConfig(scene_mode=weights)


def test_custom_component_policy_is_detached():
    board = BoardPolicy(board_count_weights={0: 1})
    config = DetectionSamplingConfig(policy=SamplingPolicy(board=board))
    board.board_count_weights[0] = 0
    assert config.policy.board.board_count_weights == {0: 1}
    assert sampler.resolve_sampling(config).to_dict() == config.to_dict()


@pytest.mark.parametrize('count', [0, 2, 3, 4])
def test_desktop_board_counts_and_dimension_limits(monkeypatch, font_faces, count):
    policy = SamplingPolicy(board=BoardPolicy(board_count_weights={count: 1}))
    config = DetectionSamplingConfig(policy=policy, scene_mode={'desktop': 1})
    metadata = {}
    scene = sampler.sample_scene(7, config=config, faces=font_faces, sampling_metadata=metadata)
    games = [w['content'] for w in scene['windows'] if w['type'] == 'minesweeper']
    assert len(games) == count and metadata['board_count'] == count
    assert all(max(g['rows'], g['columns']) <= policy.board.max_board_dimension_by_count[count] for g in games)
    assert len(metadata['games']) == count
    assert scene == sampler.sample_scene(7, config=config, faces=font_faces)


def test_desktop_precheck_receives_unchanged_requested_games(monkeypatch, font_faces):
    policy = SamplingPolicy(board=BoardPolicy(board_count_weights={2: 1}))
    config = DetectionSamplingConfig(policy=policy, scene_mode={'desktop': 1})
    calls = []
    from synthetic_scenes import preparation
    original = preparation.plan_game_windows
    def plan(*args, **kwargs):
        calls.append(deepcopy(args))
        return original(*args, **kwargs)
    monkeypatch.setattr(preparation, 'plan_game_windows', plan)
    scene = sampler.sample_scene(7, config=config, faces=font_faces)
    games = [w['content'] for w in scene['windows'] if w['type'] == 'minesweeper']
    fitted = deepcopy(scene)
    for window in fitted['windows']:
        if window['type'] == 'minesweeper':
            for key in ('legibility_capture_scale', 'legibility_pitch_scale', 'minimum_glyph_height', 'min_flag_size', 'min_mine_size'):
                window['content']['appearance'].pop(key, None)
    assert calls[0][0] == [(i, w['content']) for i, w in enumerate(fitted['windows']) if w['type'] == 'minesweeper']
    assert calls[0][-1] == scene['screen']['scale']


def test_board_split_preparation_handles_negative_only():
    config = DetectionSamplingConfig(policy=SamplingPolicy(board=BoardPolicy(board_count_weights={0: 1})),
                                     scene_mode={'desktop': 1})
    assert generator._board_splits(config, [('train', 1), ('val', 1)]) == []
    assert generator._desktop_requested(config, [('train', 1)])


def test_parent_font_preparation_respects_split_eligibility(monkeypatch, tmp_path):
    from synthetic_scenes.assets.fonts import google
    from synthetic_scenes.minesweeper import fonts
    from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
    from synthetic_scenes.sampling.policies.appearance.style import StylePolicy
    from synthetic_scenes.sampling.policies.appearance.font import FontPolicy
    monkeypatch.setattr(google, 'download', lambda: None)
    monkeypatch.setattr(fonts, 'local_typeface_for', lambda family, bold: object())
    monkeypatch.setattr(fonts, 'local_font_path', lambda family: tmp_path)
    appearance = AppearancePolicy(style=StylePolicy(appearance_mode_weights={'mixed': 1}),
                                  font=FontPolicy(font_category_weights={'sans_serif': 1}))
    prepared = generator.prepare_fonts(DetectionSamplingConfig(policy=SamplingPolicy(appearance=appearance)), ['val'])
    assert set(prepared['supported_bold']) == {name for pool in ('shared', 'validation')
                                               for name in pool_families(pool, 'sans_serif')}
    assert prepared['split_pools']['val'] == ('shared', 'validation')


def test_prepared_sampling_preserves_seeded_scene_and_window_indices(monkeypatch, font_faces, prepared_fonts):
    from synthetic_scenes import render
    policy = SamplingPolicy(board=BoardPolicy(board_count_weights={2: 1}))
    config = DetectionSamplingConfig(policy=policy, scene_mode={'desktop': 1})
    from synthetic_scenes.minesweeper.fonts import local_typeface_for
    font_faces = {family: tuple(bold for bold in weights if local_typeface_for(family, bold))
                  for family, weights in font_faces.items()}
    ordinary_metadata = {}
    ordinary = sampler.sample_scene(7, config=config, faces=font_faces, sampling_metadata=ordinary_metadata)
    prepared, metadata = {}, {}
    request = sampler.sample_scene(7, config=config, faces=font_faces, sampling_metadata=metadata,
                                   prepared=prepared)
    assert request == ordinary and metadata == ordinary_metadata
    indices = [i for i, w in enumerate(request['windows']) if w['type'] == 'minesweeper']
    assert set(prepared['scene'].generated_games) == set(prepared['scene'].window_plan) == set(indices)
    assert all(prepared['scene'].window_plan[i]['index'] == i for i in indices)
    request['wallpaper'] = {'category': 'procedural', 'seed': 7}
    monkeypatch.setattr(render, 'game_from_content', lambda *a: pytest.fail('regenerated'))
    monkeypatch.setattr(render, 'plan_game_windows', lambda *a, **k: pytest.fail('replanned'))
    from synthetic_scenes.preparation import render_prepared
    render_prepared(prepared['scene'])


@pytest.mark.parametrize('augment', [False, True])
def test_legibility_uses_prepared_capture_scale(monkeypatch, font_faces, augment):
    config = DetectionSamplingConfig(scene_mode={'game': 1})
    metadata, prepared = {}, {}
    scene = sampler.sample_scene(7, config=config, faces=font_faces, sampling_metadata=metadata,
                                 prepared=prepared, capture_enabled=augment)
    assert metadata['games'][0]['min_flag_size'] == (3, 5)
    assert scene['windows'][0]['content']['appearance']['legibility_capture_scale'] == list(prepared['scene'].actual_scale)
    appearance = scene['windows'][0]['content']['appearance']
    assert appearance.get('legibility_pitch_scale', [1., 1.]) == [1., 1.]
    if not augment:
        assert prepared['scene'].actual_scale == (1., 1.)
