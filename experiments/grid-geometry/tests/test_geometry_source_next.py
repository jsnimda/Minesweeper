"""Contracts for shared-policy geometry source screenshots."""
from copy import deepcopy
from dataclasses import replace
import json
import random
from types import SimpleNamespace

import pytest

from synthetic_scenes.sampling.legibility import legibility_enabled
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
from PIL import Image

from grid_geometry.dataset import source
from grid_geometry.dataset.sampling_config import GeometrySamplingConfig
from grid_geometry.sampling import ObservationPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes import preparation


def capture_parameters(factor):
    return {'resize_factor': factor, 'resampling': Image.Resampling.LANCZOS,
            'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None}


def test_config_defaults_round_trip_and_copies():
    policy = GeometrySamplingConfig().policy
    original_policy = policy.to_dict()
    modes = deepcopy(ObservationPolicy().source_mode_weights)
    budget = {'max_dimension': 4096, 'max_pixels': 12_000_000}
    config = GeometrySamplingConfig(policy=policy, observation=ObservationPolicy(source_mode_weights=modes), standalone_image_budget=budget)
    assert config.observation.negative_probability == .15
    assert config.policy.to_dict() == original_policy
    assert config.observation.source_mode_weights == modes and config.standalone_image_budget == budget
    modes['interior']['desktop'] = 0
    budget['max_pixels'] = 1
    policy.board.board_count_weights.clear()
    assert config.observation.source_mode_weights['interior']['desktop'] == 20
    assert config.standalone_image_budget['max_pixels'] == 12_000_000
    assert config.policy.board.board_count_weights
    data = json.loads(json.dumps(config.to_dict()))
    restored = GeometrySamplingConfig.from_dict(data)
    assert json.loads(json.dumps(restored.to_dict())) == data
    data['observation']['source_mode_weights']['interior']['desktop'] = 0
    assert restored.observation.source_mode_weights['interior']['desktop'] == 20


@pytest.mark.parametrize("kwargs", [
    {"policy": {}},
    {"observation": {}},
    {"standalone_image_budget": None},
    {"standalone_image_budget": {"max_dimension": 1}},
    {"standalone_image_budget": {"max_dimension": True, "max_pixels": 1}},
    {"standalone_image_budget": {"max_dimension": 1, "max_pixels": 0}},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        GeometrySamplingConfig(**kwargs)


@pytest.mark.parametrize("objective,count", [("positive", 1), ("negative", 0), ("hard_negative", 0)])
def test_effective_policy_preserves_custom_settings(objective, count):
    base = GeometrySamplingConfig().policy
    board = replace(
        base.board,
        portrait_probability=0.7,
        board_count_weights={
            2: 1,
        },
        cell_size_distribution={
            "custom": {
                "weight": 1,
                "range": (19, 25),
            },
        },
    )
    policy = replace(
        base,
        board=board,
        game_ui=replace(base.game_ui, game_zoom_weights={
            1.25: 1,
        }),
        capture=replace(base.capture, resize_range=(0.8, 1.2)),
    )
    config = GeometrySamplingConfig(policy=policy)
    before = config.policy.to_dict()
    effective = source.effective_source_policy(config, objective)
    expected = deepcopy(before)
    expected["board"]["board_count_weights"] = [[count, 1]]
    assert effective.to_dict() == expected
    assert effective.board.cell_size_distribution["custom"]["range"] == (19, 25)
    assert effective.game_ui.game_zoom_weights[1.25] == 1
    assert config.policy.to_dict() == before



def _install_fakes(monkeypatch):
    calls = []
    def sample(rng, *, mode, policy, split):
        calls.append(('sample', mode, policy.board.board_count_weights, split))
        count = 1 if mode == 'game' or policy.board.board_count_weights == {1: 1} else 0
        game = {'rows': 12, 'columns': 17, 'mine_count': 20, 'status': 'new', 'progress': 0.,
                'appearance': {'cell_size': 30}, 'seed': rng.getrandbits(32)}
        request = {'mode': mode, 'windows': [{'type': 'minesweeper', 'content': game}] * count,
                   'screen': {'width': 1200, 'height': 800, 'scale': 1},
                   'desktop': {}, 'layout_seed': 3}
        return {'scene': request, 'capture': capture_parameters(1.), 'metadata': {'games': [{'symbol_legibility_enabled': legibility_enabled(policy.legibility, game['seed'])} for _ in range(count)]}}
    def fit(game, mode, budget, minimum):
        calls.append(('fit', mode, deepcopy(budget), minimum))
        assert game['appearance']['cell_size'] == minimum == 30
    def plan(games, size, desktop, seed, scale, **kwargs):
        calls.append(('plan', len(games), size))
        return {index: {'cell_size': game['appearance']['cell_size']} for index, game in games}
    def render(request, **kwargs):
        calls.append(('render', deepcopy(request), kwargs))
        boards = [{'board_id': 'board-1', 'boxes': {'grid': [2, 4, 8, 10]}} for w in request['windows']]
        return SimpleNamespace(size=(100, 80)), {'layout': 'resolved'}, {'boards': boards, 'size': (100, 80)}
    def augment(image, annotations, **kwargs):
        calls.append(('augment', kwargs))
        result = deepcopy(annotations)
        for board in result['boards']:
            board['boxes']['grid'] = [2, 4, 8, 10]
        result['augmentations'] = [{'actual_scale': (1., 1.)}]
        result['size'] = (100, 80)
        return SimpleNamespace(size=(100, 80)), result
    monkeypatch.setattr(source, 'sample_scene', sample)
    monkeypatch.setattr(preparation, 'fit_standalone', fit)
    monkeypatch.setattr(preparation, 'measure_content', lambda *args, **kwargs: (100, 80))
    monkeypatch.setattr(preparation, 'plan_game_windows', plan)
    monkeypatch.setattr(source, 'render_prepared', lambda prepared, **kwargs: render(prepared.specification, generated_games=prepared.generated_games, window_plan=prepared.window_plan, **kwargs))
    monkeypatch.setattr(source, 'augment_scene', augment)
    return calls


@pytest.mark.parametrize('objective,modes,expected', [
    ('interior', {'game': 1}, 'game'), ('boundary', {'desktop': 1}, 'desktop'),
    ('interior', {'grid': 1}, 'grid'), ('negative', {'game': 1}, 'desktop'),
])
def test_source_generation(monkeypatch, objective, modes, expected):
    calls = _install_fakes(monkeypatch)
    weights = deepcopy(ObservationPolicy().source_mode_weights)
    weights["interior"] = modes
    weights["boundary"] = modes
    config = GeometrySamplingConfig(observation=ObservationPolicy(source_mode_weights=weights))
    image, annotations, provenance = source.generate_source(
        random.Random(2), split='val', config=config, objective=objective)
    assert calls[0] == ('sample', expected, {1 if objective in ('boundary', 'interior') else 0: 1}, 'val')
    assert sum(call[0] == 'augment' for call in calls) == 1
    assert calls[-1] == ('augment', capture_parameters(1.))
    assert 'wallpaper_assets' not in next(call for call in calls if call[0] == 'render')[2]
    assert image.size == provenance['captured_size'] == (100, 80)
    assert provenance['native_size'] == (100, 80)
    assert len(provenance['sampling']['games']) == (1 if objective in ('boundary', 'interior') else 0)
    if objective in ('boundary', 'interior'):
        assert type(provenance['sampling']['games'][0]['symbol_legibility_enabled']) is bool
    assert provenance['capture_transform']['actual_scale'] == (1., 1.)
    if expected in ('game', 'grid'):
        assert next(call for call in calls if call[0] == 'fit')[3] == 30
        assert provenance['requested_scene']['windows'][0]['content']['appearance']['cell_size'] == 30
        assert provenance['fitted_scene']['windows'][0]['content']['appearance']['cell_size'] == 30
    else:
        assert next(call for call in calls if call[0] == 'plan')[2] == (1200, 800)
    if objective in ('boundary', 'interior'):
        assert provenance['board_ids'] == ['board-1']
        assert provenance['native_annotations']['boards'][0]['boxes']['grid'] == [2, 4, 8, 10]
        assert annotations['boards'][0]['boxes']['grid'] == [2, 4, 8, 10]
    else:
        assert provenance['board_ids'] == []


def test_explicit_rng_is_deterministic(monkeypatch):
    _install_fakes(monkeypatch)
    config = GeometrySamplingConfig()
    def generate():
        image, annotations, provenance = source.generate_source(
            random.Random(73), split='train', config=config, objective='interior')
        return image.size, annotations, provenance
    assert generate() == generate()


def test_invalid_objective():
    with pytest.raises(ValueError):
        source.effective_source_policy(GeometrySamplingConfig(), 'unknown')


@pytest.mark.parametrize('windows,modification', [
    ([], 'inserted'),
    ([{'type': 'sudoku', 'seed': 11}, {'type': 'browser', 'seed': 12}], 'moved_to_front'),
    ([{'type': 'browser', 'seed': 12}, {'type': 'sudoku', 'seed': 11}], 'already_front'),
])
def test_hard_negative_source_selects_and_places_application(monkeypatch, windows, modification):
    policy = GeometrySamplingConfig().policy
    policy = replace(policy, desktop=replace(policy.desktop, application_type_weights={'sudoku': 5, 'browser': 9}))
    config = GeometrySamplingConfig(policy=policy)
    original = deepcopy(windows)
    calls = []
    def sample(rng, *, mode, policy, split):
        assert mode == 'desktop' and policy.board.board_count_weights == {0: 1}
        return {'scene': {'mode': mode, 'windows': deepcopy(original), 'screen': {'width': 100, 'height': 80, 'scale': 1},
                          'desktop': {'shell': 'taskbar', 'style': 'modern'}, 'layout_seed': 1},
                'capture': capture_parameters(1.), 'metadata': {'capture': 'sampled', 'games': []}}
    def render(request, **kwargs):
        calls.append(deepcopy(request))
        return (SimpleNamespace(size=(100, 80)),
                {'layout': [{'index': i, 'position': (10, 5), 'window_size': (120, 60)}
                            for i in range(len(request['windows']))]}, {'boards': []})
    def augment(image, annotations, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(size=(50, 60)), {'boards': [], 'augmentations': [{'actual_scale': (.5, .75)}]}
    monkeypatch.setattr(source, 'sample_scene', sample)
    monkeypatch.setattr(preparation, 'plan_game_windows', lambda *args, **kwargs: None)
    monkeypatch.setattr(source, 'render_prepared', lambda prepared, **kwargs: render(prepared.specification, generated_games=prepared.generated_games, window_plan=prepared.window_plan, **kwargs))
    monkeypatch.setattr(source, 'augment_scene', augment)
    monkeypatch.setattr(source, '_work_area', lambda *args: (0, 0, 100, 70))
    _, annotations, provenance = source.generate_source(random.Random(4), split='train', config=config,
        objective='hard_negative')
    app = provenance['designated_application']
    assert not annotations['boards'] and len(calls) == 2
    assert calls[0]['windows'][-1]['type'] == app['type'] == 'sudoku'
    assert app['window_index'] == len(calls[0]['windows'])-1
    assert calls[0]['windows'][-1]['seed'] == app['seed']
    assert app['modification'] == modification
    assert provenance['requested_scene']['windows'] == original
    assert app['native_bounds'] == (10, 5, 130, 65)
    assert app['native_visible_bounds'] == (10, 5, 100, 65)
    assert app['captured_bounds'] == (5, 3.75, 65, 48.75)
    assert app['captured_visible_bounds'] == (5, 3.75, 50, 48.75)


def test_hard_negative_excluded_applications():
    policy = SamplingPolicy()
    policy = replace(policy, desktop=replace(policy.desktop, application_type_weights={'browser': 1}))
    with pytest.raises(ValueError, match='infeasible'):
        source._designate_application(random.Random(1), {'windows': []}, policy)


def test_hard_negative_selection_conditions_shared_weights():
    class CaptureChoice:
        def choices(self, keys, weights, k):
            assert dict(zip(keys, weights)) == {'other_puzzle': 7, 'spreadsheet': 2, 'sudoku': 3}
            return ['spreadsheet']
        def getrandbits(self, bits):
            return 17
    policy = SamplingPolicy()
    policy = replace(policy, desktop=replace(policy.desktop, application_type_weights={
        'spreadsheet': 2, 'sudoku': 3, 'other_puzzle': 7, 'browser': 100}))
    request = {'windows': []}
    app = source._designate_application(CaptureChoice(), request, policy)
    assert app['type'] == 'spreadsheet' and request['windows'] == [{'type': 'spreadsheet', 'seed': 17}]


@pytest.mark.parametrize('windows', [[], [{'type': 'browser', 'seed': 9}]])
def test_ordinary_negative_preserves_sampled_applications(monkeypatch, windows):
    calls = []
    def sample(rng, *, mode, policy, split):
        assert mode == 'desktop' and policy.board.board_count_weights == {0: 1}
        return {'scene': {'mode': mode, 'windows': deepcopy(windows), 'screen': {'width': 100, 'height': 80, 'scale': 1},
                          'desktop': {}, 'layout_seed': 1}, 'capture': capture_parameters(1.), 'metadata': {'games': []}}
    def render(request, **kwargs):
        calls.append(deepcopy(request))
        return SimpleNamespace(size=(100, 80)), {'layout': []}, {'boards': []}
    monkeypatch.setattr(source, 'sample_scene', sample)
    monkeypatch.setattr(preparation, 'plan_game_windows', lambda *args, **kwargs: None)
    monkeypatch.setattr(source, 'render_prepared', lambda prepared, **kwargs: render(prepared.specification, generated_games=prepared.generated_games, window_plan=prepared.window_plan, **kwargs))
    monkeypatch.setattr(source, 'augment_scene', lambda image, annotations, **kwargs:
        (image, {'boards': [], 'augmentations': [{'actual_scale': (1, 1)}]}))
    _, _, provenance = source.generate_source(random.Random(1), split='train', config=GeometrySamplingConfig(),
        objective='negative')
    assert calls[0]['windows'] == windows
    assert 'designated_application' not in provenance


def test_negative_objective_choice_is_equal_weight_and_deterministic():
    from grid_geometry.sampling.selection import select_observation

    policy = replace(ObservationPolicy(), negative_probability=1)
    first, second = random.Random(12), random.Random(12)
    choices = [select_observation(first, policy) for _ in range(100)]
    assert choices == [select_observation(second, policy) for _ in range(100)]
    assert {item["objective"] for item in choices} == {"negative", "hard_negative"}


def test_source_forwards_attempt_local_preparation(monkeypatch):
    calls = _install_fakes(monkeypatch)
    logical = object()
    plan = {0: {'index': 0, 'box': (1, 2, 30, 40), 'cell_size': 30}}
    def prepare(games, size, desktop, seed, scale, *, prepared_games):
        prepared_games[games[0][0]] = logical
        return plan
    monkeypatch.setattr(preparation, 'plan_game_windows', prepare)
    source.generate_source(random.Random(2), split='val',
                           config=GeometrySamplingConfig(observation=replace(ObservationPolicy(), source_mode_weights={**ObservationPolicy().source_mode_weights, 'interior': {'desktop': 1}})), objective='interior')
    options = next(call[2] for call in calls if call[0] == 'render')
    assert options['generated_games'] == {0: logical}
    assert options['window_plan'] is plan


@pytest.mark.parametrize('probability', [0., 1.])
def test_legibility_native_source(monkeypatch, probability):
    _install_fakes(monkeypatch)
    weights = deepcopy(ObservationPolicy().source_mode_weights)
    weights['interior'] = {'game': 1}
    config = GeometrySamplingConfig(observation=ObservationPolicy(source_mode_weights=weights))
    config = replace(config, policy=replace(config.policy, legibility=LegibilityPolicy(probability)))
    _, _, provenance = source.generate_source(random.Random(2), split='val', config=config, objective='interior')
    assert provenance['sampling']['games'][0]['symbol_legibility_enabled'] is bool(probability)
    requested = provenance['requested_scene']['windows'][0]['content']['appearance']
    fitted = provenance['fitted_scene']['windows'][0]['content']['appearance']
    assert 'legibility_capture_scale' not in requested
    assert fitted.get('legibility_capture_scale') == ([1., 1.] if probability else None)
