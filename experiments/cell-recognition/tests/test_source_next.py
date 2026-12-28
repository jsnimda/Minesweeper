"""Contracts for the staged shared-sampler cell source path."""
from copy import deepcopy
from dataclasses import replace

from PIL import Image
import pytest

from cell_recognition.dataset import source
from cell_recognition.dataset.generation_config import GenerationConfig
from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes import preparation
from synthetic_scenes.render import PlacementError
from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.sampling import scene as shared_scene
from synthetic_scenes.sampling.legibility import legibility_enabled
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy


def _fake_pipeline(monkeypatch, *, target=13.6):
    calls = []
    def sample(rng, *, mode, policy, split):
        calls.append(('sample', mode, split, policy.gameplay.generation_mode))
        game = {'rows': 2, 'columns': 3, 'mine_count': 1, 'status': 'active',
                'progress': .5, 'seed': rng.getrandbits(64),
                'appearance': {'cell_size': 10, 'style': 'classic'}}
        return {'scene': {'mode': mode, 'windows': [{'type': 'minesweeper', 'content': game}]},
                'capture': {'resize_factor': 1., 'resampling': Image.Resampling.LANCZOS,
                            'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None}, 'metadata': {'games': [{'gameplay_category': 'mid', 'board': {}, 'symbol_legibility_enabled': legibility_enabled(policy.legibility, game['seed'])}], 'capture': {}}}
    def fit(game, mode, budget, minimum):
        calls.append(('fit', mode, deepcopy(budget), minimum))
    def render(prepared, **kwargs):
        calls.append(('render', kwargs))
        board = {'rows': 2, 'columns': 3, 'board_id': 'board-a', 'game_state_id': 'state-a',
                 'status': 'active', 'generation_mode': 'balanced', 'style': 'classic', 'theme': 'default',
                 'style_parameters': {'pitch_x': 10, 'pitch_y': 10, 'gap': 0}, 'boxes': {'grid': (0, 0, 30, 20)},
                 'x_edges': [0., 10., 20., 30.], 'y_edges': [0., 10., 20.],
                 'cell_states': [[0, 1, 9], [9, 9, 10]],
                 'opened_surfaces': [[True, True, False], [False, False, False]]}
        return Image.new('RGB', (30, 20)), {'mode': 'grid'}, {'boards': [board], 'size': (30, 20)}
    def capture(image, annotations, **kwargs):
        calls.append(('capture', kwargs))
        return augment_scene(image, annotations, **kwargs)
    monkeypatch.setattr(source, 'sample_scene', sample)
    monkeypatch.setattr(source, 'sample_pitch', lambda *args: ('scaled', target))
    monkeypatch.setattr(preparation, 'fit_standalone', fit)
    monkeypatch.setattr(preparation, 'measure_content', lambda *args: (30, 20))
    monkeypatch.setattr(source, 'render_prepared', render)
    monkeypatch.setattr(source, 'augment_scene', capture)
    return calls


def _unrestricted_config():
    config = GenerationConfig(normal_probability=0, random_probability=0)
    board = replace(config.sampling.board, min_effective_cell_size=None)
    return replace(config, sampling=replace(config.sampling, board=board))


def test_determinism_capture_and_board_annotations(monkeypatch):
    calls = _fake_pipeline(monkeypatch)
    config = _unrestricted_config()
    first = source.generate_source(split='val', index=5, attempt=2, config=config)
    second = source.generate_source(split='val', index=5, attempt=2, config=config)
    image, annotations, provenance = first
    assert (image.tobytes(), annotations, provenance) == (second[0].tobytes(), second[1], second[2])
    assert calls[0] == ('sample', 'grid', 'val', 'balanced')
    assert len([call for call in calls if call[0] == 'capture']) == 2
    assert calls[2] == ('render', {'details': ('scene', 'cell')})
    assert provenance['attempt_seed'] == sample_attempt_seed(config.seed, 'val', 5, 2, 'scene')
    assert image.size == (41, 27) and provenance['native_size'] == (30, 20)
    board = annotations['boards'][0]
    assert board['board_id'] == 'board-a' and board['game_state_id'] == 'state-a'
    assert board['cell_states'][0] == [0, 1, 9]
    assert board['opened_surfaces'][0] == [True, True, False]
    assert board['x_edges'] == pytest.approx([0, 41/3, 82/3, 41])
    assert board['y_edges'] == pytest.approx([0, 13.5, 27])
    assert provenance['final_pitch'] == pytest.approx((41/3, 13.5))
    assert provenance['realized_progress'] == .4


def test_shared_sampling_fitting_and_renderer(monkeypatch):
    splits = []
    def appearance(rng, *, split, faces, policy):
        splits.append(split)
        return {'appearance': {'style': 'classic'}, 'metadata': {'test': split}}
    monkeypatch.setattr(shared_scene, 'sample_appearance', appearance)
    config = GenerationConfig(normal_probability=0, random_probability=0)
    image, annotations, info = source.generate_source(split='test', index=8, attempt=0, config=config)
    board = annotations['boards'][0]
    assert splits == ['test'] and len(annotations['boards']) == 1
    assert board['generation_mode'] == 'balanced'
    assert board['x_edges'][0] == board['y_edges'][0] == 0
    assert board['x_edges'][-1] == pytest.approx(image.width)
    assert board['y_edges'][-1] == pytest.approx(image.height)
    assert len(board['cell_states']) == len(board['opened_surfaces']) == board['rows']
    assert info['native_annotations']['boards'][0]['board_id'] == board['board_id']
    assert info['native_annotations']['boards'][0]['game_state_id'] == board['game_state_id']
    for width, height in (info['native_size'], info['captured_size']):
        assert max(width, height) <= 4096 and width * height <= 12_000_000


def test_expected_rejections_and_unexpected_errors(monkeypatch):
    _fake_pipeline(monkeypatch)
    config = _unrestricted_config()
    def fail_fit(*args):
        raise PlacementError('too large')
    monkeypatch.setattr(preparation, 'fit_standalone', fail_fit)
    with pytest.raises(source.SourceRejected, match='too large') as error:
        source.generate_source(split='train', index=0, attempt=0, config=config)
    assert error.value.reason == 'source_fit'
    _fake_pipeline(monkeypatch)
    def bug(*args, **kwargs):
        raise ValueError('unexpected bug')
    monkeypatch.setattr(source, 'render_prepared', bug)
    with pytest.raises(ValueError, match='unexpected bug'):
        source.generate_source(split='train', index=0, attempt=0, config=config)


def test_incomplete_board_and_budget_rejected(monkeypatch):
    _fake_pipeline(monkeypatch)
    original = source.render_prepared
    def incomplete(*args, **kwargs):
        image, resolved, annotations = original(*args, **kwargs)
        annotations['boards'][0]['x_edges'].pop()
        return image, resolved, annotations
    monkeypatch.setattr(source, 'render_prepared', incomplete)
    with pytest.raises(source.SourceRejected, match='boundaries'):
        source.generate_source(split='train', index=0, attempt=0, config=_unrestricted_config())
    _fake_pipeline(monkeypatch, target=20.)
    config = replace(GenerationConfig(), standalone_source_budget={'max_dimension': 40, 'max_pixels': 1600})
    with pytest.raises(source.SourceRejected) as error:
        source.generate_source(split='train', index=0, attempt=0, config=config)
    assert error.value.reason == 'source_budget'


def test_capture_budget_rejection_precedes_render(monkeypatch):
    calls = _fake_pipeline(monkeypatch, target=20.)
    config = GenerationConfig(standalone_source_budget={'max_dimension': 50, 'max_pixels': 2500})
    with pytest.raises(source.SourceRejected) as error:
        source.generate_source(split='train', index=0, attempt=0, config=config)
    assert error.value.reason == 'source_budget'
    assert not any(call[0] == 'render' for call in calls)


def test_effective_cell_size_rejection_precedes_render(monkeypatch):
    from cell_recognition.dataset import source
    from cell_recognition.dataset.generation_config import GenerationConfig

    game = {'appearance': {'cell_size': 16, 'style': 'classic'}}
    request = {'mode': 'grid', 'windows': [{'type': 'minesweeper', 'content': game}]}
    monkeypatch.setattr(source, 'sample_scene', lambda *args, **kwargs: {
        'scene': request, 'capture': {'resize_factor': 0.5, 'resampling': Image.Resampling.LANCZOS,
                                      'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None}})
    monkeypatch.setattr(source, 'sample_pitch', lambda *args: ('scaled', 16.))
    monkeypatch.setattr(preparation, 'fit_standalone', lambda *args, **kwargs: None)
    monkeypatch.setattr(preparation, 'measure_content', lambda *args, **kwargs: (100, 100))
    monkeypatch.setattr(preparation, 'meets_minimum_effective_cell_size', lambda *args, **kwargs: False)
    def unexpected_render(*args, **kwargs):
        raise AssertionError('rejected source reached rendering')
    monkeypatch.setattr(source, 'render_prepared', unexpected_render)
    try:
        source.generate_source(split='train', index=0, attempt=0, config=GenerationConfig())
    except source.SourceRejected as exc:
        assert exc.reason == 'effective_cell_size'
    else:
        raise AssertionError('source was not rejected')


def test_native_path_chooses_nearest_native_pitch_and_does_not_resize(monkeypatch):
    calls = _fake_pipeline(monkeypatch)
    monkeypatch.setattr(source, 'sample_pitch', lambda *args: ('native', 10.3))
    image, annotations, provenance = source.generate_source(split='train', index=0, attempt=0, config=GenerationConfig())
    assert image.size == (30, 20)
    assert provenance['requested_scene']['windows'][0]['content']['appearance']['cell_size'] == 10
    assert provenance['pitch_sampling'] == {'path': 'native', 'requested_pitch': 10.3}
    assert provenance['final_pitch'] == (10., 10.)
    assert [call[1]['resize_factor'] for call in calls if call[0] == 'capture'] == [1.]


@pytest.mark.parametrize('style', ['microsoft', 'rounded'])
@pytest.mark.parametrize('path,target', [('native', 13.6), ('scaled', 13.6), ('scaled', 45.)])
def test_real_gapped_render_uses_full_lattice(monkeypatch, style, path, target):
    from cell_recognition.dataset.schema import build_annotation, config_fingerprint, validate_annotation
    from cell_recognition.dataset.schema import source_input_size
    config = GenerationConfig(normal_probability=0, random_probability=0)
    policy = config.sampling
    board = replace(policy.board, board_size_weights={'beginner': 1})
    gameplay = replace(policy.gameplay, progress_category_weights={'finished': 1}, finished_status_weights={'won': 1})
    appearance = replace(policy.appearance, style=replace(policy.appearance.style,
                         board_style_weights={style: 1}, appearance_mode_weights={'default': 1}))
    config = replace(config, sampling=replace(policy, board=board, gameplay=gameplay, appearance=appearance))
    monkeypatch.setattr(source, 'sample_pitch', lambda *args: (path, target))
    image, annotations, provenance = source.generate_source(split='train', index=0, attempt=0, config=config)
    annotation = build_annotation(image, annotations, provenance, split='train', sample_id='000000',
                                  config_sha256=config_fingerprint(config), attempt=0)
    validate_annotation(annotation)
    assert annotation['source']['rendering']['style_parameters']['gap'] > 0
    assert set(annotation['source']['rendering']['style_parameters']['symbol_legibility']) == {'font', 'flag', 'mine'}
    assert provenance['fitted_scene']['windows'][0]['content']['appearance']['legibility_capture_scale'] == pytest.approx(provenance['capture_transform']['actual_scale'])
    assert 'legibility_capture_scale' not in provenance['requested_scene']['windows'][0]['content']['appearance']
    width, height = source_input_size(annotation['source'])
    assert width == height and 8 <= width <= 32
    if path == 'scaled' and target > 32:
        assert width == 32


@pytest.mark.parametrize('status', ['new', 'won', 'lost'])
@pytest.mark.parametrize('glyph_mode,probability', [(None, 1.), ('safe', 0.), ('off', 1.)])
def test_normal_render_and_manifest_validation(monkeypatch, tmp_path, status, glyph_mode, probability):
    from cell_recognition.dataset.generator import _manifest
    from cell_recognition.dataset.schema import build_annotation, validate_annotation
    config = GenerationConfig(normal_probability=1, random_probability=0)
    policy = config.sampling
    board = replace(policy.board, board_size_weights={'beginner': 1})
    gameplay = replace(config.normal_gameplay,
                       progress_category_weights={'hidden' if status == 'new' else 'finished': 1},
                       finished_status_weights={'lost' if status == 'lost' else 'won': 1})
    appearance = replace(policy.appearance, style=replace(policy.appearance.style,
                         board_style_weights={'classic': 1}, appearance_mode_weights={'default': 1}))
    config = replace(config, normal_gameplay=gameplay,
                     sampling=replace(policy, board=board, appearance=appearance,
                                      legibility=LegibilityPolicy(probability, glyph_mode)))
    monkeypatch.setattr(source, 'sample_pitch', lambda *args: ('scaled', 13.6))
    image, annotations, provenance = source.generate_source(split='train', index=0, attempt=0, config=config)
    manifest = _manifest(tmp_path / 'normal', config)
    annotation = build_annotation(image, annotations, provenance, split='train', sample_id='000000',
                                  config_sha256=manifest['config_sha256'], attempt=0)
    validate_annotation(annotation, manifest=manifest)
    assert annotation['provenance']['generation_mode'] == 'normal'
    assert annotation['provenance']['mine_count'] == 10
    assert annotation['source']['status'] == status
    if status == 'new':
        assert all(value == 9 for row in annotation['source']['cell_states'] for value in row)


@pytest.mark.parametrize('probability', [0., 1.])
def test_probability_uses_actual_capture_scale(monkeypatch, probability):
    _fake_pipeline(monkeypatch)
    config = _unrestricted_config()
    config = replace(config, sampling=replace(config.sampling, legibility=LegibilityPolicy(probability)))
    _, _, provenance = source.generate_source(split='val', index=5, attempt=2, config=config)
    assert provenance['sampling']['games'][0]['symbol_legibility_enabled'] is bool(probability)
    appearance = provenance['fitted_scene']['windows'][0]['content']['appearance']
    assert appearance.get('legibility_capture_scale') == (list(provenance['capture_transform']['actual_scale']) if probability else None)


def test_source_preserves_active_request_when_renderer_wins(monkeypatch):
    _fake_pipeline(monkeypatch)
    render = source.render_prepared
    def won_render(*args, **kwargs):
        image, resolved, annotations = render(*args, **kwargs)
        board = annotations['boards'][0]
        board.update(status='won', cell_states=[[0, 1, 1], [0, 1, 10]],
                     opened_surfaces=[[True, True, True], [True, True, False]])
        return image, resolved, annotations
    monkeypatch.setattr(source, 'render_prepared', won_render)
    _, annotations, provenance = source.generate_source(split='val', index=5, attempt=2, config=_unrestricted_config())
    assert annotations['boards'][0]['status'] == 'won'
    assert provenance['requested_scene']['windows'][0]['content']['status'] == 'active'
    assert provenance['requested_progress'] == .5
    assert provenance['sampling']['games'][0]['gameplay_category'] == 'mid'
    assert provenance['realized_progress'] == 1
