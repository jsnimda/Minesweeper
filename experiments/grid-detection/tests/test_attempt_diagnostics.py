"""Detection attempt instrumentation at existing failure boundaries."""
import json
from copy import deepcopy
from grid_detection.dataset import generator
from synthetic_scenes.render import PlacementError, plan_game_windows


def game(seed):
    return {'rows': 5, 'columns': 5, 'mine_count': 3, 'status': 'new', 'progress': 0., 'seed': seed,
            'appearance': {'style': 'classic', 'theme': 'default', 'cell_size': 16, 'zoom': 1.}}


def scene():
    return {'mode': 'desktop', 'seed': 4, 'layout_seed': 6,
            'screen': {'width': 800, 'height': 600, 'scale': 1.},
            'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
            'wallpaper': {'category': 'procedural', 'seed': 7},
            'windows': [{'type': 'minesweeper', 'content': game(10)}, {'type': 'minesweeper', 'content': game(11)}]}


def prepare_scene(request, prepared):
    games = [(i, window['content']) for i, window in enumerate(request['windows'])
             if window['type'] == 'minesweeper']
    logical = {}
    screen = request['screen']
    plan = plan_game_windows(games, (screen['width'], screen['height']), request['desktop'],
                             request['layout_seed'], screen['scale'], prepared_games=logical)
    prepared.update(generated_games=logical, window_plan=plan)
    return request


def test_rejected_multiboard_scene_then_success_no_extra_render(monkeypatch, tmp_path, prepared_fonts):
    seen = []; renders = []
    def sample(seed, *, sampling_metadata, prepared, **kwargs):
        seen.append(seed)
        games = [game(10), game(11)]
        sampling_metadata['sampled_cell_sizes'] = [16, 16]
        sampling_metadata['games'] = [{'board': {'branch': 'variable'}, 'appearance': {'appearance_mode': 'default'}, 'gameplay_category': 'hidden'} for _ in games]
        sampling_metadata['capture'] = {}
        sampling_metadata['resolution_group'] = 'retro'
        sampling_metadata['attempt'] = {'scene_mode': 'desktop', 'game_count': 2, 'resolution_group': 'retro',
            'screen_width': 800, 'screen_height': 600, 'display_scale': 1., 'shell': 'taskbar',
            'desktop_style': 'modern', 'color_scheme': 'light', 'boards': games}
        if len(seen) == 1: raise PlacementError('precheck')
        return prepare_scene(deepcopy(scene()), prepared)
    render = generator.render_scene
    def capture(*args, **kwargs):
        renders.append(1)
        return render(*args, **kwargs)
    monkeypatch.setattr(generator, 'sample_scene', sample)
    monkeypatch.setattr(generator, 'render_scene', capture)
    excluded = tmp_path / 'excluded.json'; excluded.write_text('[]')
    task = {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': False, 'mode': 'render'}
    output = generator._generate_one(task)
    diagnostics = output['attempt_diagnostics'].result()
    assert len(seen) == 2 and len(renders) == 1 and output['record']['attempt'] == 1
    timing = output['timing']
    assert timing['completed_unix_ns'] > 0 and timing['processing_seconds'] >= 0
    assert set(timing['phases_seconds']) == {'sampling', 'rendering', 'capture', 'export'}
    assert all(value >= 0 for value in timing['phases_seconds'].values())
    assert timing['elapsed_seconds'] is None
    assert diagnostics['attempted'] == 2 and diagnostics['accepted'] == diagnostics['rejected'] == 1
    assert diagnostics['board_observations'] == 4
    assert diagnostics['by']['resolution_group']['retro']['rejected'] == 1
    assert diagnostics['boards_by_containing_attempt_outcome']['game_zoom']['1.0']['rejected'] == 2
    assert diagnostics['rejection_reasons'] == {'placement_retries': 1}
    assert diagnostics['fitting_observations']['desktop_precheck_rejected_yes'] == 1
    assert diagnostics['boards_by_containing_attempt_outcome']['board_branch']['variable']['rejected'] == 2


def test_incomplete_attempt_fields_are_not_invented():
    fields, boards = generator._attempt_observations({'attempt': {'scene_mode': 'desktop'}}, None)
    assert fields['scene_mode'] == 'desktop' and fields['display_scale'] is None
    assert fields['game_count'] is None and boards == []


def test_missing_sampled_cell_size_is_unavailable():
    request = {'mode': 'game', 'windows': [{'type': 'minesweeper', 'content': game(10)}]}
    _, boards = generator._attempt_observations({}, request)
    assert len(boards) == 1 and boards[0]['sampled_cell_size'] is None


def test_attempt_finalization_failure_keeps_dataset_incomplete(monkeypatch, tmp_path):
    import pytest
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {'source': {'commit': 'kept'}})
    def fail(*args, **kwargs): raise RuntimeError('attempt finalization failed')
    monkeypatch.setattr(generator, 'summaries', fail)
    with pytest.raises(RuntimeError, match='attempt finalization failed'):
        generator.generate_dataset(tmp_path / 'dataset', train=0, val=0, progress=False)
    config = json.loads((tmp_path / 'dataset' / 'config.json').read_text())
    assert config['status'] == 'incomplete' and config['provenance']['source']['commit'] == 'kept'


def test_negative_desktop_has_no_board_observations(monkeypatch, tmp_path, prepared_fonts):
    negative = scene(); negative['windows'] = []
    def sample(seed, *, sampling_metadata, **kwargs):
        sampling_metadata['sampled_cell_sizes'] = []
        sampling_metadata['games'] = []
        sampling_metadata['capture'] = {}
        sampling_metadata['resolution_group'] = 'retro'
        return deepcopy(negative)
    monkeypatch.setattr(generator, 'sample_scene', sample)
    excluded = tmp_path / 'excluded.json'; excluded.write_text('[]')
    task = {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': False, 'mode': 'render'}
    output = generator._generate_one(task)
    diagnostics = output['attempt_diagnostics'].result()
    assert diagnostics['attempted'] == diagnostics['accepted'] == 1
    assert diagnostics['rejected'] == diagnostics['board_observations'] == 0
    assert diagnostics['by']['composition']['negative']['accepted'] == 1
    assert diagnostics['attempts_per_sample']['first_attempt'] == 1


def test_split_exclusion_retries_without_changing_attempt_seeds(monkeypatch, tmp_path, prepared_fonts):
    first = scene()
    second = scene()
    for index, window in enumerate(second['windows']):
        window['content']['seed'] = 300 + index
    _, _, annotations = generator.render_scene(first, details=('scene',), wallpaper_assets={})
    excluded = tmp_path / 'excluded.json'
    excluded.write_text(json.dumps([annotations['boards'][0]['board_id']]))
    calls = []
    def sample(seed, *, sampling_metadata, prepared, **kwargs):
        calls.append(seed)
        sampling_metadata.update(sampled_cell_sizes=[16, 16], capture={}, games=[
            {'board': {'branch': 'variable'}, 'gameplay_category': 'hidden',
             'appearance': {'appearance_mode': 'default'}} for _ in range(2)])
        return prepare_scene(deepcopy(first if len(calls) == 1 else second), prepared)
    monkeypatch.setattr(generator, 'sample_scene', sample)
    task = {'split': 'val', 'index': 2, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'scene_details': False, 'augment': False, 'mode': 'render'}
    output = generator._generate_one(task)
    assert calls == ['42:val:2:0:scene', '42:val:2:1:scene']
    assert output['retries']['minefield_overlap_retries'] == 1
    assert annotations['boards'][0]['board_id'] not in output['record']['board_ids']
    assert output['attempt_diagnostics'].result()['rejection_reasons'] == {'minefield_overlap_retries': 1}
