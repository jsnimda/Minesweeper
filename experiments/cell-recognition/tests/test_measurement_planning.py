"""Cell preflight matches grid geometry and enforces both canvas budgets."""
from dataclasses import replace

import pytest

from cell_recognition.dataset.sampler import BoardRequest, RejectedAttempt, plan_render
from cell_recognition.dataset.sampling_config import SamplingConfig, SourceLimits
from synthetic_scenes.minesweeper.geometry import cell_gap, measure_grid
from synthetic_scenes.render import render_scene


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def _render(request, plan):
    content = {'rows': request.rows, 'columns': request.columns, 'mine_count': request.mine_count,
               'status': request.status, 'progress': request.requested_progress, 'seed': request.game_seed,
               'elapsed_seconds': request.elapsed_seconds,
               'appearance': {**request.appearance, 'cell_size': plan.cell_size}}
    image, _, annotations = render_scene({'mode': 'grid', 'seed': request.scene_seed,
                                          'windows': [{'type': 'minesweeper', 'content': content}]},
                                         details=('cell',))
    return image, annotations['boards'][0]


def request(style):
    appearance = {'style': style, 'theme': 'blue' if style == 'windows7' else 'default', 'zoom': 1.,
                  'microsoft_gap_ratio': .4, 'rounded_gap_ratio': .35}
    return BoardRequest(sample_seed=1, game_seed=42, scene_seed=3, appearance_seed=4,
                        board_category='beginner', rows=9, columns=9, pitch_bin=0,
                        requested_pitch=20, status='new', progress_category=None,
                        requested_progress=0., mine_count=10, elapsed_seconds=0,
                        style=style, appearance_policy='shared', target_category=None,
                        requested_question_marks=0, appearance=appearance)


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_planned_grid_matches_native_renderer(style):
    config = SamplingConfig(train=1, val=0, test=0, pitch_bins=((6, 128, 1),))
    board_request = request(style)
    plan = plan_render(board_request, config)
    gaps = {'microsoft_gap_ratio': .4, 'rounded_gap_ratio': .35}
    assert plan.native_size == measure_grid(9, 9, style, plan.cell_size, **gaps)
    pitch = plan.cell_size + cell_gap(style, plan.cell_size, **gaps)
    assert plan.final_pitch == tuple(pitch * (final / native)
                                     for final, native in zip(plan.final_size, plan.native_size))
    image, board = _render(board_request, plan)
    assert image.size == plan.native_size
    assert board['requested_cell_size'] == board['resolved_cell_size'] == plan.cell_size


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_partial_palette_survives_planning_and_rendering(style):
    config = SamplingConfig(train=1, val=0, test=0, pitch_bins=((6, 128, 1),))
    board_request = request(style)
    board_request.appearance['palette_override'] = {'mine_body': '#123456'}
    plan = plan_render(board_request, config)
    _, board = _render(board_request, plan)
    parameters = board['style_parameters']
    assert parameters['palette_override'] == {'mine_body': '#123456'}
    assert parameters['effective_palette']['symbol_overrides']['mine_body'] == '#123456'
    assert board['x_edges'][-1] == plan.native_size[0]
    assert board['y_edges'][-1] == plan.native_size[1]


def test_native_and_final_sizes_respect_source_budgets():
    board_request = request('classic')
    small = SamplingConfig(train=1, val=0, test=0, pitch_bins=((6, 128, 1),),
                           limits=SourceLimits(max_width=70, max_height=70, max_pixels=4900))
    with pytest.raises(RejectedAttempt, match='native') as error:
        plan_render(board_request, small)
    assert error.value.reason == 'native_budget'
    # At nominal pitch 7, a minimum-size classic grid is 72 pixels native and
    # rescales to 63 pixels; native and final budgets are independently checked.
    normal = replace(board_request, requested_pitch=7)
    restricted = replace(small, limits=SourceLimits(max_width=72, max_height=72, max_pixels=5184))
    plan = plan_render(normal, restricted)
    assert plan.native_size == (72, 72) and plan.final_size == (63, 63)


@pytest.mark.parametrize('appearance', [{'style': 'rounded', 'zoom': 1.},
                                         {'style': 'classic', 'zoom': 1.5}])
def test_inconsistent_appearance_cannot_bypass_preflight(appearance):
    config = SamplingConfig(train=1, val=0, test=0, pitch_bins=((6, 128, 1),))
    with pytest.raises(ValueError, match='unit zoom'):
        plan_render(replace(request('classic'), appearance=appearance), config)
