"""Shared policy sampling contracts, independent of rendering."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes import sampling


def test_choice_uses_explicit_order_and_caller_rng():
    weights = {'a': 1, 'b': 3}
    first, reference = random.Random(51), random.Random(51)
    actual = sampling.choose(first, weights, keys=('b', 'a'))
    assert actual == reference.choices(('b', 'a'), weights=(3, 1), k=1)[0]
    assert first.getstate() == reference.getstate()
    assert weights == {'a': 1, 'b': 3}


@pytest.mark.parametrize('weights', [None, {}, {'a': -1}, {'a': True}, {'a': float('nan')}, {'a': 0}])
def test_invalid_choice_weights(weights):
    with pytest.raises(ValueError):
        sampling.choose(random.Random(0), weights)


def test_typed_weights_rejects_collisions_after_conversion():
    with pytest.raises(ValueError, match='duplicate'):
        sampling.typed_weights({9007199254740992.0: 1, '9007199254740993': 1}, float)
    assert sampling.typed_weights({'true': 2, 'false': 1}, bool) == {True: 2, False: 1}
    assert sampling.typed_weights({'1.0': 1, '0.75': 2}, float) == {1.0: 1, .75: 2}
    with pytest.raises(ValueError):
        sampling.typed_weights({'1': 1}, float)


def test_scale_ignores_zero_weights_without_consuming_a_draw():
    rng = random.Random(11)
    state = rng.getstate()
    weights = {1.: 0, 1.5: 2}
    assert sampling.sample_scale(rng, weights) == 1.5
    assert rng.getstate() == state and weights == {1.: 0, 1.5: 2}
    with pytest.raises(ValueError):
        sampling.sample_scale(rng, {1.: 0})


def test_dimensions_and_mines_respect_bounds_and_rng():
    rng, reference = random.Random(8), random.Random(8)
    dimensions = sampling.sample_dimensions(rng, (4, 9), (8, 12))
    assert dimensions == (reference.randint(4, 9), reference.randint(8, 12))
    expected = max(1, min(dimensions[0] * dimensions[1] - 1,
                          round(dimensions[0] * dimensions[1] * reference.uniform(.2, .3))))
    assert sampling.sample_mine_count(rng, *dimensions, (.2, .3)) == expected
    assert rng.getstate() == reference.getstate()


@pytest.mark.parametrize('rows,columns,density', [
    (0, 4, (.1, .2)), (True, 4, (.1, .2)), (1, 1, (.1, .2)),
    (4, 4, (0, .2)), (4, 4, (.3, .2)), (4, 4, (float('nan'), .2)),
])
def test_invalid_mine_policy(rows, columns, density):
    with pytest.raises(ValueError):
        sampling.sample_mine_count(random.Random(0), rows, columns, density)


def test_board_groups_support_fixed_and_ranged_sizes_without_mutation():
    groups = {'fixed': {'weight': 1, 'size': (4, 7), 'mines': 5}}
    before = deepcopy(groups)
    assert sampling.sample_board(random.Random(1), groups, (.1, .2)) == (4, 7, 5)
    assert groups == before
    groups = {'custom': {'weight': 1, 'rows': (3, 3), 'columns': (4, 4)}}
    assert sampling.sample_board(random.Random(1), groups, (.25, .25)) == (3, 4, 3)
    with pytest.raises(ValueError):
        sampling.sample_board(random.Random(1), {'bad': {'weight': 1, 'size': (1, 1), 'mines': 0}}, (.1, .2))


@pytest.mark.parametrize('category,status,expected', [
    ('hidden', 'new', 0.), ('early', 'active', .15),
    ('finished', 'won', 1.), ('finished', 'lost', .8),
])
def test_progress_policy_and_elapsed(category, status, expected):
    policy = deepcopy(sampling.PROGRESS_POLICY)
    policy['game_progress'] = {category: 1}
    policy['finished_status'] = {status if status in ('won', 'lost') else 'won': 1}
    policy['progress_range']['early'] = (.15, .15)
    policy['lost_progress_range'] = (.8, .8)
    before = deepcopy(policy)
    assert sampling.sample_progress(random.Random(3), policy) == (category, status, expected)
    assert sampling.sample_elapsed(random.Random(3), status, (17, 17)) == (0 if status == 'new' else 17)
    assert policy == before


def test_invalid_ranges_are_rejected_before_drawing():
    rng = random.Random(2)
    state = rng.getstate()
    with pytest.raises(ValueError):
        sampling.sample_dimensions(rng, (1, 2), (3, 2))
    with pytest.raises(ValueError):
        sampling.sample_elapsed(rng, 'new', (3, 2))
    policy = deepcopy(sampling.PROGRESS_POLICY)
    policy['progress_range']['late'] = (0, float('inf'))
    with pytest.raises(ValueError):
        sampling.sample_progress(rng, policy)
    assert rng.getstate() == state


def test_target_and_marker_policy_and_impossible_status():
    options = dict(targeted_fraction=.5, new_fraction=.5, target_weights={'number_8': 1},
                   marker_probability={'active': 1, 'lost': 0}, marker_range=(2, 2))
    before = deepcopy(options)
    assert sampling.sample_target_and_markers(random.Random(4), 'active', **options) == ('number_8', 2)
    assert sampling.sample_target_and_markers(random.Random(4), 'new', **options) == (None, 0)
    assert options == before
    options.update(targeted_fraction=0, new_fraction=1)
    with pytest.raises(ValueError):
        sampling.sample_target_and_markers(random.Random(4), 'active', **options)


def test_desktop_obeys_selected_policy_and_does_not_mutate_it():
    policy = deepcopy(sampling.DESKTOP_APPEARANCE)
    policy['shell'] = {'dock': 1}
    policy['shell_styles']['dock'] = {'classic': 1}
    policy['color_scheme']['classic'] = {'dark': 1}
    policy['visibility']['show_dock'] = 1
    policy['visibility']['show_status_bar'] = 0
    policy['dock_height'] = {'custom': {'weight': 1, 'range': (83, 83)}}
    before = deepcopy(policy)
    rng = random.Random(21)
    first = sampling.sample_desktop(rng, policy)
    assert first == sampling.sample_desktop(random.Random(21), policy)
    assert (first['shell'], first['style'], first['color_scheme']) == ('dock', 'classic', 'dark')
    assert first['show_dock'] and not first['show_status_bar'] and first['dock_height'] == 83
    assert policy == before


def test_desktop_rejects_invalid_unselected_accent_policy():
    accents = {'custom_accent': {'modern': {True: 1}, 'classic': {False: -1}},
               'accent_saturation': (.2, .8), 'accent_lightness': (.2, .8)}
    rng = random.Random(1)
    state = rng.getstate()
    with pytest.raises(ValueError):
        sampling.sample_desktop(rng, sampling.DESKTOP_APPEARANCE, accents=accents)
    assert rng.getstate() == state
