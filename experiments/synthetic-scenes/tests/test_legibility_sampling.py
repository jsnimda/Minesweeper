from copy import deepcopy
import random

import pytest

from synthetic_scenes.dataset_statistics import legibility_categories
from synthetic_scenes.sampling.legibility import apply_scene_legibility, legibility_enabled
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy


@pytest.mark.parametrize('value', [-.01, 1.01, float('nan'), float('inf'), True, '0.5', None])
def test_invalid_probability(value):
    with pytest.raises(ValueError, match='legibility probability'):
        LegibilityPolicy(value)


def test_deterministic_board_level_probability():
    rng = random.Random(41)
    seeds = [rng.getrandbits(64) for _ in range(1000)]
    state = rng.getstate()
    outcomes = [legibility_enabled(LegibilityPolicy(.5), seed) for seed in seeds]
    assert 450 <= sum(outcomes) <= 550
    assert outcomes == [legibility_enabled(LegibilityPolicy(.5), seed) for seed in seeds]
    assert not any(legibility_enabled(LegibilityPolicy(0), seed) for seed in seeds)
    assert all(legibility_enabled(LegibilityPolicy(1), seed) for seed in seeds)
    assert rng.getstate() == state


@pytest.mark.parametrize('probability', [0., .5, 1.])
def test_shared_sampler_decision_and_capture_assignment(probability):
    pytest.importorskip("skia")
    from synthetic_scenes.sampling.scene import sample_scene
    policy = SamplingPolicy(appearance={'style': {'appearance_mode_weights': {'default': 1}}},
                            board={'board_count_weights': {2: 1}}, legibility={'probability': probability})
    rng = random.Random(11)
    result = sample_scene(rng, mode='desktop', policy=policy, split='val')
    other = random.Random(11)
    off = sample_scene(other, mode='desktop', policy=SamplingPolicy(appearance=policy.appearance,
                       board=policy.board, legibility=LegibilityPolicy(0.)), split='val')
    assert rng.getstate() == other.getstate()
    assert result['scene'] == off['scene']
    assert result['capture'] == off['capture']
    assert SamplingPolicy.from_dict(policy.to_dict()) == policy
    scene, metadata = result['scene'], result['metadata']
    expected = deepcopy(scene)
    decisions = deepcopy(metadata)
    apply_scene_legibility(scene, metadata, (.75, .8))
    assert metadata == decisions
    games = [w['content'] for w in scene['windows'] if w['type'] == 'minesweeper']
    for game, sampled in zip(games, metadata['games'], strict=True):
        enabled = legibility_enabled(policy.legibility, game['seed'])
        assert sampled['symbol_legibility_enabled'] is enabled
        if enabled:
            assert game['appearance'].pop('minimum_glyph_height') == 5.
            assert game['appearance'].pop('legibility_capture_scale') == [.75, .8]
        else:
            assert 'legibility_capture_scale' not in game['appearance']
    assert scene == expected


def test_no_boards_and_statistics():
    metadata = {'games': []}
    apply_scene_legibility({'windows': [{'type': 'browser'}]}, metadata, (1., 1.))
    assert metadata == {'games': []}
    assert legibility_categories({}, {}) == {}
    assert legibility_categories({'symbol_legibility_enabled': False}, {}) == {
        'symbol_legibility_enabled': 'no', 'symbol_legibility_enlarged': 'no'}
    for multiplier in (1., 1.5):
        categories = legibility_categories({'symbol_legibility_enabled': True}, {'symbol_legibility': {
            'font': {'multiplier': multiplier, 'minimum_met': True}}})
        assert categories['symbol_legibility_enabled'] == 'yes'
        assert categories['symbol_legibility_enlarged'] == ('yes' if multiplier > 1 else 'no')
        assert categories['font_legibility'] == 'minimum met'


def test_capture_assignment_uses_sampled_activation_only():
    scene = {'windows': [
        {'type': 'minesweeper', 'content': {'appearance': {'cell_size': 10}}},
        {'type': 'browser'},
        {'type': 'minesweeper', 'content': {'appearance': {'cell_size': 12}}},
    ]}
    metadata = {'games': [{'symbol_legibility_enabled': True}, {'symbol_legibility_enabled': False}]}
    before = deepcopy(metadata)
    apply_scene_legibility(scene, metadata, (.8, .9))
    assert scene['windows'][0]['content']['appearance'] == {'cell_size': 10, 'legibility_capture_scale': [.8, .9]}
    assert scene['windows'][2]['content']['appearance'] == {'cell_size': 12}
    assert metadata == before


@pytest.mark.parametrize("mode,height", [("safe", 8.), ("extended", 5.), ("off", None)])
@pytest.mark.parametrize("probability", [0., 1.])
def test_independent_glyph_policy(mode, height, probability):
    from synthetic_scenes.sampling.legibility import sample_legibility

    policy = SamplingPolicy(legibility={"probability": probability, "glyph_mode": mode})
    assert SamplingPolicy.from_dict(policy.to_dict()) == policy
    sampled = sample_legibility(policy.legibility, 1)
    appearance = {}
    scene = {"windows": [{"type": "minesweeper", "content": {"appearance": appearance}}]}
    apply_scene_legibility(scene, {"games": [sampled]}, (.5, .5))
    assert appearance.get("minimum_glyph_height") == height
    assert ("legibility_capture_scale" in appearance) == bool(probability)


def test_invalid_glyph_mode():
    with pytest.raises(ValueError, match="glyph_mode"):
        LegibilityPolicy(glyph_mode="unknown")
