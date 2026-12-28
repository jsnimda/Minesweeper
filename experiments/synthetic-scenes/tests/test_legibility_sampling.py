from copy import deepcopy
import random

import pytest

from synthetic_scenes.dataset_statistics import legibility_categories
from synthetic_scenes.sampling.legibility import apply_scene_legibility, sample_legibility
from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy


def test_obsolete_activation_rejected():
    for key in ('probability', 'glyph_requires_symbol_activation'):
        with pytest.raises(TypeError):
            LegibilityPolicy(**{key: 1})
        data = SamplingPolicy().to_dict()
        data['legibility'][key] = 1
        with pytest.raises(ValueError):
            SamplingPolicy.from_dict(data)


@pytest.mark.parametrize('policy', [LegibilityPolicy(), LegibilityPolicy.safe(),
                                    LegibilityPolicy(None, None, None)])
def test_shared_sampler_requirements_and_capture_assignment(policy):
    pytest.importorskip("skia")
    from synthetic_scenes.sampling.scene import sample_scene
    policy = SamplingPolicy(appearance={'style': {'appearance_mode_weights': {'default': 1}}},
                            board={'board_count_weights': {2: 1}}, legibility=policy)
    rng = random.Random(11)
    result = sample_scene(rng, mode='desktop', policy=policy, split='val')
    other = random.Random(11)
    off = sample_scene(other, mode='desktop', policy=SamplingPolicy(appearance=policy.appearance,
                       board=policy.board, legibility=LegibilityPolicy(None, None, None)), split='val')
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
        assert 'symbol_legibility_enabled' not in sampled
        for key, value in sample_legibility(policy.legibility).items():
            assert sampled[key] == value
            assert game['appearance'].pop(key, None) == value
        if policy.legibility.min_glyph_height is not None:
            assert game['appearance'].pop('legibility_capture_scale') == [.75, .8]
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


def test_capture_assignment_uses_sampled_minima():
    scene = {'windows': [
        {'type': 'minesweeper', 'content': {'appearance': {'cell_size': 10}}},
        {'type': 'browser'},
        {'type': 'minesweeper', 'content': {'appearance': {'cell_size': 12}}},
    ]}
    metadata = {'games': [{'min_flag_size': (3, 5)}, {'min_flag_size': None}]}
    before = deepcopy(metadata)
    apply_scene_legibility(scene, metadata, (.8, .9))
    assert scene['windows'][0]['content']['appearance'] == {'cell_size': 10, 'min_flag_size': (3, 5), 'legibility_capture_scale': [.8, .9]}
    assert scene['windows'][2]['content']['appearance'] == {'cell_size': 12}
    assert metadata == before
    metadata["games"][0] = sample_legibility(LegibilityPolicy(None, None, None))
    apply_scene_legibility(scene, metadata, (1., 1.))
    assert scene["windows"][0]["content"]["appearance"] == {"cell_size": 10}


@pytest.mark.parametrize("height", [8., 5., None, 9.])
@pytest.mark.parametrize("flag", [None, (3, 5)])
def test_independent_glyph_policy(height, flag):
    policy = SamplingPolicy(legibility={"min_flag_size": flag, "min_glyph_height": height, "min_mine_size": None})
    assert SamplingPolicy.from_dict(policy.to_dict()) == policy
    sampled = sample_legibility(policy.legibility)
    appearance = {}
    scene = {"windows": [{"type": "minesweeper", "content": {"appearance": appearance}}]}
    apply_scene_legibility(scene, {"games": [sampled]}, (.5, .5))
    assert appearance.get("minimum_glyph_height") == height
    assert ("legibility_capture_scale" in appearance) == (height is not None or flag is not None)


@pytest.mark.parametrize("height", [0, -1, True, float("nan"), float("inf"), "8"])
def test_invalid_glyph_height(height):
    with pytest.raises(ValueError, match="min_glyph_height"):
        LegibilityPolicy(min_glyph_height=height)


def test_preset_glyph_thresholds_and_default():
    assert LegibilityPolicy.safe().min_glyph_height == 8.
    assert LegibilityPolicy.extended().min_glyph_height == 5.
    assert sample_legibility(LegibilityPolicy())["minimum_glyph_height"] == 5.


def test_symbol_presets_and_custom_roundtrip():
    import json

    safe = LegibilityPolicy.safe()
    assert (safe.min_flag_size, safe.min_mine_size) == ((5, 7), (7, 7))
    for policy in (LegibilityPolicy(), LegibilityPolicy.extended()):
        assert (policy.min_flag_size, policy.min_mine_size) == ((3, 5), (5, 5))
    custom = SamplingPolicy(legibility=LegibilityPolicy.safe(min_flag_size=(6, 8), min_mine_size=(8, 9)))
    assert SamplingPolicy.from_dict(json.loads(json.dumps(custom.to_dict()))) == custom
    legacy = custom.to_dict()
    del legacy["legibility"]["min_flag_size"]
    with pytest.raises(ValueError):
        SamplingPolicy.from_dict(legacy)
    del legacy["legibility"]["min_mine_size"]
    with pytest.raises(ValueError):
        SamplingPolicy.from_dict(legacy)


@pytest.mark.parametrize("size", [(0, 5), (3, -1), (True, 5), (3.5, 5), [5]])
def test_invalid_symbol_size(size):
    with pytest.raises(ValueError):
        LegibilityPolicy(min_mine_size=size)
