"""Integrated appearance policy, serialization, and deterministic rendering."""
from copy import deepcopy
import json
import random

import pytest

from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.renderer import render_board
from synthetic_scenes.provenance import canonical_fingerprint


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def available_faces():
    return {family: (False, True) for categories in FONT_FAMILIES.values()
            for families in categories.values() for family in families}


@pytest.mark.parametrize('style', STYLES)
def test_full_policy_roundtrip_preserves_seeded_appearance(style):
    options = {'board_style_weights': {style: 1}, 'board_color_mode_weights': {'default': 1},
        'font_category_weights': {'sans_serif': 1}, 'independent_flag_probability': 1.,
        'flag_design_weights': {'waving': 1}, 'region_padding_mode_weights': {'custom': 1},
        'region_padding_scale_range': (1.2, 1.2),
        'overrides': {'palette_override': {'mine_body': '#123456'}}}
    before = deepcopy(options)
    policy = sampling.resolve_appearance_policy(options)
    restored = sampling.resolve_appearance_policy(json.loads(json.dumps(policy, sort_keys=True)))
    assert canonical_fingerprint(policy) == canonical_fingerprint(restored)
    first, second = random.Random(123), random.Random(123)
    state = random.getstate()
    result = sampling.sample_appearance(first, policy, split='train', cell_size=24, faces=available_faces())
    assert result == sampling.sample_appearance(second, restored, split='train', cell_size=24, faces=available_faces())
    assert first.getstate() == second.getstate() and random.getstate() == state
    assert options == before and result['style'] == style and result['flag_design'] == 'waving'
    assert result['palette_override']['mine_body'] == '#123456'
    assert 'covered' not in result['palette_override'] and 'revealed' not in result['palette_override']
    assert result['region_padding_scale'] == (1. if style in ('google', 'flat') else 1.2)


def test_palette_object_is_resolved_to_serializable_detached_data():
    palette = BoardPalette(mine_body='#123456')
    policy = sampling.resolve_appearance_policy({'overrides': {'palette_override': palette}})
    assert policy['overrides']['palette_override'] == {'mine_body': '#123456'}
    assert json.loads(json.dumps(policy))['overrides']['palette_override'] == {'mine_body': '#123456'}


def test_invalid_concrete_surface_override_is_rejected_even_for_disabled_style():
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy({'board_style_weights': {'classic': 1},
                                            'overrides': {'rounded_gap_ratio': 0}})


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_renderer_does_not_sample_appearance_or_consume_global_randomness(style, monkeypatch):
    monkeypatch.setattr(sampling, 'sample_appearance', lambda *args, **kwargs: pytest.fail('appearance sampled'))
    game = generate_game(rows=3, columns=3, mine_count=1, status='new', seed=5)
    state = random.getstate()
    options = {'style': style, 'cell_size': 20, 'palette_override': {'question_mark': '#123456'}}
    first, first_meta = render_board(game, **options)
    second, second_meta = render_board(game, **options)
    assert first.tobytes() == second.tobytes() and first_meta == second_meta
    assert random.getstate() == state
