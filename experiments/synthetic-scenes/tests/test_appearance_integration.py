"""Deterministic rendering with concrete appearance inputs."""
import random

import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.renderer import render_board

STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


@pytest.mark.parametrize('style', STYLES)

@pytest.mark.usefixtures("prepared_fonts")

def test_renderer_does_not_sample_appearance_or_consume_global_randomness(style, monkeypatch):
    from synthetic_scenes.sampling_next.appearance import appearance

    monkeypatch.setattr(appearance, "sample_appearance", lambda *args, **kwargs: pytest.fail("appearance sampled"))
    game = generate_game(rows=3, columns=3, mine_count=1, status='new', seed=5)
    state = random.getstate()
    options = {'style': style, 'cell_size': 20, 'palette_override': {'question_mark': '#123456'}}
    first, first_meta = render_board(game, **options)
    second, second_meta = render_board(game, **options)
    assert first.tobytes() == second.tobytes() and first_meta == second_meta
    assert random.getstate() == state
