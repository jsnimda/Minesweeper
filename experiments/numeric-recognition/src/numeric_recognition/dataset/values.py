"""Controlled values chosen in displayed sequence space, then realized as games."""
from functools import lru_cache
import math

import numpy as np

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import displayed_elapsed
from synthetic_scenes.sampling.utils import choose
from synthetic_scenes.source_rejection import SourceRejected
from .generation_config import STYLES, COMPONENTS

COUNTER_WEIGHTS = {(0, 0): 5, (1, 9): 15, (10, 99): 25, (100, 999): 25,
                   (1000, 2500): 10, (-9, -1): 8, (-99, -10): 8, (-999, -100): 4}
TIMER_WEIGHTS = {(0, 0): 5, (1, 9): 10, (10, 59): 20, (60, 99): 10,
                 (100, 999): 40, (1000, 3599): 10, (3600, 35999): 5}
CAPPED_TIMER_WEIGHTS = {(0, 0): 5, (1, 9): 10, (10, 59): 20, (60, 99): 10,
                        (100, 998): 53, (999, 35999): 2}
SEQUENCE_WEIGHTS = {'ordinary': 70, 'repeated': 20, 'boundary': 10}


def expected_text(style, component, value):
    """Selection helper only; exported labels always come from renderer annotations."""
    if style not in STYLES or component not in COMPONENTS or type(value) is not int:
        raise ValueError('Invalid numeric display value')
    if component == 'mine_counter':
        return str(value).zfill(3) if style == 'classic' else str(value)
    if value < 0:
        raise ValueError('Negative elapsed time')
    value = displayed_elapsed(style, value)
    if style in ('microsoft', 'rounded'):
        minutes, seconds = divmod(value, 60)
        return f'{minutes}:{seconds:02d}'
    return str(value).zfill(3) if style in ('classic', 'flat') else str(value)


@lru_cache(maxsize=None)
def repeated_values(style, component):
    # Cap enumeration for saturated styles; otherwise 999 would dominate.
    values = range(-999, 2501) if component == 'mine_counter' else range(
        1000 if style in ('google', 'windows7') else 36000)
    groups = {digit: [] for digit in '0123456789'}
    for value in values:
        text = expected_text(style, component, value)
        for digit in groups:
            if digit * 2 in text:
                groups[digit].append(value)
    return tuple(tuple(groups[digit]) for digit in groups)


def sample_controlled_value(rng, style, component):
    mode = choose(rng, SEQUENCE_WEIGHTS)
    if mode == 'repeated':
        value = rng.choice(rng.choice(repeated_values(style, component)))
    elif mode == 'boundary':
        if component == 'mine_counter':
            value = rng.choice((0, 1, 9, 10, 11, 98, 99, 100, 101, 999, 1000, 2500,
                                -1, -9, -10, -11, -99, -100, -999))
        elif style in ('google', 'windows7'):
            value = rng.choice((0, 1, 9, 10, 59, 60, 99, 100, 998, 999, 1000))
        else:
            value = rng.choice((0, 1, 9, 10, 59, 60, 61, 99, 100, 599, 600, 999,
                                1000, 3599, 3600, 35999))
    else:
        weights = (COUNTER_WEIGHTS if component == 'mine_counter' else CAPPED_TIMER_WEIGHTS
                   if style in ('google', 'windows7') else TIMER_WEIGHTS)
        value = rng.randint(*choose(rng, weights))
    return value, mode


def controlled_game(content, component, value, rng):
    """Create a normal game with the requested display value; flags stay covered."""
    rows, columns = content['rows'], content['columns']
    mines = content['mine_count']
    elapsed = content['elapsed_seconds']
    status, progress = content['status'], content['progress']
    if component == 'timer':
        elapsed = value
        if status == 'new' and elapsed > 0:
            status, progress = 'active', .15
    else:
        # Large counters require real boards, not synthetic display overrides.
        required = max(81, math.ceil(max(value, 0) / .4), math.ceil(max(-value, 0) / .5))
        if rows * columns < required:
            side = math.ceil(math.sqrt(required))
            rows = columns = side
            mines = max(1, round(required * .2))
        mines = max(mines, value, 1)
        mines = min(mines, rows * columns - 2)
        status, progress = 'active', rng.uniform(.03, .12)
        elapsed = max(1, elapsed)
    settings = dict(rows=rows, columns=columns, mine_count=mines, status=status,
                    progress=progress, seed=content['seed'], elapsed_seconds=elapsed,
                    gameplay_options=content.get('gameplay_options'))
    try:
        game = generate_game(**settings)
    except ValueError as exc:
        if 'Could not generate an active game' not in str(exc):
            raise
        raise SourceRejected(str(exc), reason='gameplay') from exc
    if component == 'mine_counter':
        flags = mines - value
        positions = np.flatnonzero(~game['revealed']).tolist()
        if not 0 <= flags <= len(positions):
            raise SourceRejected('Not enough covered cells for target counter', reason='gameplay')
        game.pop('question_marks', None)
        game['flags'].fill(False)
        game['flags'].flat[rng.sample(positions, flags)] = True
    return game, settings
