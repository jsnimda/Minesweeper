"""Sample scenes and games for the phase dataset."""
import math
from random import Random

from synthetic_scenes.sampling.minesweeper.appearance_sampling import resolve_appearance_policy, sample_appearance
from synthetic_scenes.sampling import (
    PROGRESS_POLICY, choose as _choice, sample_desktop, sample_elapsed, sample_mine_count,
    sample_progress, sample_scale as _sample_scale,
)

from .sampling_config import DESKTOP_APPEARANCE, NEUTRAL_SCALE, SOURCE_CELL_SIZE

LARGE_BOARD_CELL_THRESHOLD = 900
DESKTOP_BOARD_AREA_LIMIT = 700
SOURCE_DESKTOP_SIZE = (1600, 1000)
GEOMETRY_PROGRESS = {**PROGRESS_POLICY, "finished_status": {"won": 1, "lost": 1}}
SOURCE_APPLICATION_PROBABILITY = .45
SOURCE_APPLICATIONS = ('spreadsheet', 'sudoku', 'browser', 'other_puzzle')
NEGATIVE_APPLICATIONS = ('browser', 'file_manager', 'document_editor', 'settings')
HARD_NEGATIVE_APPLICATIONS = ('spreadsheet', 'sudoku', 'other_puzzle')
COMPLETE_BOARD_CANDIDATES = ((9, 9, 5.), (16, 16, 5.), (16, 30, 5.), (5, 5, .5), (6, 8, .5))
PARTIAL_STANDARD_BOARDS = ((9, 9), (16, 16), (16, 30))
PARTIAL_STANDARD_PROBABILITY = .4
BOARD_DIMENSION_RANGE = (5, 100)
COMPLETE_MARGIN_PIXELS = 30
COMPLETE_RANDOM_CANDIDATES = 5
COMPLETE_RANDOM_WEIGHT = 1.
PARTIAL_EXTRA_CELLS = 2
PARTIAL_ROW_EXTENSION = (4, 25)
PARTIAL_COLUMN_EXTENSION = (4, 35)


def _game(rng, category, pitch, size, *, coverage_exploration_fraction=.12,
          coverage_preference_exponent=1.5, game_zoom=None, appearance_policy=None, split="train", faces=None):
    # Conditioning board size on category prevents infeasible samples from
    # silently changing the requested pitch. Typical sizes are preferred.
    cw, ch = size[0] / pitch, size[1] / pitch
    if category == 'complete':
        max_cols, max_rows = int((size[0] - COMPLETE_MARGIN_PIXELS) / pitch), int((size[1] - COMPLETE_MARGIN_PIXELS) / pitch)
        candidates = [(r, c, weight) for r, c, weight in COMPLETE_BOARD_CANDIDATES
            if r <= max_rows and c <= max_cols]
        minimum, maximum = BOARD_DIMENSION_RANGE
        if max_rows >= minimum and max_cols >= minimum:
            for _ in range(COMPLETE_RANDOM_CANDIDATES):
                candidates.append((rng.randint(minimum, min(maximum, max_rows)), rng.randint(minimum, min(maximum, max_cols)), COMPLETE_RANDOM_WEIGHT))
        if not candidates:
            raise ValueError('complete board does not fit requested pitch')
        explore = rng.random() < coverage_exploration_fraction
        weights = [weight * (1. if explore else ((r * c * pitch * pitch) / (size[0] * size[1])) ** coverage_preference_exponent)
                   for r, c, weight in candidates]
        rows, columns, _ = rng.choices(candidates, weights=weights, k=1)[0]
    else:
        minimum, maximum = BOARD_DIMENSION_RANGE
        min_rows, min_cols = max(minimum, math.ceil(ch) + PARTIAL_EXTRA_CELLS), max(minimum, math.ceil(cw) + PARTIAL_EXTRA_CELLS)
        if max(min_rows, min_cols) > maximum:
            raise ValueError('partial crop requires board larger than renderer policy')
        standards = [(r, c) for r, c in PARTIAL_STANDARD_BOARDS if r >= min_rows and c >= min_cols]
        if standards and rng.random() < PARTIAL_STANDARD_PROBABILITY:
            rows, columns = rng.choice(standards)
        else:
            rows = rng.randint(min_rows, min(maximum, min_rows + rng.randint(*PARTIAL_ROW_EXTENSION)))
            columns = rng.randint(min_cols, min(maximum, min_cols + rng.randint(*PARTIAL_COLUMN_EXTENSION)))
    cell_size = rng.randint(*SOURCE_CELL_SIZE['large' if rows * columns > LARGE_BOARD_CELL_THRESHOLD else 'normal'])
    progress_kind, status, progress = sample_progress(rng, GEOMETRY_PROGRESS)
    zoom = _sample_scale(rng, NEUTRAL_SCALE if game_zoom is None else game_zoom)
    policy = resolve_appearance_policy() if appearance_policy is None else appearance_policy
    appearance = sample_appearance(Random(rng.getrandbits(64)), policy, split=split,
                                   cell_size=cell_size, zoom=zoom, faces=faces)
    return {'rows': rows, 'columns': columns, 'mine_count': sample_mine_count(rng, rows, columns),
            'status': status, 'progress': progress, 'seed': rng.getrandbits(64),
            'elapsed_seconds': sample_elapsed(rng, status), 'appearance': appearance}, progress_kind


def _desktop(rng, desktop_appearance=None):
    return sample_desktop(rng, DESKTOP_APPEARANCE if desktop_appearance is None else desktop_appearance)


def _scene(rng, game, negative_kind=None, desktop_fraction=.8, *, display_scale=None, desktop_appearance=None):
    seed = rng.getrandbits(64)
    if game is not None and (game['rows'] * game['columns'] > DESKTOP_BOARD_AREA_LIMIT or rng.random() >= desktop_fraction):
        return {'mode': 'game', 'seed': seed, 'windows': [{'type': 'minesweeper', 'content': game}]}
    windows = []
    if negative_kind is not None:
        kind = rng.choice(HARD_NEGATIVE_APPLICATIONS) if negative_kind == 'hard_negative' else rng.choice(NEGATIVE_APPLICATIONS)
        windows.append({'type': kind, 'seed': rng.getrandbits(64)})
    else:
        windows.append({'type': 'minesweeper', 'content': game})
        if rng.random() < SOURCE_APPLICATION_PROBABILITY:
            windows.append({'type': rng.choice(SOURCE_APPLICATIONS), 'seed': rng.getrandbits(64)})
    scale = _sample_scale(rng, NEUTRAL_SCALE if display_scale is None else display_scale)
    return {'mode': 'desktop', 'seed': seed, 'layout_seed': rng.getrandbits(64),
            'screen': {'width': SOURCE_DESKTOP_SIZE[0], 'height': SOURCE_DESKTOP_SIZE[1], 'scale': scale}, 'desktop': _desktop(rng, desktop_appearance),
            'wallpaper': {'category': 'procedural', 'seed': rng.getrandbits(64)}, 'windows': windows}


