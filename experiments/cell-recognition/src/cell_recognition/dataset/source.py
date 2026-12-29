"""Generate one complete, captured grid source for cell recognition."""
from copy import deepcopy
import math
import random
import json
from hashlib import sha256

import numpy as np

from synthetic_scenes.minesweeper.visual_board import generate_visual_board
from synthetic_scenes.minesweeper.board import CellState, generate_minefield, reveal_region
from synthetic_scenes.minesweeper.renderer import render_board, render_visual_board
from synthetic_scenes.sampling.board import sample_dimensions, sample_cell_size
from synthetic_scenes.sampling.appearance.appearance import sample_appearance
from synthetic_scenes.sampling.capture import sample_capture
from synthetic_scenes.sampling.game_ui import sample_game_zoom
from synthetic_scenes.sampling.legibility import sample_legibility, ensure_native_cell_size

from synthetic_scenes.pitch_capture import capture_grid
from synthetic_scenes.image_geometry import within_image_budget
from synthetic_scenes.preparation import prepare_scene, render_prepared
from synthetic_scenes.source_rejection import SourceRejected
from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.sampling.scene import sample_scene
from synthetic_scenes.sampling.legibility import apply_scene_legibility

from .generation_config import GenerationConfig
from .constants import SPLITS
from ..labels import VISIBLE_CLASSES


def _board(annotations, size, expected):
    """Validate complete grid geometry and required renderer observations."""
    boards = annotations.get('boards')
    if not isinstance(boards, list) or len(boards) != 1:
        raise SourceRejected('Expected exactly one board', reason='observation')
    board = boards[0]
    rows, columns = expected['rows'], expected['columns']
    if (board.get('rows'), board.get('columns')) != (rows, columns):
        raise SourceRejected('Board dimensions do not match the request', reason='observation')
    if any(not isinstance(board.get(key), str) or not board[key] for key in
           ('board_id', 'game_state_id', 'generation_mode', 'style', 'theme')) or (board.get('status') is None) != (board.get('generation_mode') == 'random'):
        raise SourceRejected('Missing board identity or renderer metadata', reason='observation')
    if not isinstance(board.get('style_parameters'), dict):
        raise SourceRejected('Missing renderer style parameters', reason='observation')
    for key in ('cell_states', 'opened_surfaces', 'starting_markers'):
        matrix = board.get(key)
        if (not isinstance(matrix, list) or len(matrix) != rows
                or any(not isinstance(row, list) or len(row) != columns for row in matrix)):
            raise SourceRejected(f'Invalid {key} matrix', reason='observation')
    if any(type(v) is not int or not 0 <= v < len(VISIBLE_CLASSES) for row in board['cell_states'] for v in row):
        raise SourceRejected('Invalid visible cell state', reason='observation')
    if any(type(v) is not bool for row in board['opened_surfaces'] for v in row):
        raise SourceRejected('Invalid opened surface', reason='observation')
    if any(type(mark) is not bool or (mark and state != 9)
           for row, markers in zip(board['cell_states'], board['starting_markers'], strict=True)
           for state, mark in zip(row, markers, strict=True)):
        raise SourceRejected('Invalid starting markers', reason='observation')
    grid = board.get('boxes', {}).get('grid')
    if (not isinstance(grid, (list, tuple)) or len(grid) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in grid) or any(
            not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7)
            for a, b in zip(grid, (0, 0, *size), strict=True))):
        raise SourceRejected('Grid does not span the image', reason='observation')
    for key, count, extent in (('x_edges', columns, size[0]), ('y_edges', rows, size[1])):
        edges = board.get(key)
        if (not isinstance(edges, (list, tuple)) or len(edges) != count + 1
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in edges)
                or any(a >= b for a, b in zip(edges, edges[1:]))
                or not math.isclose(edges[0], 0, abs_tol=1e-7)
                or not math.isclose(edges[-1], extent, rel_tol=1e-9, abs_tol=1e-7)):
            raise SourceRejected(f'Invalid {key} boundaries', reason='observation')
    return board


def _sample_visual_scene(rng, *, policy, split):
    board = sample_dimensions(rng, board_count=1, policy=policy.board)
    board.update(sample_cell_size(rng, policy=policy.board, rows=board['rows'], columns=board['columns']))
    board['mine_count'] = None
    appearance = sample_appearance(rng, split=split, policy=policy.appearance)
    seed = rng.getrandbits(64)
    fields = {**appearance['appearance'], 'cell_size': board['cell_size'],
              'zoom': sample_game_zoom(rng, policy=policy.game_ui)}
    content = {'rows': board['rows'], 'columns': board['columns'], 'mine_count': None,
               'status': None, 'progress': None, 'elapsed_seconds': None,
               'generation_mode': 'random', 'seed': seed, 'appearance': fields}
    scene = {'mode': 'grid', 'seed': rng.getrandbits(64), 'layout_seed': rng.getrandbits(64),
             'windows': [{'type': 'minesweeper', 'content': content}]}
    capture = sample_capture(rng, policy=policy.capture)
    metadata = {'games': [{'board': board, 'gameplay_category': None, 'generation_mode': 'random',
                           'appearance': appearance['metadata'],
                           **sample_legibility(policy.legibility)}],
                'capture': capture['metadata']}
    ensure_native_cell_size(content, metadata["games"][0], rng=rng, board_policy=policy.board)
    return {'scene': scene, 'capture': capture['parameters'], 'metadata': metadata}


def _neighborhood(state, marker, seed):
    """Build a complete local game before deriving any displayed states."""
    rng = random.Random(seed)
    center = (2, 2)
    target = CellState(state)
    lost = target in (CellState.MINE, CellState.EXPLODED_MINE, CellState.WRONG_FLAG, CellState.FLAG_ON_MINE)
    on_mine = target in (CellState.MINE, CellState.EXPLODED_MINE, CellState.FLAG_ON_MINE)
    if 1 <= target <= 8:
        board = generate_minefield(5, 5, max(state, rng.randint(3, 7)), rng,
                                   target_number=state, target_position=center)
    else:
        # Condition the layout on the target before revealing or marking cells.
        for _ in range(128):
            board = generate_minefield(5, 5, rng.randint(3, 7), rng)
            if (board[center] == -1) == on_mine and (target != CellState.REVEALED_EMPTY or board[center] == 0):
                break
        else:
            raise SourceRejected("Unable to condition local minefield", reason="observation")
    revealed = np.zeros_like(board, dtype=bool)
    flags = revealed.copy()
    questions = revealed.copy()
    markers = revealed.copy()
    triggered = None
    status = "lost" if lost else "active"
    if marker:
        status = "new"
        markers[center] = True
    elif target == CellState.REVEALED_EMPTY:
        revealed = reveal_region(board, *center)
    else:
        # Positive clues can be opened independently without a zero flood.
        revealed = (board > 0) & (np.random.default_rng(seed).random(board.shape) < 0.45)
        revealed[center] = 1 <= target <= 8
        if not revealed.any():
            candidates = [i for i in np.flatnonzero(board > 0) if i != 12]
            revealed.flat[rng.choice(candidates)] = True
        flags[center] = target in (CellState.FLAG, CellState.WRONG_FLAG, CellState.FLAG_ON_MINE)
        questions[center] = target == CellState.QUESTION_MARK
        if lost:
            triggered = center if target == CellState.EXPLODED_MINE else divmod(
                int(rng.choice([i for i in np.flatnonzero(board == -1) if i != 12])), 5)
    if np.all(revealed | (board == -1)):
        status = "won"
        flags = board == -1
    return dict(board=board, status=status, revealed=revealed, flags=flags, question_marks=questions,
                starting_markers=markers, triggered_mine=triggered, seed=seed, generation_mode="neighborhood")


def generate_source(*, split, index, attempt, config, target_state=None, target_pitch=None,
                    target_marker=False):
    """Generate one attempt; return image, annotations and source provenance.

    The exporter owns bounded retries and split-level identity exclusion.
    Atlas requests render a single target inside a fresh visual neighborhood.
    """
    if not isinstance(config, GenerationConfig):
        raise ValueError('config must be a GenerationConfig')
    if target_state is not None and (split != 'train' or type(target_state) is not int
                                     or not 0 <= target_state < len(VISIBLE_CLASSES)):
        raise ValueError('Expected a canonical training target')
    if type(target_marker) is not bool or (target_marker and target_state != VISIBLE_CLASSES.index("hidden")):
        raise ValueError('Starting markers require a hidden target')
    if (split not in SPLITS or type(index) is not int or index < 0
            or type(attempt) is not int or attempt < 0):
        raise ValueError('Expected a valid split and nonnegative index and attempt')
    stream = 'content-atlas' if target_state is not None else 'scene'
    seed = sample_attempt_seed(config.seed, split, index, attempt, stream)
    rng = random.Random(seed)
    policy = config.sampling
    random_mode = target_state is not None or config.sample_mode(rng) == 'random'
    sampled = (_sample_visual_scene(rng, policy=policy, split=split) if random_mode else
               sample_scene(rng, mode='grid', policy=policy, split=split))
    request = sampled['scene']
    windows = request['windows']
    if len(windows) != 1 or windows[0].get('type') != 'minesweeper':
        raise SourceRejected('Expected one complete Minesweeper request', reason='observation')
    game = windows[0]['content']
    appearance = game['appearance']
    if target_state is not None:
        # Sample native size under the original board constraints before cropping
        # the request to an interior target with two rings of context.
        if target_state == 15 and appearance['style'] != 'windows7':
            raise SourceRejected('Flag on mine requires Windows 7', reason='style')
        game.update(rows=5, columns=5)
    requested = deepcopy(request)
    budget = config.standalone_source_budget
    try:
        prepared = prepare_scene(request, capture_parameters=sampled['capture'],
                                 minimum_cell_size=None,
                                 minimum_fit_size=policy.board.min_native_cell_size, sampling_metadata=sampled["metadata"], board_policy=policy.board,
                                 native_budget=budget, capture_enabled=False)
    except SourceRejected as exc:
        if exc.reason == 'placement':
            raise SourceRejected(str(exc), reason='source_fit') from exc
        raise
    native_size = prepared.native_size
    neighborhood = None
    if target_state is not None:
        neighborhood = _neighborhood(target_state, target_marker, game["seed"])
        identity = sha256(f"{game['seed']}:{target_state}:{target_marker}".encode()).hexdigest()
    elif random_mode:
        cells = generate_visual_board(game['rows'], game['columns'], style=appearance['style'], seed=game['seed'])
        identity = sha256(json.dumps(list(cells.cells.shape)).encode('ascii') + cells.cells.tobytes() + cells.starting_markers.tobytes()).hexdigest()

    def render_native(scales):
        nonlocal resolved, native_board, native_annotations
        apply_scene_legibility(request, sampled['metadata'], scales, pitch_scale=scales)
        if random_mode:
            if neighborhood is None:
                result, rendered = render_visual_board(cells, **appearance)
                rendered.update(status=None, generation_mode="random")
            else:
                result, rendered = render_board(neighborhood, **appearance)
            rendered.update(board_id="board-" + identity, game_state_id="state-" + identity)
            updated = {'boards': [rendered], 'size': result.size}
            resolved = deepcopy(request)
            resolved['layout'] = [{'index': 0, 'cell_size': appearance['cell_size'], 'content_size': result.size}]
        else:
            result, resolved, updated = render_prepared(prepared, details=('scene', 'cell'))
        if result.mode != 'RGB' or result.size != native_size or not within_image_budget(result.size, budget):
            raise SourceRejected('Invalid native RGB image or measured dimensions', reason='observation')
        native_board = _board(updated, result.size, game)
        native_annotations = deepcopy(updated)
        return result, updated

    resolved = native_board = native_annotations = None
    image, annotations = render_native((1., 1.))
    image, annotations, target = capture_grid(
        image, annotations, rng=rng, policy=policy, sampled=sampled, budget=budget,
        target_pitch=target_pitch,
        rerender=render_native if 'legibility_capture_scale' in appearance else None)
    if image.mode != 'RGB' or not within_image_budget(image.size, budget):
        raise SourceRejected('Invalid captured RGB image or source budget', reason='source_budget')
    board = annotations['boards'][0]
    # Avoid a floating-point overshoot at a mathematically exact raster boundary.
    for axis, extent in zip(('x_edges', 'y_edges'), image.size, strict=True):
        if math.isclose(board[axis][-1], extent, rel_tol=0, abs_tol=1e-9):
            board[axis][-1] = float(extent)
    if (board['board_id'], board['game_state_id']) != (native_board['board_id'], native_board['game_state_id']):
        raise SourceRejected('Capture changed board identity', reason='observation')
    capture = deepcopy(annotations['augmentations'][-1])
    sx, sy = capture['actual_scale']
    parameters = native_board['style_parameters']
    pitch = (parameters['pitch_x'] * sx, parameters['pitch_y'] * sy)
    revealed = sum(0 <= state <= 8 for row in board['cell_states'] for state in row)
    provenance = {'split': split, 'scene_mode': 'grid', 'attempt_seed': seed,
                  'requested_scene': requested, 'fitted_scene': deepcopy(request),
                  'resolved_scene': resolved, 'sampling': sampled['metadata'],
                  'capture_parameters': sampled['capture'], 'capture_transform': capture,
                  'native_size': native_size, 'captured_size': image.size,
                  'native_annotations': native_annotations, 'final_pitch': pitch,
                  'pitch_sampling': {'requested_pitch': target},
                  'requested_progress': game['progress'],
                  'realized_progress': None if random_mode else revealed / (game['rows'] * game['columns'] - game['mine_count'])}
    return image, annotations, provenance
