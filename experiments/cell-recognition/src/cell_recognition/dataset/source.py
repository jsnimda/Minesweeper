"""Generate one complete, captured grid source for cell recognition."""
from copy import deepcopy
import math
import random

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.render import PlacementError, fit_standalone, measure_content, render_scene
from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.sampling.scene import sample_scene
from synthetic_scenes.sampling.effective_cell_size import meets_minimum_effective_cell_size

from .generation_config import GenerationConfig
from .constants import SPLITS


class SourceRejected(ValueError):
    """A sampled source cannot produce a complete usable observation."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def _within_budget(size, budget):
    return (len(size) == 2 and all(type(v) is int and 0 < v <= budget['max_dimension'] for v in size)
            and size[0] * size[1] <= budget['max_pixels'])


def _capture_size(size, factor):
    return tuple(max(1, round(axis * factor)) for axis in size)


def _board(annotations, size, expected):
    """Validate complete grid geometry and required renderer observations."""
    boards = annotations.get('boards')
    if not isinstance(boards, list) or len(boards) != 1:
        raise SourceRejected('observation', 'Expected exactly one board')
    board = boards[0]
    rows, columns = expected['rows'], expected['columns']
    if (board.get('rows'), board.get('columns')) != (rows, columns):
        raise SourceRejected('observation', 'Board dimensions do not match the request')
    if any(not isinstance(board.get(key), str) or not board[key] for key in
           ('board_id', 'game_state_id', 'generation_mode', 'status', 'style', 'theme')):
        raise SourceRejected('observation', 'Missing board identity or renderer metadata')
    if not isinstance(board.get('style_parameters'), dict):
        raise SourceRejected('observation', 'Missing renderer style parameters')
    for key in ('cell_states', 'opened_surfaces'):
        matrix = board.get(key)
        if (not isinstance(matrix, list) or len(matrix) != rows
                or any(not isinstance(row, list) or len(row) != columns for row in matrix)):
            raise SourceRejected('observation', f'Invalid {key} matrix')
    if any(type(v) is not int or not 0 <= v <= 14 for row in board['cell_states'] for v in row):
        raise SourceRejected('observation', 'Invalid visible cell state')
    if any(type(v) is not bool for row in board['opened_surfaces'] for v in row):
        raise SourceRejected('observation', 'Invalid opened surface')
    grid = board.get('boxes', {}).get('grid')
    if (not isinstance(grid, (list, tuple)) or len(grid) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in grid) or any(
            not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-7)
            for a, b in zip(grid, (0, 0, *size), strict=True))):
        raise SourceRejected('observation', 'Grid does not span the image')
    for key, count, extent in (('x_edges', columns, size[0]), ('y_edges', rows, size[1])):
        edges = board.get(key)
        if (not isinstance(edges, (list, tuple)) or len(edges) != count + 1
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in edges)
                or any(a >= b for a, b in zip(edges, edges[1:]))
                or not math.isclose(edges[0], 0, abs_tol=1e-7)
                or not math.isclose(edges[-1], extent, rel_tol=1e-9, abs_tol=1e-7)):
            raise SourceRejected('observation', f'Invalid {key} boundaries')
    return board


def generate_source(*, split, index, attempt, config):
    """Generate one attempt; return image, annotations and source provenance.

    The exporter owns bounded retries and split-level identity exclusion.
    """
    if not isinstance(config, GenerationConfig):
        raise ValueError('config must be a GenerationConfig')
    if (split not in SPLITS or type(index) is not int or index < 0
            or type(attempt) is not int or attempt < 0):
        raise ValueError('Expected a valid split and nonnegative index and attempt')
    seed = sample_attempt_seed(config.seed, split, index, attempt, 'scene')
    rng = random.Random(seed)
    sampled = sample_scene(rng, mode='grid', policy=config.sampling, split=split)
    request = sampled['scene']
    requested = deepcopy(request)
    windows = request['windows']
    if len(windows) != 1 or windows[0].get('type') != 'minesweeper':
        raise SourceRejected('observation', 'Expected one complete Minesweeper request')
    game = windows[0]['content']
    budget = config.standalone_source_budget
    factor = sampled['capture']['resize_factor']
    minimum = min(item['range'][0] for item in config.sampling.board.cell_size_distribution.values())
    try:
        fit_standalone(game, 'grid', budget, minimum)
        native_size = measure_content(game, game['appearance']['cell_size'], 'grid')
        if not _within_budget(_capture_size(native_size, factor), budget):
            # Translate the output budget into conservative native limits, then
            # let the shared fitter choose the actual renderer cell size.
            dimension = math.floor((budget['max_dimension'] - .5) / factor)
            area = math.floor(((math.sqrt(budget['max_pixels']) - .5) / factor) ** 2)
            if dimension < 1 or area < 1:
                raise PlacementError('Capture cannot fit the source budget')
            fit_standalone(game, 'grid', {'max_dimension': min(dimension, budget['max_dimension']),
                                         'max_pixels': min(area, budget['max_pixels'])}, minimum)
            native_size = measure_content(game, game['appearance']['cell_size'], 'grid')
    except PlacementError as exc:
        raise SourceRejected('source_fit', str(exc)) from exc
    if not _within_budget(native_size, budget) or not _within_budget(_capture_size(native_size, factor), budget):
        raise SourceRejected('source_budget', 'Measured source exceeds the image budget')
    if not meets_minimum_effective_cell_size(request, config.sampling.board.min_effective_cell_size, resize_factor=factor):
        raise SourceRejected('effective_cell_size', 'Effective cell size is below the minimum')
    try:
        image, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    except ValueError as exc:
        if str(exc) == 'Could not generate an active game without completing the board':
            raise SourceRejected('active_progress', str(exc)) from exc
        raise
    if image.mode != 'RGB' or image.size != native_size or not _within_budget(image.size, budget):
        raise SourceRejected('observation', 'Invalid native RGB image or measured dimensions')
    native_board = _board(annotations, image.size, game)
    native_annotations = deepcopy(annotations)
    image, annotations = augment_scene(image, annotations, **sampled['capture'])
    if image.mode != 'RGB' or not _within_budget(image.size, budget):
        raise SourceRejected('source_budget', 'Invalid captured RGB image or source budget')
    board = _board(annotations, image.size, game)
    if (board['board_id'], board['game_state_id']) != (native_board['board_id'], native_board['game_state_id']):
        raise SourceRejected('observation', 'Capture changed board identity')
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
                  'requested_progress': game['progress'],
                  'realized_progress': revealed / (game['rows'] * game['columns'] - game['mine_count'])}
    return image, annotations, provenance
