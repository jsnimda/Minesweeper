"""Generate one complete, captured grid source for cell recognition."""
from copy import deepcopy
import math
import random
import json
from hashlib import sha256

from synthetic_scenes.minesweeper.visual_board import generate_visual_board
from synthetic_scenes.minesweeper.renderer import render_visual_board
from synthetic_scenes.sampling.board import sample_dimensions, sample_cell_size
from synthetic_scenes.sampling.appearance.appearance import sample_appearance
from synthetic_scenes.sampling.capture import sample_capture
from synthetic_scenes.sampling.game_ui import sample_game_zoom
from synthetic_scenes.sampling.legibility import legibility_enabled

from synthetic_scenes.minesweeper.geometry import cell_gap
from .pitch import sample_pitch, padded_size, capture_factor
from .pitch_capture import pad_grid

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.image_geometry import within_image_budget, capture_size
from synthetic_scenes.preparation import prepare_scene, render_prepared
from synthetic_scenes.source_rejection import SourceRejected
from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.sampling.scene import sample_scene
from synthetic_scenes.sampling.legibility import apply_scene_legibility
from synthetic_scenes.sampling.capture import resolve_downsampling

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
    for key in ('cell_states', 'opened_surfaces'):
        matrix = board.get(key)
        if (not isinstance(matrix, list) or len(matrix) != rows
                or any(not isinstance(row, list) or len(row) != columns for row in matrix)):
            raise SourceRejected(f'Invalid {key} matrix', reason='observation')
    if any(type(v) is not int or not 0 <= v < len(VISIBLE_CLASSES) for row in board['cell_states'] for v in row):
        raise SourceRejected('Invalid visible cell state', reason='observation')
    if any(type(v) is not bool for row in board['opened_surfaces'] for v in row):
        raise SourceRejected('Invalid opened surface', reason='observation')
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
                           'symbol_legibility_enabled': legibility_enabled(policy.legibility, seed)}],
                'capture': capture['metadata']}
    return {'scene': scene, 'capture': capture['parameters'], 'metadata': metadata}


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
    if config.random_probability:
        draw = rng.random()
        random_mode = draw < config.random_probability
        policy = config.normal_policy() if draw >= config.random_probability and draw < config.random_probability + config.normal_probability else config.sampling
    else:
        random_mode = False
        policy = config.sample_policy(rng)
    sampled = (_sample_visual_scene(rng, policy=policy, split=split) if random_mode else
               sample_scene(rng, mode='grid', policy=policy, split=split))
    request = sampled['scene']
    windows = request['windows']
    if len(windows) != 1 or windows[0].get('type') != 'minesweeper':
        raise SourceRejected('Expected one complete Minesweeper request', reason='observation')
    game = windows[0]['content']
    path, target = sample_pitch(rng, config.native_probability, config.pitch_distribution)
    appearance = game['appearance']
    gaps = {key: appearance[key] for key in ('microsoft_gap_ratio', 'rounded_gap_ratio') if key in appearance}
    if path == 'native':
        candidates = [(n, name) for name, entry in config.sampling.board.cell_size_distribution.items()
                      if entry['weight'] > 0 for n in range(entry['range'][0], entry['range'][1] + 1)]
        size, category = min(candidates, key=lambda item: abs(item[0] + cell_gap(appearance['style'], item[0], **gaps) - target))
        appearance['cell_size'] = size
        sampled['metadata']['games'][0]['board'].update(cell_size=size, cell_size_category=category)
    requested = deepcopy(request)
    budget = config.standalone_source_budget
    minimum = min(item['range'][0] for item in config.sampling.board.cell_size_distribution.values())
    try:
        prepared = prepare_scene(request, capture_parameters=sampled['capture'],
                                 minimum_cell_size=config.sampling.board.min_effective_cell_size,
                                 minimum_fit_size=minimum, native_budget=budget, capture_enabled=False)
    except SourceRejected as exc:
        if exc.reason == 'placement':
            raise SourceRejected(str(exc), reason='source_fit') from exc
        raise
    native_size = prepared.native_size
    body = appearance['cell_size']
    gap = cell_gap(appearance['style'], body, **gaps)
    size = padded_size(native_size, gap)
    factor = capture_factor(path, target, body + gap, size)
    captured_size = capture_size(size, factor)
    if not within_image_budget(size, budget) or not within_image_budget(captured_size, budget):
        raise SourceRejected('Padded or captured source exceeds image budget', reason='source_budget')
    minimum_body = config.sampling.board.min_effective_cell_size
    if minimum_body is not None and any(body * after / before < minimum_body
                                        for before, after in zip(size, captured_size, strict=True)):
        raise SourceRejected('Effective cell body is below the configured minimum', reason='effective_cell_size')
    scale = [after / before for before, after in zip(size, captured_size, strict=True)]
    apply_scene_legibility(request, sampled['metadata'], scale)
    if random_mode:
        cells = generate_visual_board(game['rows'], game['columns'], style=appearance['style'], seed=game['seed'])
        image, board = render_visual_board(cells, **appearance)
        identity = sha256(json.dumps(list(cells.shape)).encode('ascii') + cells.tobytes()).hexdigest()
        board.update(board_id='board-' + identity, game_state_id='state-' + identity,
                     status=None, generation_mode='random')
        annotations = {'boards': [board], 'size': image.size}
        resolved = deepcopy(request)
        resolved['layout'] = [{'index': 0, 'cell_size': appearance['cell_size'], 'content_size': image.size}]
    else:
        image, resolved, annotations = render_prepared(prepared, details=('scene', 'cell'))
    if image.mode != 'RGB' or image.size != native_size or not within_image_budget(image.size, budget):
        raise SourceRejected('Invalid native RGB image or measured dimensions', reason='observation')
    native_board = _board(annotations, image.size, game)
    native_annotations = deepcopy(annotations)
    params = native_board['style_parameters']
    if (params['gap'] != gap or params['pitch_x'] != body + gap or params['pitch_y'] != body + gap):
        raise SourceRejected('Renderer pitch differs from measured source', reason='observation')
    background = None
    if gap:
        from synthetic_scenes.minesweeper.styles import microsoft, rounded
        module = {'microsoft': microsoft, 'rounded': rounded}[native_board['style']]
        palette = params.get('effective_palette', {}).get('surfaces')
        color = int(module.background_color(palette=palette))
        background = tuple((color >> shift) & 255 for shift in (16, 8, 0))
    image, annotations = pad_grid(image, annotations, background=background)
    sampled['capture']['resize_factor'] = factor
    sampled['metadata']['capture']['resize_factor'] = factor
    method = resolve_downsampling(rng, sampled['capture']['resampling'],
                                  scale=min(after / before for before, after in zip(size, captured_size, strict=True)),
                                  downsampling_weights=config.sampling.capture.downsampling_weights)
    sampled['capture']['resampling'] = method
    sampled['metadata']['capture']['resampling'] = method.name
    image, annotations = augment_scene(image, annotations, **sampled['capture'])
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
                  'pitch_sampling': {'path': path, 'requested_pitch': target},
                  'requested_progress': game['progress'],
                  'realized_progress': None if random_mode else revealed / (game['rows'] * game['columns'] - game['mine_count'])}
    return image, annotations, provenance
