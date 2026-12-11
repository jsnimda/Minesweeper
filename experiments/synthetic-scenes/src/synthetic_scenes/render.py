"""Render descriptive scene dictionaries without applying dataset sampling policy.

Coordinates in returned annotations are half-open image-space xyxy boxes.
"""
from .image_geometry import within_image_budget

from collections.abc import Collection
from copy import deepcopy
from hashlib import sha256
import importlib
import json
import random
import sys

from PIL import Image, ImageColor
import skia

from .assets.wallpapers.getters import get_wallpapers
from .coordinates import transform_board
from .desktop_rendering.generic_window import window_geometry, window_size
from .image_conversion import image_to_pillow, pillow_to_image
from .desktop_rendering.screenshot import WindowLayer, _work_area, compose_screenshot
from .minesweeper import defaults as minesweeper_defaults
from .minesweeper.board import CellState, generate_game, get_visible_cells
from .minesweeper.geometry import displayed_elapsed, measure_grid, measure_game_region
from .minesweeper.renderer import render_board, render_game_region
from .wallpaper import render_procedural_wallpaper, sample_procedural_subtype
from .schema import SceneAnnotations, SceneSpec, ResolvedScene

APPLICATIONS = {
    'browser', 'file_manager', 'spreadsheet', 'document_editor', 'presentation',
    'code_editor', 'terminal', 'calculator', 'settings', 'sudoku', 'other_puzzle',
    'media_viewer',
}


class PlacementError(ValueError):
    """A valid scene could not be packed into the desktop work area."""


def _drawing_scale(zoom, display_scale):
    # Underflow still represents a positive scale and reaches both drawing minima.
    return max(sys.float_info.min, zoom * display_scale)


def _wallpaper_source(path):
    # Inspect headers with Pillow, retaining its RGB conversion for assets whose
    # native decoding could change color, alpha, or orientation semantics.
    with Image.open(path) as source:
        dimensions = source.size
        special = (source.mode not in ('RGB', 'L') or 'transparency' in source.info
                   or bool(source.info.get('icc_profile'))
                   or source.getexif().get(274, 1) != 1)
        if not special:
            try:
                image = skia.Image.open(str(path))
                if (image is not None and image.isOpaque()
                        and (image.width(), image.height()) == dimensions):
                    raster = image.makeRasterImage()
                    if raster is not None:
                        return raster
            except (OSError, RuntimeError, ValueError):
                pass
        return pillow_to_image(source.convert('RGB'))


def _wallpaper_contain_size(source, target):
    w, h = source
    tw, th = target
    if w / h > tw / th:
        return tw, round(h / w * tw)
    if w / h < tw / th:
        return round(w / h * th), th
    return target


def _wallpaper_draw(canvas, image, box, target, position, path):
    x0, y0, x1, y1 = box
    sx, sy = target[0] / (x1 - x0), target[1] / (y1 - y0)
    x, y = position
    if sx == sy == 1 and x0 == y0 == 0 and target == (image.width(), image.height()):
        canvas.drawImage(image, x, y)
        return
    if min(sx, sy) < 0.5:
        try:
            mip = image.withDefaultMipmaps()
            if mip is None:
                raise RuntimeError('Mipmap construction failed')
            sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
            image = mip
        except (AttributeError, RuntimeError, TypeError, ValueError):
            # Retain antialiasing when this Skia build cannot construct mipmaps.
            with Image.open(path) as source:
                resized = source.convert('RGB').resize(target, Image.Resampling.LANCZOS, box=box)
            canvas.drawImage(pillow_to_image(resized), x, y)
            return
    else:
        sampling = skia.SamplingOptions(skia.FilterMode.kLinear)
    canvas.save()
    canvas.clipRect(skia.Rect.MakeXYWH(x, y, *target))
    dst = skia.Rect.MakeXYWH(x - x0 * sx, y - y0 * sy, image.width() * sx, image.height() * sy)
    canvas.drawImageRect(image, dst, sampling)
    canvas.restore()


def _wallpaper(size, spec, assets=None):
    rng = random.Random(spec['seed'])
    category = spec['category']
    if category == 'procedural':
        subtype = spec.get('subtype') or sample_procedural_subtype(rng)
        return render_procedural_wallpaper(size, rng, subtype, native=True), {'category': category, 'subtype': subtype, 'seed': spec['seed']}
    paths = get_wallpapers(category) if assets is None else assets[category]
    if not paths:
        raise FileNotFoundError(f'No wallpaper assets for {category}')
    path = rng.choice(paths)
    placement = spec.get('placement', 'cover')
    source = _wallpaper_source(path)
    w, h = source.width(), source.height()
    box = (0, 0, w, h)
    position = (0, 0)
    if placement == 'cover':
        ratio = size[0] / size[1]
        if w / h > ratio:
            cw, ch = h * ratio, h
        else:
            cw, ch = w, w / ratio
        x, y = (w - cw) / 2, (h - ch) / 2
        box = (x, y, x + cw, y + ch)
        target = size
        actual = {'size': size}
    elif placement == 'fit':
        target = _wallpaper_contain_size((w, h), size)
        position = ((size[0] - target[0]) // 2, (size[1] - target[1]) // 2)
        color = spec.get('background_color', '#202020')
        actual = {'size': target, 'position': position, 'background_color': color}
    elif placement == 'repeat':
        tile_size = tuple(spec.get('tile_size') or (max(1, size[0]//3), max(1, round(h * (size[0]//3) / w))))
        if min(tile_size) < 1:
            raise ValueError('Tile size must be positive')
        target = _wallpaper_contain_size((w, h), tile_size)
        actual = {'tile_size': target}
    else:
        raise ValueError(f'Unknown wallpaper placement: {placement}')
    if min(target) < 1:
        raise ValueError('Wallpaper resize dimensions must be positive')
    surface = skia.Surface(*size)
    canvas = surface.getCanvas()
    if placement == 'fit':
        rgb = ImageColor.getcolor(color, 'RGB') if isinstance(color, str) else color
        canvas.clear(skia.ColorSetRGB(*rgb[:3]))
    if placement == 'repeat':
        tile_surface = skia.Surface(*target)
        _wallpaper_draw(tile_surface.getCanvas(), source, box, target, (0, 0), path)
        tile = tile_surface.makeImageSnapshot()
        for y in range(0, size[1], target[1]):
            for x in range(0, size[0], target[0]):
                canvas.drawImage(tile, x, y)
    else:
        _wallpaper_draw(canvas, source, box, target, position, path)
    return surface.makeImageSnapshot(), {'category': category, 'seed': spec['seed'], 'asset': str(path), 'placement': placement, **actual}


def game_from_content(spec):
    """Generate the exact logical game used for both layout and rendering."""
    return generate_game(
        rows=spec['rows'], columns=spec['columns'],
        mine_count=spec['mine_count'], status=spec['status'],
        progress=spec['progress'], seed=spec['seed'],
        elapsed_seconds=spec.get('elapsed_seconds', 0),
        mode=spec.get('generation_mode', 'normal'),
        target_number=spec.get('target_number'),
        question_mark_count=spec.get('question_mark_count', 0),
        question_mark_limit=spec.get('question_mark_limit', 0),
    )


def _counter(game):
    return int((game['board'] == -1).sum() - game['flags'].sum())


def measure_content(spec, cell, mode, *, remaining=None, display_scale=1.0, elapsed=None):
    """Measure the grid or complete game using its effective rendering options."""
    if mode not in ('grid', 'game'):
        raise ValueError(f'Unknown content mode: {mode}')
    appearance = spec['appearance']
    args = (spec['rows'], spec['columns'], appearance.get('style', minesweeper_defaults.STYLE), cell,
            _drawing_scale(appearance.get('zoom', minesweeper_defaults.ZOOM), display_scale))
    gaps = {key: appearance[key] for key in ('microsoft_gap_ratio', 'rounded_gap_ratio') if key in appearance}
    if mode == 'grid':
        return measure_grid(*args, **gaps)
    if remaining is None:
        game = game_from_content(spec)
        remaining = _counter(game)
        if elapsed is None:
            elapsed = game['elapsed_seconds']
    if elapsed is None:
        elapsed = spec.get('elapsed_seconds', 0)
    return measure_game_region(
        *args, **gaps, remaining=remaining,
        elapsed=displayed_elapsed(appearance.get('style', minesweeper_defaults.STYLE), elapsed),
        region_padding_scale=appearance.get('region_padding_scale'),
        numeric_appearance=appearance.get('numeric_appearance'))


def fit_standalone(spec, mode, budget, minimum, *, generated_game=None):
    """Reduce only the base cell size; return the game used to measure it, if any."""
    appearance = spec['appearance']
    if mode not in ('grid', 'game'):
        raise ValueError(f'Unknown content mode: {mode}')
    requested = appearance.get('cell_size', minesweeper_defaults.CELL_SIZE)
    if mode == 'game' and spec['seed'] is None:
        raise ValueError('Standalone fitting requires a reproducible game seed')
    game = (generated_game if generated_game is not None else game_from_content(spec)) if mode == 'game' else None
    remaining = _counter(game) if game is not None else 0
    for cell in range(requested, min(requested, minimum) - 1, -1):
        try:
            width, height = measure_content(spec, cell, mode, remaining=remaining,
                                            elapsed=game['elapsed_seconds'] if game is not None else None)
        except OverflowError:
            continue
        if within_image_budget((width, height), budget):
            if cell != requested or 'cell_size' in appearance:
                appearance['cell_size'] = cell
            return game
    raise PlacementError('Board exceeds standalone image budget at minimum cell size')


def _feasible_window_positions(work_area, width, height, placed_boxes):
    """Return disjoint inclusive rectangles of feasible integer top-left positions."""
    left, top, right, bottom = work_area
    if width > right - left or height > bottom - top:
        return []
    regions = [(left, top, right - width, bottom - height)]
    for x1, y1, x2, y2 in placed_boxes:
        forbidden = (x1 - width + 1, y1 - height + 1, x2 - 1, y2 - 1)
        remaining = []
        for a, b, c, d in regions:
            lo_x, lo_y = max(a, forbidden[0]), max(b, forbidden[1])
            hi_x, hi_y = min(c, forbidden[2]), min(d, forbidden[3])
            if lo_x > hi_x or lo_y > hi_y:
                remaining.append((a, b, c, d))
                continue
            if a < lo_x:
                remaining.append((a, b, lo_x - 1, d))
            if hi_x < c:
                remaining.append((hi_x + 1, b, c, d))
            if b < lo_y:
                remaining.append((lo_x, b, hi_x, lo_y - 1))
            if hi_y < d:
                remaining.append((lo_x, hi_y + 1, hi_x, d))
        regions = remaining
        if not regions:
            break
    return regions


def _sample_window_position(work_area, width, height, placed_boxes, rng):
    """Draw uniformly from all feasible integer positions, or return None."""
    regions = _feasible_window_positions(work_area, width, height, placed_boxes)
    counts = [(x2 - x1 + 1) * (y2 - y1 + 1) for x1, y1, x2, y2 in regions]
    total = sum(counts)
    if not total:
        return None
    offset = rng.randrange(total)
    for (x1, y1, x2, _), count in zip(regions, counts):
        if offset < count:
            row, column = divmod(offset, x2 - x1 + 1)
            return x1 + column, y1 + row
        offset -= count
    raise AssertionError('feasible position count mismatch')


def plan_game_windows(games, size, desktop, seed, scale=1.0, *, generated_games=None, prepared_games=None):
    """Measure and pack complete game windows within the desktop work area.

    Return per-window positions and effective cell sizes, or raise PlacementError.
    If provided, prepared_games receives the logical games used for measurement.
    """
    try:
        left, top, right, bottom = _work_area(size, desktop, scale)
    except OverflowError:
        raise PlacementError('Display scale leaves no usable work area') from None
    if right <= left or bottom <= top:
        raise PlacementError('Display scale leaves no usable work area')
    rng = random.Random(seed)
    games = tuple(games)
    if generated_games is None and any(spec['seed'] is None for _, spec in games):
        raise ValueError('Desktop preflight requires reproducible game seeds or generated games')
    logical_games = {index: generated_games[index] if generated_games is not None else game_from_content(spec)
                     for index, spec in games}
    if prepared_games is not None:
        prepared_games.update(logical_games)
    counters = {index: _counter(game) for index, game in logical_games.items()}
    work_width, work_height = right - left, bottom - top

    def measure(index, spec, cell):
        try:
            game = logical_games[index]
            content_size = measure_content(spec, cell, 'game', remaining=counters[index],
                                           elapsed=game['elapsed_seconds'], display_scale=scale)
            return window_size(content_size, style=desktop['style'], scale=scale)
        except OverflowError:
            raise PlacementError('Scaled game cannot fit the work area') from None
        except ValueError as exc:
            if str(exc) == 'zoom must be a positive finite number':
                raise PlacementError('Scaled game cannot fit the work area') from None
            raise

    items = []
    for index, spec in games:
        requested = spec.get('appearance', {}).get('cell_size', minesweeper_defaults.CELL_SIZE)
        if requested < 8:
            raise ValueError('cell_size must be at least 8')
        minimum = min(12, requested)
        cell = requested
        while True:
            w, h = measure(index, spec, cell)
            if w <= work_width and h <= work_height:
                break
            if cell == minimum:
                raise PlacementError('Could not fit Minesweeper windows in the work area')
            cell -= 1
        items.append((index, spec, w, h, cell, minimum))

    while True:
        ordered = sorted(items, key=lambda item: item[2] * item[3], reverse=True)
        if sum(item[2] * item[3] for item in items) <= work_width * work_height:
            for _ in range(3):
                placed = []
                for index, _, w, h, cell, _ in ordered:
                    position = _sample_window_position(
                        (left, top, right, bottom), w, h,
                        [entry['box'] for entry in placed], rng)
                    if position is None:
                        break
                    x, y = position
                    placed.append({'index': index, 'box': (x, y, x+w, y+h), 'cell_size': cell})
                if len(placed) == len(items):
                    return {entry['index']: entry for entry in placed}
        eligible = [item for item in items if item[4] > item[5]]
        if not eligible:
            break
        selected = rng.choices(eligible, weights=[item[2] * item[3] for item in eligible], k=1)[0]
        index, spec, _, _, cell, minimum = selected
        cell -= 1
        w, h = measure(index, spec, cell)
        items[items.index(selected)] = (index, spec, w, h, cell, minimum)
    raise PlacementError('Could not fit Minesweeper windows in the work area')


def render_scene(specification: dict, *, details=(), wallpaper_assets=None,
                 generated_games=None, window_plan=None) -> tuple[Image.Image, ResolvedScene, SceneAnnotations]:
    """Return ``image, resolved_scene, annotations`` for a scene dictionary.

    Required keys are mode, seed and windows. Desktop scenes also require screen
    (width/height), desktop (shell/style/color_scheme) and wallpaper. Each game
    window has type='minesweeper' and a content dictionary containing rows,
    columns, mine_count, status, progress, seed and appearance. Other windows
    have a supported application type and an independent seed.

    `details` independently enables requested scene layout, cell metadata,
    and mine positions. Invalid requests raise Pydantic ValidationError; a
    valid desktop that cannot be packed raises PlacementError. The requested
    scene is copied into the resolved result only when 'scene' is selected.
    Internal callers may pass generated_games and window_plan from preflight for
    this exact specification, keyed by indices into its windows list.

    Game generation defaults to normal. Set generation_mode='balanced' for
    balanced games, or set generation_mode='targeted' and
    target_number=1..8 for an active, won, or lost game to guarantee that the
    designated number is visible. Progress is approximate and the mine count is
    preserved. Invalid fields raise ValidationError; infeasible target boards
    raise ValueError. Board annotations include generation_mode, target_number,
    and the board-relative target_position.
    Set question_mark_count on active or lost games to request an exact number
    of covered question marks. Infeasible counts raise ValueError. Use
    question_mark_limit for up to that many eligible markers instead.
    """
    if isinstance(details, (str, bytes)) or not isinstance(details, Collection):
        raise ValueError('details must be a collection of detail names')
    if any(not isinstance(name, str) for name in details):
        raise ValueError('detail names must be strings')
    details = frozenset(details)
    unknown = details - {'scene', 'cell', 'mine'}
    if unknown:
        raise ValueError(f'Unsupported details: {sorted(unknown)}')
    scene_details = 'scene' in details
    cell_details = 'cell' in details
    mine_details = 'mine' in details
    # Validate without serializing: omitted keys and explicit None retain their
    # original rendering meaning, and the caller's dictionary is not modified.
    SceneSpec.model_validate(specification, context={'wallpaper_assets': wallpaper_assets})
    mode = specification['mode']
    windows = specification['windows']
    if mode not in ('desktop', 'game', 'grid'):
        raise ValueError(f'Unknown scene mode: {mode}')
    games = [(i, w['content']) for i, w in enumerate(windows) if w['type'] == 'minesweeper']
    if mode != 'desktop' and (len(games) != 1 or len(windows) != 1):
        raise ValueError('Game and grid modes require exactly one game')
    seed = specification['seed']
    if generated_games is None:
        generated_games = {index: game_from_content(game_spec) for index, game_spec in games}
    resolved = deepcopy(specification) if scene_details else {'mode': mode, 'seed': seed}
    display_scale = specification['screen'].get('scale', 1.0) if mode == 'desktop' else 1.0
    if mode == 'desktop':
        size = (specification['screen']['width'], specification['screen']['height'])
        desktop = {'accent_color': None, **specification['desktop']}
        plan = window_plan if window_plan is not None else plan_game_windows(
            games, size, desktop, specification.get('layout_seed', seed), display_scale,
            generated_games=generated_games)
        wallpaper, wallpaper_info = _wallpaper(size, specification['wallpaper'], wallpaper_assets)
        if scene_details:
            resolved['resolved_wallpaper'] = wallpaper_info
            resolved['layout'] = []
        left, top, right, bottom = _work_area(size, desktop, display_scale)
        layers, board_info = [], []
        # Applications are always behind protected games.
        for index, window in enumerate(windows):
            if window['type'] == 'minesweeper':
                continue
            kind = window['type']
            if kind not in APPLICATIONS:
                raise ValueError(f'Unknown application: {kind}')
            module = importlib.import_module(f'.desktop_rendering.applications.{kind}', __package__)
            render_application = getattr(module, f'render_{kind}')
            # Check unusually large intermediate surfaces before allocating them.
            # The fixed logical defaults are owned by each application renderer.
            if display_scale > 4:
                logical, _ = render_application(seed=window['seed'], scale=1.0)
                try:
                    physical_width = round(logical.width() * display_scale)
                    physical_height = round(logical.height() * display_scale)
                except OverflowError:
                    raise PlacementError('Application surface is too large') from None
                if (max(physical_width, physical_height) > 32767 or
                        physical_width * physical_height > 64_000_000):
                    raise PlacementError('Application surface is too large')
            content, _ = render_application(seed=window['seed'], scale=display_scale)
            content_size = (content.width(), content.height())
            w, h = window_size(content_size, style=desktop['style'], scale=display_scale)
            rng = random.Random(window['seed'])
            position = (rng.randint(left, right-w) if w <= right-left else left,
                        rng.randint(top, bottom-h) if h <= bottom-top else top)
            layers.append(WindowLayer(content, {}, position, title=kind.replace('_', ' ').title(),
                                      allow_clipping=True))
            if scene_details:
                resolved['layout'].append({'index': index, 'position': position, 'window_size': (w, h)})
    else:
        plan = {games[0][0]: {'cell_size': games[0][1].get('appearance', {}).get('cell_size', minesweeper_defaults.CELL_SIZE)}}
        board_info = []

    for index, game_spec in games:
        game = generated_games[index]
        options = dict(game_spec['appearance'])
        options['cell_size'] = plan[index]['cell_size']
        options['zoom'] = _drawing_scale(game_spec['appearance'].get('zoom', minesweeper_defaults.ZOOM), display_scale)
        options['cell_details'] = cell_details
        visible = get_visible_cells(game)
        content, metadata = (render_board if mode == 'grid' else render_game_region)(
            game, native=True, visible_cells=visible, **options)
        metadata['requested_cell_size'] = game_spec['appearance'].get('cell_size', minesweeper_defaults.CELL_SIZE)
        metadata['resolved_cell_size'] = plan[index]['cell_size']
        metadata['requested_zoom'] = game_spec['appearance'].get('zoom', minesweeper_defaults.ZOOM)
        metadata['requested_display_scale'] = display_scale
        metadata['requested_effective_scale'] = metadata['requested_zoom'] * display_scale
        if game_spec.get('question_mark_count', 0):
            metadata['question_mark_count'] = game_spec['question_mark_count']
        if game_spec.get('question_mark_limit', 0):
            metadata['question_mark_limit'] = game_spec['question_mark_limit']
            metadata['question_mark_count'] = int((visible == CellState.QUESTION_MARK).sum())
        board = game['board']
        metadata['board_id'] = 'board-' + sha256(json.dumps(board.shape).encode('ascii') + board.tobytes()).hexdigest()
        metadata['game_state_id'] = 'state-' + sha256(metadata['board_id'].encode() + game['status'].encode() + str(game['elapsed_seconds']).encode() + visible.tobytes()).hexdigest()
        if mine_details:
            metadata['mine_positions'] = [(int(r), int(c)) for r, c in zip(*(board == -1).nonzero())]
        if mode == 'desktop':
            x, y, _, _ = plan[index]['box']
            planned_size = (plan[index]['box'][2]-x, plan[index]['box'][3]-y)
            if window_size((content.width(), content.height()), style=desktop['style'], scale=display_scale) != planned_size:
                raise RuntimeError('Measurement and rendered dimensions disagree')
            layer = WindowLayer(content, metadata['boxes'], (x, y), title='Minesweeper')
            layers.append(layer)
            _, (offset_x, offset_y) = window_geometry(
                (content.width(), content.height()), style=desktop['style'], scale=display_scale)
            if metadata["style"] == "classic":
                # Desktop placement only translates the native raster.
                metadata = transform_board(metadata, sx=1, sy=1, dx=x+offset_x, dy=y+offset_y)
                metadata["grid_origin"] = metadata["boxes"]["grid"][:2]
            else:
                metadata = transform_board(metadata, dx=x+offset_x, dy=y+offset_y)
            metadata['window_box'] = plan[index]['box']
            if scene_details:
                resolved['layout'].append({'index': index, 'box': plan[index]['box'], 'cell_size': plan[index]['cell_size']})
        elif scene_details:
            resolved['layout'] = [{'index': index, 'cell_size': plan[index]['cell_size'], 'content_size': (content.width(), content.height())}]
        board_info.append(metadata)
    if mode == 'desktop':
        image, _ = compose_screenshot(wallpaper, size, desktop, layers, scale=display_scale)
    else:
        image = content
    image = image_to_pillow(image)
    annotations = {'source': 'synthetic', 'mode': mode, 'seed': seed, 'size': image.size, 'boards': board_info}
    return image, resolved, annotations
