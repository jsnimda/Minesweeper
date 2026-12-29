"""Generate one annotated display crop per source with bounded retries."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.assets import prepare_generation_assets
from synthetic_scenes.generation import (export_directory, sample_attempt_seed, worker_pool,
                                         write_json, write_jsonl_record)
from synthetic_scenes.image_geometry import capture_size, within_image_budget
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.sampling.legibility import apply_board_legibility, validate_fitted_size
from synthetic_scenes.minesweeper.numeric_legibility import MAX_NUMERIC_SCALE, measure_layout
from synthetic_scenes.minesweeper.geometry import (cell_gap, displayed_elapsed, effective_cell_size,
                                                  measure_grid, numeric_render_window, region_layout)
from synthetic_scenes.png_encoding import export_png
from synthetic_scenes.provenance import run_provenance
from synthetic_scenes.sampling.capture import sample_capture
from synthetic_scenes.sampling.scene import sample_game_content
from synthetic_scenes.sampling.board import resolution_cap
from synthetic_scenes.sampling.utils import choose
from synthetic_scenes.source_rejection import SourceRejected

from .crops import extract_crop, validate_display
from .generation_config import GenerationConfig, HEIGHT_WEIGHTS, SPLITS, sample_assignments
from .values import controlled_game, expected_text, sample_controlled_value

SCHEMA_VERSION = 1
CROP_WEIGHTS = {'exact': 50, 'expanded': 30, 'perturbed': 20}


def _game(content, component, value, rng):
    if value is not None:
        return controlled_game(content, component, value, rng)
    settings = {key: content[key] for key in ('rows', 'columns', 'mine_count', 'status', 'progress', 'seed', 'elapsed_seconds')}
    settings['gameplay_options'] = content.get('gameplay_options')
    try:
        return generate_game(**settings), settings
    except ValueError as exc:
        if 'Could not generate an active game' not in str(exc):
            raise
        raise SourceRejected(str(exc), reason='gameplay') from exc


def _remaining(game):
    return int((game['board'] == -1).sum() - game['flags'].sum())


def _layout(appearance, game):
    rows, columns = game['board'].shape
    style, cell, zoom = (appearance[key] for key in ('style', 'cell_size', 'zoom'))
    gaps = {key: appearance[key] for key in ('microsoft_gap_ratio', 'rounded_gap_ratio') if key in appearance}
    effective = effective_cell_size(cell, zoom)
    grid = measure_grid(rows, columns, style, cell, zoom, **gaps)
    return region_layout(grid, style, effective, zoom, tile_gap=cell_gap(style, effective, **gaps),
                         remaining=_remaining(game), elapsed=displayed_elapsed(style, game['elapsed_seconds']),
                         region_padding_scale=appearance.get('region_padding_scale'),
                         numeric_appearance=appearance.get('numeric_appearance'),
                         numeric_scale=appearance.get('numeric_scale', 1.),
                         numeric_min_ink_gap=appearance.get('numeric_min_ink_gap', 0.))


def _check_target_glyphs(appearance, text):
    """Do not supervise a font's missing-glyph placeholder as a real digit."""
    style = appearance['style']
    if style == 'classic':
        return
    from synthetic_scenes.minesweeper.drawing import font_for
    defaults = {'windows7': 'Arimo', 'microsoft': 'Arimo', 'google': 'Arimo',
                'flat': 'Cousine', 'rounded': 'Nunito'}
    typography = (appearance.get('numeric_appearance') or {}).get('typography') or {}
    font = font_for(typography.get('font_family') or defaults[style], 16,
                    typography.get('font_weight') == 700)
    if any(font.unicharToGlyph(ord(ch)) == 0 for ch in text):
        raise SourceRejected('Numeric font lacks a target character', reason='missing_glyph')


def _fit(appearance, game, component, target_height, factor, budget, *, board_policy):
    """Aim at a height band using native UI zoom; fit source before allocating pixels."""
    appearance['zoom'] = 1.
    layout = _layout(appearance, game)
    box = layout[component]
    desired_zoom = max(.25, min(4., target_height / ((box[3]-box[1]) * factor)))
    cap = resolution_cap(*game['board'].shape, policy=board_policy)
    for cell in range(appearance['cell_size'], board_policy.min_native_cell_size - 1, -1):
        appearance['cell_size'] = cell
        appearance['zoom'] = min(cap / cell, max(desired_zoom, board_policy.min_native_cell_size / cell))
        layout = _layout(appearance, game)
        if (within_image_budget(layout['size'], budget)
                and within_image_budget(capture_size(layout['size'], factor), budget)):
            return layout
    raise SourceRejected('Source exceeds image budget', reason='image_budget')



def _render_window(layout, component, factor, blur, config):
    if config.render_mode == 'full_region':
        return (0, 0, *layout['size'])
    return numeric_render_window(layout, component, resize_factor=factor, blur=blur)


def _source_size(layout, component, factor, blur, config):
    x0, y0, x1, y1 = _render_window(layout, component, factor, blur, config)
    return x1 - x0, y1 - y0


def _correct_legibility(appearance, game, component, text, layout, factor, config, *, blur=0.):
    """Enlarge controls only; keep the grid zoom and cell size fixed."""
    before = None
    multiplier = 1.
    for _ in range(10):
        native = _source_size(layout, component, factor, blur, config)
        captured = capture_size(native, factor)
        if not (within_image_budget(native, config.standalone_source_budget)
                and within_image_budget(captured, config.standalone_source_budget)):
            raise SourceRejected('Corrected source exceeds image budget', reason='image_budget')
        capture_scale = [b/a for a, b in zip(native, captured)]
        if config.min_ink_gap and appearance['style'] != 'classic':
            required_gap = config.min_ink_gap / min(1., capture_scale[0])
            if appearance.get('numeric_min_ink_gap', 0.) + 1e-7 < required_gap:
                appearance['numeric_min_ink_gap'] = required_gap
                layout = _layout(appearance, game)
                continue
        try:
            result = measure_layout(appearance['style'], layout, component, text, capture_scale,
                                    min_height=config.min_ink_height, min_width=config.min_ink_width, min_gap=config.min_ink_gap)
        except ValueError as exc:
            if not str(exc).startswith(('No outline for required glyph', 'Invalid outline bounds',
                                         'Numeric colon does not have', 'Numeric glyph has no measurable')):
                raise
            raise SourceRejected(str(exc), reason='missing_outline') from exc
        if before is None:
            before = result
        if result['minimum_met']:
            return layout, {'multiplier': multiplier, 'before': before, 'after': result}
        if multiplier >= MAX_NUMERIC_SCALE:
            break
        # Rounded control dimensions and capture sizing are not perfectly linear.
        multiplier = min(MAX_NUMERIC_SCALE, multiplier * max(1.05, result['required_multiplier'] * 1.02))
        appearance['numeric_scale'] = multiplier
        layout = _layout(appearance, game)
    raise SourceRejected('Numeric controls cannot meet minimum outline dimensions', reason='small_ink')

def generate_sample(task, *, config, faces=None):
    from synthetic_scenes.minesweeper.renderer import render_game_region
    split, index, style, component = (task[k] for k in ('split', 'index', 'style', 'component'))
    objective = Random(sample_attempt_seed(config.seed, split, index, 0, 'objective'))
    controlled = objective.random() < config.controlled_probability
    value, sequence = sample_controlled_value(objective, style, component) if controlled else (None, 'natural')
    crop_mode = choose(objective, CROP_WEIGHTS)
    target_band = choose(objective, HEIGHT_WEIGHTS)
    target_height = objective.randint(*target_band)
    style_policy = replace(config.sampling.appearance.style, board_style_weights={style: 1})
    policy = replace(config.sampling, appearance=replace(config.sampling.appearance, style=style_policy))
    reasons = Counter()
    # Expanded boxes are typically about 20% taller than the control. The
    # requested height is a soft crop target, not a hard stratification bin.
    fitted_height = target_height / (1.2 if crop_mode == 'expanded' else 1.)
    for attempt in range(config.max_attempts):
        seed = sample_attempt_seed(config.seed, split, index, attempt, 'source')
        rng = Random(seed)
        try:
            sampled = sample_game_content(rng, policy=policy, board_count=1, split=split, faces=faces)
        except SourceRejected as exc:
            reasons[exc.reason] += 1
            continue
        content = sampled['content']
        appearance = content['appearance']
        capture = sample_capture(rng, policy=policy.capture)
        factor = capture['parameters']['resize_factor']
        blur = capture['parameters']['blur']
        try:
            game, settings = _game(content, component, value, rng)
            actual_value = _remaining(game) if component == 'mine_counter' else game['elapsed_seconds']
            text = expected_text(style, component, actual_value)
            _check_target_glyphs(appearance, text)
            if config.min_ink_gap and style != 'classic':
                appearance['numeric_min_ink_gap'] = config.min_ink_gap / min(1., factor)
            try:
                layout = _fit(appearance, game, component, fitted_height, factor, config.standalone_source_budget,
                              board_policy=policy.board)
                layout, legibility = _correct_legibility(appearance, game, component, text, layout, factor, config, blur=blur)
            except ValueError as exc:
                if str(exc).startswith(('No outline for required glyph', 'Invalid outline bounds')):
                    raise SourceRejected(str(exc), reason='missing_outline') from exc
                if str(exc) != 'Numeric typography cannot fit the control height':
                    raise
                raise SourceRejected(str(exc), reason='small_ink') from exc
            full_region = config.render_mode == 'full_region'
            minimum = sampled['metadata']['minimum_glyph_height'] if full_region else None
            validate_fitted_size(appearance, appearance['cell_size'], minimum,
                                 cap=resolution_cap(content['rows'], content['columns'], policy=policy.board),
                                 board_policy=policy.board)
            if full_region:
                native_size = _source_size(layout, component, factor, blur, config)
                captured_size = capture_size(native_size, factor)
                scales = [b/a for a, b in zip(native_size, captured_size, strict=True)]
                apply_board_legibility(appearance, sampled['metadata'], scales)
            render_options = ({'numeric_component': component, 'capture_resize_factor': factor,
                               'capture_blur': blur} if config.render_mode == 'numeric' else {})
            window = _render_window(layout, component, factor, blur, config)
            image, metadata = render_game_region(game, **appearance, **render_options)
            if image.size != (window[2] - window[0], window[3] - window[1]):
                raise RuntimeError('Measured and rendered source sizes disagree')
            if config.render_mode == 'numeric' and tuple(metadata['render_window']) != window:
                raise RuntimeError('Measured and rendered source windows disagree')
            native_size = image.size
            if config.min_ink_gap:
                validate_display(metadata['numeric_displays'][component], (0, 0, *native_size),
                                 min_ink_gap=config.min_ink_gap)
            image, augmented = augment_scene(image, {'boards': [metadata]}, **capture['parameters'])
            captured = augmented['boards'][0]
            crop, display, bounds = extract_crop(image, captured, component, rng, crop_mode,
                min_ink_height=config.min_ink_height, min_ink_width=config.min_ink_width, min_ink_gap=config.min_ink_gap)
            if controlled and actual_value != value:
                raise RuntimeError('Controlled game did not realize its target value')
            shown_value = actual_value if component == 'mine_counter' else displayed_elapsed(style, actual_value)
            if display['value'] != shown_value or display['text'] != expected_text(style, component, actual_value):
                raise RuntimeError('Renderer transcription differs from expected formatting')
            record = {'id': f'{index:06d}', 'image': f'images/{index:06d}.png', 'split': split,
                      'style': style, 'component': component, 'size': crop.size, **display,
                      'source': {'attempt_seed': seed, 'settings': settings,
                                 'starting_marker_positions': np.argwhere(game['starting_markers']).tolist(), 'flag_count': int(game['flags'].sum()),
                                 'appearance': appearance, 'native_size': native_size,
                                 'render_mode': config.render_mode, 'region_size': layout['size'],
                                 'render_window': window,
                                 'captured_size': image.size, 'capture': augmented['augmentations'][-1],
                                 'crop': bounds, 'crop_mode': crop_mode, 'sequence_mode': sequence,
                                 'target_value': value, 'target_height_band': target_band,
                                 'target_height': target_height, 'fitted_height_target': fitted_height,
                                 'numeric_legibility': legibility},
                      'attempts': attempt + 1, 'rejections': dict(reasons)}
            return crop, record
        except SourceRejected as exc:
            reasons[exc.reason] += 1
            # Increase the native target only when the nominal ink is too
            # small; record the adjusted target rather than claiming the
            # requested height band was achieved.
            if exc.reason in ('small_ink', 'empty_ink', 'small_gap'):
                fitted_height = min(60., fitted_height + 1.)
            elif exc.reason == 'crop_height_large':
                fitted_height = max(6., fitted_height * .9)
            elif exc.reason == 'crop_height_small':
                fitted_height = min(60., fitted_height + 1.)
    raise RuntimeError(f'Exhausted {config.max_attempts} attempts for {split}/{index:06d} '
                       f'{style}/{component}, value={value}, target_height={target_height}: {dict(reasons)}')


def _export_sample(task, *, root, config, faces):
    crop, record = generate_sample(task, config=config, faces=faces)
    export_png(crop, Path(root) / task['split'] / record['image'], compression=config.png_compression)
    return record


def generate_dataset(destination, config=None, *, faces=None):
    """Export a new dataset; an interrupted export retains its _INCOMPLETE marker."""
    config = GenerationConfig() if config is None else config
    if not isinstance(config, GenerationConfig):
        raise TypeError('Expected GenerationConfig')
    counts = {split: getattr(config, split) for split in SPLITS}
    with export_directory(destination, record_manifest_failure=False) as root:
        if any(counts.values()):
            prepare_generation_assets()
        with worker_pool(config.workers, _export_sample, root=str(root), config=config, faces=faces) as collect:
            for split, count in counts.items():
                directory = root / split
                (directory / 'images').mkdir(parents=True)
                tasks = ({'split': split, 'index': i, 'style': style, 'component': component}
                         for i, (style, component) in enumerate(sample_assignments(config.seed, split, count)))
                with (directory / 'annotations.jsonl').open('w', encoding='utf-8') as manifest:
                    with collect(tasks, split=split, count=count, unit='crop', progress=config.progress) as results:
                        for record in results:
                            write_jsonl_record(manifest, record)
        write_json(root / 'dataset.json', {'schema_version': SCHEMA_VERSION, 'counts': counts,
            'configuration': config.to_dict(), 'provenance': run_provenance(Path(__file__).parent, 'numeric-recognition'),
            'prepared_faces': faces})
    return Path(destination) / 'dataset.json'
