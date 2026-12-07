"""Deterministic, split-safe streaming YOLO dataset generation."""
from collections import Counter
from copy import deepcopy
from contextlib import nullcontext
from synthetic_scenes.generation import (
    excluded_boards, export_directory, verify_split, worker_pool, write_json as _write_json, write_jsonl_record,
)
from pathlib import Path
import tempfile
from time import perf_counter, time_ns

from synthetic_scenes.assets.wallpapers.getters import get_wallpapers
from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.png_encoding import encode_png, export_png, validate_png_options
from synthetic_scenes.render import PlacementError, render_scene
from synthetic_scenes.sampling.effective_cell_size import meets_minimum_effective_cell_size
from synthetic_scenes.minesweeper.styles import THEMES
from synthetic_scenes.provenance import asset_inventory, canonical_fingerprint, run_provenance
from .seeding import sample_attempt_seed
from synthetic_scenes.wallpaper import PROCEDURAL_SUBTYPE_WEIGHTS
from synthetic_scenes.attempt_statistics import AttemptCounters, NOT_APPLICABLE, board_factors, fixed_bucket, summaries
from synthetic_scenes.dataset_statistics import BINS
from .sampler import resolve_sampling, sample_scene
from .config_identity import POLICY_FIELDS
from .yolo import YOLO_CLASSES, write_yolo_config, yolo_lines
from .statistics import AcceptedStatistics


GENERATOR_REVISION = 13


def prepare_assets(config):
    """Resolve the complete common wallpaper pool in the parent process."""
    if not config.scene_mode.get('desktop', 0):
        return {}
    return {category: tuple(str(path) for path in get_wallpapers(category))
            for category in ('artwork', 'photographs')}


def prepare_fonts(config, splits, *, desktop=False):
    """Prepare the eligible font faces before workers start."""
    from synthetic_scenes.assets.fonts import google
    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
    from synthetic_scenes.desktop_rendering.fonts import DESKTOP_FONT_FAMILIES
    from synthetic_scenes.minesweeper.fonts import local_font_path, local_typeface_for
    from synthetic_scenes.minesweeper.font_defaults import resolve_font_defaults
    from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY

    appearance = config.policy.appearance
    names = set()
    if splits and appearance.style.appearance_mode_weights.get('mixed', 0):
        for split in splits:
            for pool in FONT_POOL_ELIGIBILITY[{'train': 'training', 'val': 'validation', 'test': 'test'}[split]]:
                for category, weight in appearance.font.font_category_weights.items():
                    if weight:
                        names.update(FONT_FAMILIES[pool].get(category, {}))
    style_defaults = {}
    if splits and appearance.style.appearance_mode_weights.get('default', 0):
        style_defaults = {style: resolve_font_defaults(style) for style, weight in
                  appearance.style.board_style_weights.items() if weight}
        names.update(font['font_family'] for font in style_defaults.values())
    if desktop:
        names.update(DESKTOP_FONT_FAMILIES.values())
    if names:
        google.download()
    faces = {name: tuple(bold for bold in (False, True) if local_typeface_for(name, bold) is not None)
             for name in sorted(names)}
    if any(not weights for weights in faces.values()):
        raise ValueError('A required font has no supported face')
    for font in style_defaults.values():
        if font['bold'] not in faces[font['font_family']]:
            raise ValueError(f"Default font weight unavailable for {font['font_family']!r}")
    for name in DESKTOP_FONT_FAMILIES.values() if desktop else ():
        if set(faces[name]) != {False, True}:
            raise ValueError(f'Desktop font {name!r} requires regular and bold faces')
    files = {name: sorted(path for path in local_font_path(name).rglob('*')
                          if path.suffix.lower() in ('.ttf', '.otf') and 'italic' not in path.name.lower())
             for name in faces}
    return {'resolution': 'prepared local upright faces at supported 400/700 weights',
            'split_pools': {split: FONT_POOL_ELIGIBILITY[{'train': 'training', 'val': 'validation', 'test': 'test'}[split]]
                            for split in splits},
            'supported_bold': faces, 'builtin_font': style_defaults or None, 'inventory': asset_inventory(files) if files else {'status': 'not_applicable'}}


def _attempt_observations(metadata, request):
    data = dict(metadata.get('attempt', {}))
    if 'resolution_group' in metadata:
        data.setdefault('resolution_group', metadata['resolution_group'])
    if request is not None:
        data.setdefault('scene_mode', request['mode'])
        games = [w['content'] for w in request['windows'] if w['type'] == 'minesweeper']
        data.setdefault('game_count', len(games))
        if 'boards' not in data:
            sampled = metadata.get('sampled_cell_sizes', ())
            data['boards'] = [
                {'rows': game.get('rows'), 'columns': game.get('columns'),
                 'appearance': {**game.get('appearance', {}),
                                'cell_size': sampled[index] if index < len(sampled) else None}}
                for index, game in enumerate(games)]
        if request['mode'] == 'desktop':
            data.setdefault('display_scale', request['screen'].get('scale', 1.0))
            data.setdefault('screen_width', request['screen']['width'])
            data.setdefault('screen_height', request['screen']['height'])
            for field, key in (('shell', 'shell'), ('desktop_style', 'style'), ('color_scheme', 'color_scheme')):
                data.setdefault(field, request['desktop'].get(key))
            data.setdefault('cleanliness', request.get('cleanliness'))
            data.setdefault('application_count', sum(w['type'] != 'minesweeper' for w in request['windows']))
    mode = data.get('scene_mode')
    desktop_fields = ('resolution_group', 'display_scale', 'shell', 'desktop_style', 'color_scheme', 'cleanliness', 'application_count')
    fields = {'scene_mode': mode, 'game_count': data.get('game_count'),
              'composition': ('negative' if data['game_count'] == 0 else 'positive') if data.get('game_count') is not None else None}
    for name in desktop_fields:
        fields[name] = NOT_APPLICABLE if mode == 'game' else data.get(name)
    for axis in ('screen_width', 'screen_height'):
        fields[axis] = NOT_APPLICABLE if mode == 'game' else fixed_bucket(data.get(axis), BINS['dimension'])
    boards = []
    for index, game in enumerate(data.get('boards', [])):
        factors = board_factors(game)
        provenance = metadata.get('games', [])[index] if index < len(metadata.get('games', [])) else {}
        factors.update(board_branch=provenance.get('board', {}).get('branch'),
                       gameplay_category=provenance.get('gameplay_category'),
                       **provenance.get('appearance', {}))
        zoom = game.get('appearance', {}).get('zoom')
        scale = 1.0 if mode == 'game' else data.get('display_scale')
        factors['effective_native_scale'] = zoom * scale if zoom is not None and scale is not None else None
        boards.append(factors)
    return fields, boards


def _generate_one(task, *, config=None, faces=None, assets=None):
    """Render one accepted scene and optionally encode/export in this process."""
    started = perf_counter()
    phases = dict(sampling=0.0, rendering=0.0, capture=0.0, export=0.0)
    split, index, seed = task['split'], task['index'], task['seed']
    excluded = excluded_boards(task['excluded_path'])
    retries = Counter()
    attempts = AttemptCounters()
    for attempt in range(task['max_attempts']):
        scene_seed = sample_attempt_seed(seed, split, index, attempt, 'scene')
        sampling_metadata = {}
        request = None
        fitting = {}
        prepared = {}
        try:
            phase_started = perf_counter()
            try:
                request = sample_scene(scene_seed, sampling_metadata=sampling_metadata, split=split,
                                       config=config, faces=faces, prepared=prepared)
            finally:
                phases['sampling'] += perf_counter() - phase_started
            minimum = resolve_sampling(config).policy.board.min_effective_cell_size
            factor = sampling_metadata['capture_parameters']['resize_factor'] if task['augment'] else 1.0
            if not meets_minimum_effective_cell_size(request, minimum, window_plan=prepared.get('window_plan'), resize_factor=factor):
                retries['effective_cell_size_retries'] += 1
                last_error = ValueError('Effective cell size is below the minimum')
                fields, boards = _attempt_observations(sampling_metadata, request)
                attempts.observe(fields, boards, 'rejected', 'effective_cell_size_retries', fitting)
                continue
            phase_started = perf_counter()
            try:
                image, resolved, annotations = render_scene(
                    request, details=('scene',), wallpaper_assets=assets, **prepared)
            finally:
                phases['rendering'] += perf_counter() - phase_started
        except PlacementError as exc:
            retries['placement_retries'] += 1
            last_error = exc
            fields, boards = _attempt_observations(sampling_metadata, request)
            if request is None and fields['scene_mode'] == 'game':
                fitting['standalone_budget_infeasible'] = True
            elif request is None and fields['scene_mode'] == 'desktop':
                fitting['desktop_precheck_rejected'] = True
            attempts.observe(fields, boards, 'rejected', 'placement_retries', fitting)
            continue
        if request['mode'] == 'game' and 'sampled_cell_sizes' in sampling_metadata:
            games = [w['content'] for w in request['windows'] if w['type'] == 'minesweeper']
            fitting['standalone_budget_fitted'] = any(
                size > game['appearance']['cell_size'] for size, game in zip(
                    sampling_metadata['sampled_cell_sizes'], games, strict=True))
        board_ids = [board['board_id'] for board in annotations['boards']]
        fields, boards = _attempt_observations(sampling_metadata, request)
        if request['mode'] == 'desktop' and boards:
            fitting['desktop_placement_fitted'] = any(board['requested_cell_size'] > board['resolved_cell_size'] for board in annotations['boards'])
        if not excluded.isdisjoint(board_ids):
            retries['minefield_overlap_retries'] += 1
            last_error = ValueError('Minefield overlaps an earlier split')
            attempts.observe(fields, boards, 'rejected', 'minefield_overlap_retries', fitting)
            continue
        attempts.observe(fields, boards, 'accepted', fitting=fitting)
        break
    else:
        raise RuntimeError(f'Failed to generate {split} scene {index}') from last_error

    attempts.finish_sample(attempt + 1)
    native_size = image.size
    native_boxes = [board['boxes']['grid'] for board in annotations['boards']]
    if task['augment']:
        phase_started = perf_counter()
        image, annotations = augment_scene(image, annotations, **sampling_metadata['capture_parameters'])
        phases['capture'] += perf_counter() - phase_started
    name = f'{index:06d}'
    mode = task['mode']
    encoded_bytes = 0
    phase_started = perf_counter()
    if mode == 'encode':
        encoded_bytes = len(encode_png(image, encoder=task['png_encoder'],
                                       compression=task['png_compression'] if task['png_encoder'] == 'pillow' else None))
    elif mode == 'export':
        root = Path(task['root'])
        image_path = root / 'images' / split / f'{name}.png'
        label_path = root / 'labels' / split / f'{name}.txt'
        lines = yolo_lines(annotations)
        export_png(image, image_path, encoder=task['png_encoder'],
                   compression=task['png_compression'] if task['png_encoder'] == 'pillow' else None)
        encoded_bytes = image_path.stat().st_size
        label_path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    elif mode != 'render':
        raise ValueError(f'Unknown generation mode: {mode}')
    phases['export'] += perf_counter() - phase_started

    desktop = None
    if request['mode'] == 'desktop':
        wallpaper = resolved.get('resolved_wallpaper', {})
        asset = wallpaper.get('asset')
        desktop = {'screen': request['screen'], 'resolution_group': sampling_metadata.get('resolution_group'),
                   'appearance': request['desktop'], 'cleanliness': request.get('cleanliness'),
                   'applications': [w['type'] for w in request['windows'] if w['type'] != 'minesweeper'],
                   'wallpaper': {'category': wallpaper.get('category'), 'subtype': wallpaper.get('subtype'),
                                 'asset': Path(asset).name if asset else None, 'placement': wallpaper.get('placement')}}
    record = {'split': split, 'index': index, 'image': f'images/{split}/{name}.png',
              'label': f'labels/{split}/{name}.txt', 'scene_seed': scene_seed,
              'board_ids': board_ids, 'attempt': attempt,
              'scene_mode': request['mode'], 'board_count': len(board_ids), 'negative': not board_ids,
              'augmentation_enabled': task['augment'], 'sampling_capture': sampling_metadata['capture'],
              'native_size': native_size, 'final_size': image.size, 'desktop': desktop,
              'display_scale': request['screen']['scale'] if request['mode'] == 'desktop' else 1.0,
              'boards': []}
    game_specs = [w['content'] for w in request['windows'] if w['type'] == 'minesweeper']
    for board, native_box, game, sampled_cell_size, provenance in zip(
        annotations['boards'], native_boxes, game_specs, sampling_metadata['sampled_cell_sizes'], sampling_metadata['games'], strict=True
    ):
        parameters = board['style_parameters']
        record['boards'].append({
            'sampling': provenance,
            'board_id': board['board_id'],
            'game_state_id': board['game_state_id'], 'rows': board['rows'], 'columns': board['columns'],
            'mine_count': game['mine_count'], 'status': board['status'], 'style': board['style'], 'theme': board['theme'],
            'appearance': game['appearance'],
            'resolved_appearance': parameters,
            'progress': game['progress'], 'elapsed_seconds': game.get('elapsed_seconds', 0),
            'native_grid_box': native_box, 'final_grid_box': board['boxes']['grid'],
            'sampled_cell_size': sampled_cell_size,
            'requested_cell_size': board['requested_cell_size'],
            'resolved_cell_size': board['resolved_cell_size'],
            'requested_zoom': board['requested_zoom'],
            'requested_display_scale': board['requested_display_scale'],
            'requested_effective_scale': board['requested_effective_scale'],
            'cell_width': parameters['cell_width'], 'cell_height': parameters['cell_height'],
            'pitch_x': parameters['pitch_x'], 'pitch_y': parameters['pitch_y'],
        })
    if task['augment']:
        record['augmentation'] = annotations['augmentations'][-1]
    if task['scene_details']:
        record['resolved_scene'] = resolved
    pixels = image.width * image.height
    finished = time_ns()
    timing = {'image': record['image'], 'split': split, 'completed_unix_ns': finished,
              'elapsed_seconds': perf_counter() - task['timing_origin'] if task.get('timing_origin') is not None else None,
              'processing_seconds': perf_counter() - started, 'phases_seconds': phases}
    return {'record': record, 'timing': timing, 'pixels': pixels, 'encoded_bytes': encoded_bytes, 'attempt_diagnostics': attempts,
            'retries': dict(retries), 'mode': request['mode'],
            'styles': [board['style'] for board in annotations['boards']],
            'wallpaper': request['wallpaper']['category'] if request['mode'] == 'desktop' else None,
            'applications': sum(w['type'] != 'minesweeper' for w in request['windows'])}


def _desktop_requested(config, counts):
    return bool(config.scene_mode.get('desktop', 0) and any(count for _, count in counts))


def _board_splits(config, counts):
    standalone = bool(config.scene_mode.get('game', 0))
    positive_desktop = config.scene_mode.get('desktop', 0) and any(number and weight for number, weight in config.policy.board.board_count_weights.items())
    return [split for split, count in counts if count and (standalone or positive_desktop)]


def run_splits(counts, *, seed, workers, png_compression, augment, max_attempts,
               scene_details, progress, mode, root=None, assets=None, sampling=None, fonts=None, timing_origin=None,
               png_encoder='pillow'):
    """Shared production/benchmark loop. Images never leave a worker process."""
    counts = tuple(counts)
    config = resolve_sampling(sampling)
    if fonts is None:
        fonts = prepare_fonts(config, _board_splits(config, counts),
                              desktop=_desktop_requested(config, counts))
    if assets is None:
        assets = prepare_assets(config) if any(count for _, count in counts) else {}
    excluded = set()
    statistics = {}
    accepted = AcceptedStatistics()
    attempt_overall = AttemptCounters()
    attempt_splits = {}
    pool = worker_pool(workers, _generate_one, assets=assets, config=config, faces=fonts["supported_bold"])
    with tempfile.TemporaryDirectory(prefix='yolo-identities-') as temp_dir, pool as collect:
        manifest_context = ((Path(root) / 'manifest.jsonl').open('w', encoding='utf-8')
                            if mode == 'export' else nullcontext(None))
        timing_context = ((Path(root) / 'timing.jsonl').open('w', encoding='utf-8')
                          if mode == 'export' else nullcontext(None))
        with manifest_context as manifest, timing_context as timing_stream:
            for split, count in counts:
                totals = Counter({key: 0 for key in (
                    'scenes', 'boards', 'negatives', 'pixels', 'encoded_bytes',
                    'placement_retries', 'minefield_overlap_retries', 'effective_cell_size_retries', 'retries',
                )})
                modes, styles, wallpapers, applications, games = (Counter() for _ in range(5))
                if count == 0:
                    statistics[split] = {'counts': dict(totals), 'scene_modes': {},
                        'board_styles': {}, 'wallpaper_categories': {},
                        'application_counts': {}, 'game_counts': {}}
                    continue
                exclusion_path = Path(temp_dir) / f'{split}.json'
                _write_json(exclusion_path, sorted(excluded))
                task_base = {'split': split, 'seed': seed, 'max_attempts': max_attempts,
                    'augment': augment, 'scene_details': scene_details, 'mode': mode,
                    'root': str(root) if root is not None else None,
                    'png_compression': png_compression, 'png_encoder': png_encoder, 'excluded_path': str(exclusion_path),
                    'timing_origin': timing_origin}
                tasks = ({**task_base, 'index': index} for index in range(count))
                current_ids = set()
                with collect(tasks, split=split, count=count, unit="scene", progress=progress) as results:
                    for result in results:
                        record = result['record']
                        if mode == 'export':
                            accepted.add(record)
                        ids = record['board_ids']
                        verify_split(excluded, ids)
                        if mode == 'export':
                            attempt_overall.merge(result['attempt_diagnostics'])
                            attempt_splits.setdefault(split, AttemptCounters()).merge(result['attempt_diagnostics'])
                        current_ids.update(ids)
                        totals.update(result['retries'])
                        totals['scenes'] += 1
                        totals['boards'] += len(ids)
                        totals['negatives'] += not ids
                        totals['pixels'] += result['pixels']
                        totals['encoded_bytes'] += result['encoded_bytes']
                        modes[result['mode']] += 1
                        styles.update(result['styles'])
                        games[str(len(ids))] += 1
                        if result['wallpaper'] is not None:
                            wallpapers[result['wallpaper']] += 1
                            applications[str(result['applications'])] += 1
                        if manifest is not None:
                            write_jsonl_record(manifest, record)
                            write_jsonl_record(timing_stream, result['timing'])
                excluded.update(current_ids)
                totals['retries'] = totals['placement_retries'] + totals['minefield_overlap_retries'] + totals['effective_cell_size_retries']
                statistics[split] = {'counts': dict(totals), 'scene_modes': dict(modes),
                    'board_styles': dict(styles), 'wallpaper_categories': dict(wallpapers),
                    'application_counts': dict(applications), 'game_counts': dict(games)}
    if mode == 'export':
        statistics['accepted'] = accepted.result({'train': dict(counts).get('train', 0),
                                                   'val': dict(counts).get('val', 0),
                                                   'test': dict(counts).get('test', 0)})
        statistics['attempts'] = summaries(attempt_overall, attempt_splits, ('train', 'val', 'test'),
                                          unit='one complete detection scene sampling attempt')
    return statistics


def _validate_parameters(train, val, test, seed, workers, png_compression, max_attempts, png_encoder='pillow'):
    """Validate parameters shared by dataset generation and benchmarking."""
    if any(type(n) is not int or n < 0 for n in (train, val, test, seed)):
        raise ValueError('Counts and seed must be nonnegative integers')
    if type(workers) is not int or workers < 1 or type(max_attempts) is not int or max_attempts < 1:
        raise ValueError('workers and max_attempts must be positive integers')
    validate_png_options(png_encoder, png_compression if png_encoder == 'pillow' else None)
    if type(png_compression) is not int or not 0 <= png_compression <= 9:
        raise ValueError('PNG compression must be an integer from 0 to 9')


def generate_dataset(destination, train=100, val=20, test=0, seed=42, workers=1,
                     png_compression=1, *, png_encoder='pillow', augment=True, max_attempts=20,
                     scene_details=False, progress=True, sampling=None):
    """Generate accepted scenes into an empty destination, with disjoint splits.

    Performance phases cover asset resolution, provenance (including hashes),
    the export loop (including its summaries), and final count preparation.
    Overall time starts at entry and ends before assembling performance and
    writing statistics; it also includes setup between phases. Neither final
    statistics nor the completed configuration write is timed.
    """
    overall_started = perf_counter()
    _validate_parameters(train, val, test, seed, workers, png_compression, max_attempts, png_encoder)
    sampling = resolve_sampling(sampling)
    with export_directory(destination) as root:
        return _export(root, train, val, test, seed, workers, png_compression, png_encoder=png_encoder, augment=augment, max_attempts=max_attempts,
                       scene_details=scene_details, progress=progress, sampling=sampling, overall_started=overall_started)


def _export(root, train, val, test, seed, workers, png_compression, *, png_encoder, augment, max_attempts,
            scene_details, progress, sampling, overall_started):
    counts = [('train', train), ('val', val)] + ([('test', test)] if test else [])
    provenance_started = perf_counter()
    provenance = run_provenance(Path(__file__).resolve().parent, 'grid-detection')
    provenance_seconds = perf_counter() - provenance_started
    config = {'experiment': 'grid-detection', 'dataset_name': root.name,
              'generator_revision': GENERATOR_REVISION, 'train': train, 'val': val, 'test': test,
              'seed': seed, 'workers': workers, 'png_compression': png_compression, 'png_encoder': png_encoder,
              'augment': augment, 'max_attempts': max_attempts, 'scene_details': scene_details, 'progress': progress,
              'sampling_scope': sampling.to_dict(), 'classes': YOLO_CLASSES,
              'source_policy': {'game_region_annotation': 'classic_full_structural_frame_other_styles_grid_counter_timer_union',
                  'display_scale_policy': 'conditional_by_resolution', 'themes': deepcopy(THEMES),
                  'procedural_wallpaper_subtype_weights': deepcopy(PROCEDURAL_SUBTYPE_WEIGHTS),
                  'capture_augmentation': sampling.policy.capture.to_dict(),
                  'standalone_minimum_cell_size': min(g['range'][0] for g in sampling.policy.board.cell_size_distribution.values()),
                  'negative_scene_policy': 'desktop game_count zero'},
              'provenance': provenance,
              'status': 'incomplete'}
    config['config_sha256'] = canonical_fingerprint({key: config[key] for key in POLICY_FIELDS})
    config['provenance']['wallpaper_assets'] = {'status': 'not_collected'}
    _write_json(root / 'config.json', config)
    for split, _ in counts:
        for directory in ('images', 'labels'):
            (root / directory / split).mkdir(parents=True, exist_ok=True)
    write_yolo_config(root, test=bool(test), test_only=bool(test and not train and not val))
    asset_started = perf_counter()
    assets = prepare_assets(sampling) if any(count for _, count in counts) else {}
    fonts = prepare_fonts(sampling, _board_splits(sampling, counts),
                          desktop=_desktop_requested(sampling, counts))
    config['provenance']['fonts'] = fonts
    asset_seconds = perf_counter() - asset_started
    provenance_started = perf_counter()
    if assets:
        config['provenance']['wallpaper_assets'] = asset_inventory(assets)
    else:
        active = sampling.scene_mode.get('desktop', 0) > 0
        config['provenance']['wallpaper_assets'] = {'status': 'not_collected_no_samples' if active else 'not_applicable'}
    provenance_seconds += perf_counter() - provenance_started
    _write_json(root / 'config.json', config)
    sample_started = perf_counter()
    stats = run_splits(counts, seed=seed, workers=workers, png_compression=png_compression, png_encoder=png_encoder,
        augment=augment, max_attempts=max_attempts, scene_details=scene_details,
        progress=progress, mode='export', root=root, assets=assets, sampling=sampling, fonts=fonts,
        timing_origin=sample_started)
    sample_seconds = perf_counter() - sample_started
    final_started = perf_counter()
    image_count = sum(stats.get(split, {}).get('counts', {}).get('scenes', 0) for split, _ in counts)
    final_seconds = perf_counter() - final_started
    overall_seconds = perf_counter() - overall_started
    stats['performance'] = {
        'asset_preparation_seconds': asset_seconds,
        'provenance_collection_seconds': provenance_seconds,
        'sample_generation_export_seconds': sample_seconds,
        'final_statistics_metadata_preparation_seconds': final_seconds,
        'overall_generation_seconds': overall_seconds,
        'accepted_image_count': image_count,
        'overall_images_per_second': image_count / overall_seconds if overall_seconds else None,
        'sample_generation_images_per_second': image_count / sample_seconds if sample_seconds else None,
    }
    _write_json(root / 'statistics.json', stats)
    config['status'] = 'complete'
    _write_json(root / 'config.json', config)
    return stats
