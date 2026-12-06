"""Export one inference-aligned geometry observation per independent source."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import math
import random
import tempfile
from time import perf_counter

from synthetic_scenes.attempt_statistics import AttemptCounters, board_factors, summaries
from synthetic_scenes.generation import (excluded_boards, export_directory, sample_attempt_seed, verify_split,
                                         worker_pool, write_json, write_jsonl_record)
from synthetic_scenes.provenance import canonical_fingerprint, run_provenance
from synthetic_scenes.render import PlacementError

from ..phase.adaptive_recognition import AdaptiveSettings
from ..phase.decoder import DecoderSettings
from .negative_preprocessing import preprocess_negative
from .positive_preprocessing import preprocess_positive, rendered_geometry
from .sampling_config import GenerationConfig
from .source import choose_negative_objective, effective_source_policy, generate_source
from .source_rejection import SourceRejected
from .statistics import AcceptedStatistics
from .targets import phase_targets

GENERATOR_REVISION = 4


def sample_fractions(size, geometry, transition_ratio, occupancy_target_mode='smooth'):
    """Measure the actual phase and occupancy target fractions over the canvas."""
    targets, phase, occupancy = phase_targets(size, geometry, transition_ratio=transition_ratio,
                                               occupancy_mode=occupancy_target_mode)
    coverage = float(phase.mean()) if geometry is not None else None
    return {'grid_coverage_fraction': coverage, 'phase_supervision_fraction': coverage,
            'grid_occupancy_fraction': float((targets[4] * occupancy).mean())}


def _reject_padding_occupancy(image_size, geometry, preprocessing, transition_ratio, mode):
    """Reject a soft target whose positive support would reach black padding."""
    crop = preprocessing['requested_crop']
    tile = preprocessing['selected_tile_box']
    scales = preprocessing['actual_scale']
    box = geometry.visible_box
    for axis, (length, pitch) in enumerate(zip(image_size, (geometry.pitch_x, geometry.pitch_y))):
        scale = scales[axis]
        real_start = max(0., -crop[axis] * scale - tile[axis])
        real_end = min(tile[axis + 2] - tile[axis], (length - crop[axis]) * scale - tile[axis])
        start, end = box[axis], box[axis + 2]
        if mode == 'smooth':
            low, high = start - pitch * transition_ratio / 2, end + pitch * transition_ratio / 2
            first, last = math.floor(low - .5) + 1, math.ceil(high - .5) - 1
        else:
            first, last = math.floor(start), math.ceil(end) - 1
        first = max(0, first)
        last = min(AdaptiveSettings().tile_size[axis] - 1, last)
        if first <= last and (first + .5 < real_start or last + .5 >= real_end):
            raise SourceRejected('occupancy target reaches artificial padding')


def _generate_one(task, *, config):
    split, index = task['split'], task['index']
    sample_id = f'{index:06d}'
    selection_seed = sample_attempt_seed(config.seed, split, index, 0, 'selection')
    selection = random.Random(selection_seed)
    objective = (choose_negative_objective(selection) if selection.random() < config.sampling.negative_fraction
                 else 'positive')
    excluded = excluded_boards(task['excluded_path'])
    retries = Counter()
    attempts = AttemptCounters()
    last_error = None
    for attempt in range(config.max_attempts):
        attempt_seed = sample_attempt_seed(config.seed, split, index, attempt, 'scene')
        rng = random.Random(attempt_seed)
        fields = {'objective_type': objective, 'source_mode': None}
        boards = []
        try:
            image, annotations, provenance = generate_source(rng, split=split, config=config.sampling,
                objective=objective)
            fields['source_mode'] = provenance['scene_mode']
            native_boards = provenance['native_annotations']['boards']
            games = [w['content'] for w in provenance['fitted_scene']['windows'] if w['type'] == 'minesweeper']
            if games:
                boards = [board_factors(games[0])]
            if provenance['board_ids'] and provenance['board_ids'][0] in excluded:
                retries['identity_overlap'] += 1
                attempts.observe(fields, boards, 'rejected', 'identity_overlap')
                continue
            if objective == 'positive':
                tile, geometry, preprocessing = preprocess_positive(image, annotations, provenance, rng)
                _reject_padding_occupancy(image.size, geometry, preprocessing, config.transition_ratio,
                                          config.occupancy_target_mode)
            else:
                tile, geometry, preprocessing = preprocess_negative(image, annotations, provenance, rng)
        except (PlacementError, SourceRejected) as exc:
            last_error = exc
            reason = 'placement' if isinstance(exc, PlacementError) else 'observation'
            retries[reason] += 1
            attempts.observe(fields, boards, 'rejected', reason)
            continue
        attempts.observe(fields, boards, 'accepted')
        attempts.finish_sample(attempt + 1, {'objective_type': objective,
                                             'polarity': 'positive' if objective == 'positive' else 'negative'})
        break
    else:
        raise RuntimeError(f'could not generate {split}/{sample_id} after {config.max_attempts} attempts') from last_error

    board = native_boards[0] if native_boards else None
    source = {'scene_mode': provenance['scene_mode'], 'native_size': provenance['native_size'],
              'captured_size': provenance['captured_size'], 'sampling': provenance['sampling'],
              'capture': provenance['capture_transform'],
              'desktop': {k: provenance['fitted_scene'].get(k) for k in ('screen', 'desktop', 'wallpaper', 'cleanliness')}
                         if provenance['scene_mode'] == 'desktop' else None,
              'applications': [w for w in provenance['fitted_scene']['windows'] if w['type'] != 'minesweeper'],
              'resolved_wallpaper': provenance['resolved_scene'].get('resolved_wallpaper'),
              'designated_application': provenance.get('designated_application')}
    if board:
        source['native_geometry'] = asdict(rendered_geometry(board))
        source['game'] = games[0]
        source['requested_game'] = next(w['content'] for w in provenance['requested_scene']['windows']
                                        if w['type'] == 'minesweeper')
        source['native_board'] = {k: board.get(k) for k in ('board_id', 'game_state_id', 'rows', 'columns',
            'style', 'theme', 'status', 'requested_cell_size', 'resolved_cell_size', 'style_parameters')}
    record = {'sample_id': sample_id, 'split': split, 'objective': objective, 'category': objective,
              'selection_seed': selection_seed, 'attempt_seed': attempt_seed, 'attempt': attempt,
              'retries': dict(retries), 'board_id': board['board_id'] if board else None,
              'board_dimensions': [board['rows'], board['columns']] if board else None,
              'geometry': asdict(geometry) if geometry else None, 'source': source,
              'preprocessing': preprocessing, 'final_size': tile.size,
              'complete': not any(preprocessing['truncated_sides'].values()) if geometry else None,
              'scene_mode': provenance['scene_mode'],
              'effective_pitch_x': geometry.pitch_x if geometry else None,
              'effective_pitch_y': geometry.pitch_y if geometry else None}
    record.update(sample_fractions(tile.size, geometry, config.transition_ratio,
                                   config.occupancy_target_mode))
    folder = Path(task['root']) / split
    tile.save(folder / f'{sample_id}.png', compress_level=config.png_compression)
    write_json(folder / f'{sample_id}.json', record)
    return {'record': record, 'attempt_diagnostics': attempts}


def generate_dataset(destination, config=None):
    """Generate an independent source per tile using locally available assets."""
    config = GenerationConfig() if config is None else GenerationConfig.from_dict(config.to_dict())
    started = perf_counter()
    with export_directory(destination) as root:
        return _export(root, config, started=started)


def _export(root, config, *, started):
    settings = AdaptiveSettings()
    decoder = DecoderSettings()
    inference = {'input_size': settings.tile_size, 'overlap': settings.overlap,
                 'initial_scale': settings.search.initial_scale, 'scale_multiplier': settings.search.scale_multiplier,
                 'max_scale_trials': settings.search.max_trials, 'min_pitch': decoder.min_pitch,
                 'max_pitch': decoder.max_pitch, 'negative_scale_weights': [[1., 80], [.5, 20]]}
    metadata = {'generator': 'phase-grid-v1', 'generator_revision': GENERATOR_REVISION,
                'experiment': 'grid-geometry', 'dataset_name': root.name, **config.to_dict(),
                'input_size': settings.tile_size, 'inference_preprocessing': inference,
                'effective_positive_policy': effective_source_policy(config.sampling, 'positive').to_dict(),
                'effective_negative_policy': effective_source_policy(config.sampling, 'negative').to_dict(),
                'provenance': run_provenance(Path(__file__).resolve().parent, 'grid-geometry'), 'status': 'incomplete'}
    metadata['provenance']['fonts'] = {'resolution': 'local font faces resolved during sampling and rendering'}
    metadata['provenance']['wallpaper_assets'] = {'resolution': 'shared wallpaper getter'}
    excluded_fields = {'dataset_name', 'workers', 'progress', 'png_compression', 'provenance', 'status'}
    metadata['config_sha256'] = canonical_fingerprint({k: v for k, v in metadata.items() if k not in excluded_fields})
    write_json(root / 'config.json', metadata)
    for split in ('train', 'val', 'test'):
        (root / split).mkdir()
    accepted = AcceptedStatistics()
    overall, per_split, statistics, ids_by_split = AttemptCounters(), {}, {}, {}
    all_ids = set()
    pool = worker_pool(config.workers, _generate_one, config=config)
    with tempfile.TemporaryDirectory(prefix='phase-identities-') as temporary, pool as collect:
        with (root / 'manifest.jsonl').open('w', encoding='utf-8') as manifest:
            for split in ('train', 'val', 'test'):
                count = getattr(config, split)
                exclusion = Path(temporary) / f'{split}.json'
                write_json(exclusion, sorted(all_ids))
                tasks = ({'root': str(root), 'split': split, 'index': i, 'excluded_path': str(exclusion)} for i in range(count))
                identities, retries, objectives = set(), Counter(), Counter()
                attempt = AttemptCounters()
                split_start = perf_counter()
                with collect(tasks, split=split, count=count, unit='sample', progress=config.progress) as results:
                    for item in results:
                        record = item['record']
                        identity = record['board_id']
                        if identity is not None:
                            verify_split(all_ids, (identity,))
                            identities.add(identity)
                        accepted.add(record)
                        attempt.merge(item['attempt_diagnostics'])
                        retries.update(record['retries'])
                        objectives[record['objective']] += 1
                        write_jsonl_record(manifest, record, sort_keys=True)
                elapsed = perf_counter() - split_start
                ids_by_split[split] = identities
                all_ids.update(identities)
                overall.merge(attempt)
                per_split[split] = attempt
                statistics[split] = {'samples': sum(objectives.values()), 'objectives': dict(objectives),
                    'unique_board_ids': len(identities), 'retries': dict(retries), 'duration_seconds': elapsed,
                    'samples_per_second': sum(objectives.values()) / elapsed if elapsed else 0.}
    elapsed = perf_counter() - started
    count = sum(s['samples'] for s in statistics.values())
    attempt_summary = summaries(overall, per_split, ('train', 'val', 'test'), unit='one source attempt for a fixed objective')
    attempt_summary['conventions'].pop('objective_histograms', None)
    for group in (attempt_summary['overall'], *attempt_summary['splits'].values()):
        group['acceptance_rate'] = group['accepted'] / group['attempted'] if group['attempted'] else None
    result = {'splits': statistics, 'occupancy_target_mode': config.occupancy_target_mode,
              'board_identity_overlap': {f'{a}:{b}': len(ids_by_split[a] & ids_by_split[b])
                  for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))},
              'accepted': accepted.result({s: getattr(config, s) for s in ('train', 'val', 'test')}),
              'attempts': attempt_summary,
              'performance': {'overall_generation_seconds': elapsed, 'accepted_image_count': count,
                              'overall_images_per_second': count / elapsed if elapsed else 0.}}
    write_json(root / 'statistics.json', result)
    metadata['status'] = 'complete'
    write_json(root / 'config.json', metadata)
    return result
