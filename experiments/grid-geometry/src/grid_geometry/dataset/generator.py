"""Export controlled geometry observations from independent sources."""
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import random
import tempfile
from time import perf_counter

from synthetic_scenes.attempt_statistics import AttemptCounters, board_factors, summaries
from synthetic_scenes.assets import prepare_generation_assets
from synthetic_scenes.generation import (excluded_boards, export_directory, indexed_tasks, publish_exclusion_snapshot, sample_attempt_seed, verify_split,
                                         worker_pool, write_json, write_jsonl_record)
from synthetic_scenes.provenance import run_provenance
from synthetic_scenes.png_encoding import export_png
from synthetic_scenes.dataset_statistics import BINS

from ..sampling.selection import select_observation
from .config_identity import GENERATOR_REVISION, config_fingerprint
from .observation import INPUT_SIZE, preprocess_observation
from .positive_preprocessing import rendered_geometry
from .sampling_config import GenerationConfig
from .source import effective_source_policy, generate_source
from synthetic_scenes.source_rejection import SourceRejected
from .statistics import AcceptedStatistics, attempt_conditionals, configured_distributions
from .targets import sample_fractions
from ..representation import REPRESENTATION_ID


def _generate_one(task, *, config, wallpaper_assets=None):
    split, index = task['split'], task['index']
    sample_id = f'{index:06d}'
    selection_seed = sample_attempt_seed(config.seed, split, index, 0, 'selection')
    selection = random.Random(selection_seed)
    intent = select_observation(selection, config.sampling.observation)
    objective = intent["objective"]
    positive = objective in ("boundary", "interior")
    excluded = excluded_boards(task['excluded_path'])
    retries = Counter()
    attempts = AttemptCounters()
    last_error = None
    for attempt in range(config.max_attempts):
        provenance = {}
        attempt_seed = sample_attempt_seed(config.seed, split, index, attempt, 'scene')
        rng = random.Random(attempt_seed)
        fields = {
            "objective_type": objective,
            "source_mode": None,
            "objective_source_mode": None,
            "interpolation": None,
        }
        boards = []
        try:
            image, annotations, provenance = generate_source(rng, split=split, config=config.sampling,
                objective=objective, wallpaper_assets=wallpaper_assets)
            fields["source_mode"] = provenance["scene_mode"]
            fields["objective_source_mode"] = f"{objective}|{provenance['scene_mode']}"
            native_boards = provenance['native_annotations']['boards']
            games = [w['content'] for w in provenance['fitted_scene']['windows'] if w['type'] == 'minesweeper']
            requested_games = [w['content'] for w in provenance['requested_scene']['windows'] if w['type'] == 'minesweeper']
            if requested_games:
                boards = [board_factors(requested_games[0])]
            if provenance['board_ids'] and provenance['board_ids'][0] in excluded:
                retries['identity_overlap'] += 1
                attempts.observe(fields, boards, 'rejected', 'identity_overlap')
                continue
            tile, geometry, preprocessing = preprocess_observation(
                image, annotations, provenance, rng, intent, config.sampling.observation
            )
        except SourceRejected as exc:
            last_error = exc
            fields["source_mode"] = getattr(exc, "scene_mode", fields["source_mode"])
            if fields["source_mode"] is not None:
                fields["objective_source_mode"] = f"{objective}|{fields['source_mode']}"
            fields["interpolation"] = provenance.get("observation_interpolation")
            if hasattr(exc, "sampled_games"):
                boards = [board_factors(game) for game in exc.sampled_games]
            reason = exc.reason
            retries[reason] += 1
            attempts.observe(fields, boards, 'rejected', reason)
            continue
        fields['interpolation'] = preprocessing['interpolation']
        attempts.observe(fields, boards, 'accepted')
        attempts.finish_sample(attempt + 1, {
            "objective_type": objective,
            "polarity": "positive" if positive else "negative",
            "pitch_bin": str(tuple(intent["pitch_band"])),
            "desired_pitch": intent.get("desired_pitch"),
        })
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
            'style', 'theme', 'status', 'starting_marker_positions', 'requested_cell_size', 'resolved_cell_size', 'style_parameters')}
    known_box = preprocessing.pop('known_box')
    known_fraction = preprocessing.pop('known_pixel_fraction')
    record = {'known_box': known_box, 'known_pixel_fraction': known_fraction,
              'sample_id': sample_id, 'split': split, 'objective': objective, 'category': objective,
              'observation_intent': intent,
              'selection_seed': selection_seed, 'attempt_seed': attempt_seed, 'attempt': attempt,
              'retries': dict(retries), 'board_id': board['board_id'] if board else None,
              'board_dimensions': [board['rows'], board['columns']] if board else None,
              'geometry': asdict(geometry) if geometry else None, 'source': source,
              'preprocessing': preprocessing, 'final_size': tile.size,
              'complete': not any(preprocessing['truncated_sides'].values()) if geometry else None,
              'scene_mode': provenance['scene_mode'],
              'effective_pitch_x': geometry.pitch_x if geometry else None,
              'effective_pitch_y': geometry.pitch_y if geometry else None}
    record.update(sample_fractions(tile.size, geometry, known_box))
    folder = Path(task['root']) / split
    export_png(tile, folder / f'{sample_id}.png', encoder='pillow', compression=config.png_compression)
    write_json(folder / f'{sample_id}.json', record)
    return {'record': record, 'attempt_diagnostics': attempts}


def generate_dataset(destination, config=None):
    """Generate an independent source per tile with shared assets prepared before workers start."""
    config = GenerationConfig() if config is None else GenerationConfig.from_dict(config.to_dict())
    started = perf_counter()
    with export_directory(destination) as root:
        return _export(root, config, started=started)


def _prepare_assets(config):
    if not (config.train or config.val or config.test):
        return {}
    observation = config.sampling.observation
    active = {
        'negative': observation.negative_probability > 0,
        'boundary': observation.negative_probability < 1 and observation.boundary_probability > 0,
        'interior': observation.negative_probability < 1 and observation.boundary_probability < 1,
    }
    desktop = any(enabled and observation.source_mode_weights[key].get('desktop', 0)
                  for key, enabled in active.items())
    weights = config.sampling.policy.desktop.wallpaper_type_weights
    categories = tuple(key for key in ('artwork', 'photographs') if desktop and weights.get(key, 0))
    return prepare_generation_assets(wallpapers=categories)


def _export(root, config, *, started):
    metadata = {'generator': 'phase-grid-v1', 'generator_revision': GENERATOR_REVISION,
                'representation_id': REPRESENTATION_ID, 'experiment': 'grid-geometry', 'dataset_name': root.name, **config.to_dict(),
                'input_size': INPUT_SIZE,
                'effective_positive_policy': effective_source_policy(config.sampling, 'positive').to_dict(),
                'effective_negative_policy': effective_source_policy(config.sampling, 'negative').to_dict(),
                'provenance': run_provenance(Path(__file__).resolve().parent, 'grid-geometry'), 'status': 'incomplete'}
    metadata['provenance']['fonts'] = {'resolution': 'local font faces resolved during sampling and rendering'}
    metadata['provenance']['wallpaper_assets'] = {'resolution': 'shared wallpaper getter'}
    metadata['config_sha256'] = config_fingerprint(metadata)
    write_json(root / 'config.json', metadata)
    for split in ('train', 'val', 'test'):
        (root / split).mkdir()
    accepted = AcceptedStatistics()
    overall, per_split, statistics, ids_by_split = AttemptCounters(), {}, {}, {}
    all_ids = set()
    assets = _prepare_assets(config)
    pool = worker_pool(config.workers, _generate_one, config=config, wallpaper_assets=assets)
    with tempfile.TemporaryDirectory(prefix='phase-identities-') as temporary, pool as collect:
        with (root / 'manifest.jsonl').open('w', encoding='utf-8') as manifest:
            for split in ('train', 'val', 'test'):
                count = getattr(config, split)
                exclusion = publish_exclusion_snapshot(temporary, split, all_ids)
                tasks = indexed_tasks(split, count, exclusion, root=str(root))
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
    attempt_summary["conventions"]["objective_histograms"] = {
        "unit": "one selected objective per successful output sample",
        "desired_pitch_edges": BINS["pitch"],
        "pitch_band": "configured selected band; negative bands are reference scaling parameters",
    }
    for group, counters in ((attempt_summary["overall"], overall),
                            *((attempt_summary["splits"][split], per_split[split])
                              for split in ("train", "val", "test"))):
        group["conditional_source_mode_by_objective"] = attempt_conditionals(counters)
    for group in (attempt_summary['overall'], *attempt_summary['splits'].values()):
        group['acceptance_rate'] = group['accepted'] / group['attempted'] if group['attempted'] else None
    result = {'configured': configured_distributions(metadata),
              'splits': statistics,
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
