"""Export reproducible complete-board observations and their diagnostics."""
from collections import Counter
from pathlib import Path
import json
import tempfile
from time import perf_counter

from synthetic_scenes.generation import excluded_boards, worker_pool, write_json as _write_json
from synthetic_scenes.provenance import run_provenance

from .generation_config import GenerationConfig
from .generation_report_next import GenerationReport
from .constants import SPLITS
from .schema import (EVALUATION_POLICY, INCOMPLETE_MARKER, SCHEMA_VERSION, SCHEMA3_GENERATOR_REVISION, config_fingerprint,
                     label_contract, validate_annotation, validate_manifest)
from .schema_v3 import build_annotation
from synthetic_scenes.source_rejection import SourceRejected
from .source import generate_source

GENERATOR_REVISION = SCHEMA3_GENERATOR_REVISION
REPORT_NAME = "generation_report.json"


class GenerationExhaustedError(RuntimeError):
    """The configured retry budget could not fill one requested sample."""


def _manifest(destination, config):
    provenance = run_provenance(Path(__file__).resolve().parent, "cell-recognition")
    revision = provenance['source']['commit'] or 'unavailable'
    version = provenance['environment']['dependencies'].get('synthetic-scenes') or 'unavailable'
    provenance['environment']['fonts'] = {'resolution': 'local font faces resolved during sampling and rendering'}
    return {'schema_version': SCHEMA_VERSION, 'dataset_name': destination.name,
            'evaluation_policy': EVALUATION_POLICY, 'labels': label_contract(),
            'generation_config': config.to_dict(), 'config_sha256': config_fingerprint(config),
            'provenance': {'generator_revision': GENERATOR_REVISION,
                           'renderer_revision': f'synthetic-scenes@{version}:{revision}',
                           'source_revision': revision,
                           'environment': {**provenance['environment'], 'source': provenance['source']}}}


def _write_observation(directory, image, annotation, compression):
    pending = directory.with_name(f'.{directory.name}.pending')
    pending.mkdir()
    image.save(pending / 'image.png', format='PNG', compress_level=compression)
    _write_json(pending / 'annotation.json', annotation)
    pending.rename(directory)


def _generate_one(task, *, root, config, manifest):
    """Generate one sample in the worker, retaining collected retry accounting."""
    split, index = task['split'], task['index']
    sample_id = f'{index:06d}'
    excluded = excluded_boards(task['excluded_path'])
    reasons = Counter()
    attempts = 0
    last_detail = None
    try:
        for attempt in range(config.max_attempts):
            attempts += 1
            try:
                image, annotations, provenance = generate_source(split=split, index=index, attempt=attempt, config=config)
                annotation = build_annotation(image, annotations, provenance, split=split, sample_id=sample_id,
                                              config_sha256=manifest['config_sha256'], attempt=attempt)
                owner = excluded.get(annotation['source']['board_id'])
                if owner is not None:
                    raise SourceRejected(f'Minefield already belongs to {owner}', reason='cross_split_board')
            except SourceRejected as exc:
                reasons[exc.reason] += 1
                last_detail = str(exc)
                continue
            validate_annotation(annotation, manifest=manifest)
            _write_observation(Path(root) / split / sample_id, image, annotation, config.png_compression)
            return {'split': split, 'sample_id': sample_id, 'attempt': attempt, 'attempts': attempts,
                    'reasons': dict(reasons), 'annotation': annotation, 'error': None}
        raise GenerationExhaustedError(f'{split}/{sample_id} exhausted {config.max_attempts} attempts '
                                       f'({dict(reasons)}); last rejection: {last_detail}')
    except Exception as exc:
        return {'split': split, 'sample_id': sample_id, 'attempt': attempts - 1, 'attempts': attempts,
                'reasons': dict(reasons), 'annotation': None, 'error': exc}


def generate_dataset(destination: str | Path, config: GenerationConfig | None = None) -> dict:
    """Export schema 3 boards using bounded workers and split-safe identities."""
    if config is None:
        config = GenerationConfig()
    if not isinstance(config, GenerationConfig):
        raise TypeError('config must be a GenerationConfig')
    config = GenerationConfig.from_dict(config.to_dict())
    root = Path(destination).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f'Dataset destination is not empty: {root}')
    manifest = _manifest(root, config)
    validate_manifest(manifest)
    report = GenerationReport(config, root.name, GENERATOR_REVISION, manifest['config_sha256'])
    root.mkdir(parents=True, exist_ok=True)
    marker = root / INCOMPLETE_MARKER
    with marker.open('x', encoding='utf-8') as stream:
        json.dump({'config_sha256': manifest['config_sha256'], 'generation_config': config.to_dict()}, stream)
        stream.write('\n')
    split = sample_id = attempt = None
    try:
        for name in SPLITS:
            (root / name).mkdir()
        with (tempfile.TemporaryDirectory(prefix='cell-identities-') as temporary,
              worker_pool(config.workers, _generate_one, root=str(root), config=config, manifest=manifest) as collect):
            for split in SPLITS:
                sample_id = attempt = None
                started = perf_counter()
                count = getattr(config, split)
                exclusion = Path(temporary) / f'{split}.json'
                _write_json(exclusion, report.board_splits)
                tasks = ({'split': split, 'index': index, 'excluded_path': str(exclusion)} for index in range(count))
                try:
                    with collect(tasks, split=split, count=count, unit='board', progress=config.progress) as results:
                        for item in results:
                            sample_id, attempt = item['sample_id'], item['attempt']
                            report.record(split, item['attempts'], item['reasons'])
                            if item['error'] is not None:
                                raise item['error']
                            annotation = item['annotation']
                            owner = report.board_splits.get(annotation['source']['board_id'])
                            if owner is not None and owner != split:
                                raise RuntimeError(f'Worker accepted a board belonging to {owner}')
                            state_owner = report.state_splits.get(annotation['source']['game_state_id'])
                            if state_owner is not None and state_owner != split:
                                raise RuntimeError(f'Worker accepted a game state belonging to {state_owner}')
                            report.accept(split, annotation)
                finally:
                    report.splits[split]['duration_seconds'] = perf_counter() - started
                if report.splits[split]['exported_boards'] != count:
                    raise RuntimeError(f'Exported board count does not match {split}')
        summary = report.summary('complete')
        _write_json(root / REPORT_NAME, summary)
        _write_json(root / 'dataset.json', manifest)
        marker.unlink()
        return summary
    except (Exception, KeyboardInterrupt) as exc:
        if hasattr(exc, 'generation_sample_id'):
            sample_id, attempt = exc.generation_sample_id, None
        failure = {'type': type(exc).__name__, 'message': str(exc), 'split': split,
                   'sample_id': sample_id, 'attempt': attempt,
                   'accounting': 'collected results only; additional worker-published files may exist'}
        try:
            _write_json(root / REPORT_NAME, report.summary('failed', failure))
        except OSError as report_error:
            exc.add_note(f'Could not write {REPORT_NAME}: {report_error}')
        raise
