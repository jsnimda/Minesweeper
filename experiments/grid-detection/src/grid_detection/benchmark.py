"""Benchmark the production per-scene pipeline without retaining images.

Modes are 'render', 'encode' (PNG in memory), and 'export' (temporary dataset).
Reported logical RGB throughput is not physical memory bandwidth; encoded
throughput is not an SSD bandwidth measurement.
"""
from pathlib import Path
import tempfile
from time import perf_counter


from synthetic_scenes.generation_config import (DEFAULT_SEED, DEFAULT_WORKERS, DEFAULT_PNG_COMPRESSION,
    DEFAULT_PNG_ENCODER, DEFAULT_PROGRESS, validate_counts_and_seed, validate_workers_and_attempts,
    validate_generation_png, validate_progress)

from .dataset.generator import (_board_splits, _desktop_requested,
                                generate_dataset, prepare_assets, prepare_fonts, run_splits)
from .dataset.sampler import resolve_sampling


def benchmark(*, mode='render', scenes=20, seed=DEFAULT_SEED, workers=DEFAULT_WORKERS,
              png_compression=DEFAULT_PNG_COMPRESSION, png_encoder=DEFAULT_PNG_ENCODER, augment=True, max_attempts=20, progress=DEFAULT_PROGRESS, sampling=None):
    if mode not in ('render', 'encode', 'export'):
        raise ValueError('mode must be render, encode or export')
    validate_counts_and_seed(scenes, 0, 0, seed)
    validate_workers_and_attempts(workers, max_attempts)
    validate_generation_png(png_encoder, png_compression)
    validate_progress(progress)
    sampling = resolve_sampling(sampling)
    assets = prepare_assets(sampling) if scenes and mode != 'export' else {}
    fonts = (prepare_fonts(sampling, _board_splits(sampling, [('train', scenes)]),
                           desktop=_desktop_requested(sampling, [('train', scenes)]))
             if mode != 'export' else None)
    with tempfile.TemporaryDirectory(prefix='yolo-benchmark-') as temp:
        start = perf_counter()
        if mode == 'export':
            stats = generate_dataset(Path(temp) / 'dataset', train=scenes, val=0, test=0,
                seed=seed, workers=workers, png_compression=png_compression, png_encoder=png_encoder,
                augment=augment, max_attempts=max_attempts, progress=progress, sampling=sampling)
        else:
            stats = run_splits([('train', scenes)], seed=seed, workers=workers,
                png_compression=png_compression, png_encoder=png_encoder, augment=augment, max_attempts=max_attempts,
                scene_details=False, progress=progress, mode=mode, assets=assets, sampling=sampling,
                fonts=fonts)
        elapsed = perf_counter() - start
    counts = stats['train']['counts']
    pixels = counts.get('pixels', 0)
    raw = pixels * 3
    encoded = counts.get('encoded_bytes', 0)
    result = {'mode': mode, 'accepted_scenes': counts.get('scenes', 0),
        'seconds': elapsed, 'images_per_second': counts.get('scenes', 0) / elapsed,
        'pixels': pixels, 'megapixels_per_second': pixels / elapsed / 1_000_000,
        'logical_rgb_bytes': raw, 'logical_rgb_MiB_per_second': raw / elapsed / 2**20,
        'workers': workers, 'png_compression': png_compression, 'png_encoder': png_encoder,
        'retries': counts.get('retries', 0),
        'placement_retries': counts.get('placement_retries', 0),
        'minefield_overlap_retries': counts.get('minefield_overlap_retries', 0),
        'assets_prepared_before_timing': mode != 'export', 'process_startup_included': workers > 1 and scenes > 0}
    if mode != 'render':
        result.update(encoded_bytes=encoded, encoded_MiB_per_second=encoded / elapsed / 2**20,
                      compression_ratio=raw / encoded if encoded else None)
    return result
