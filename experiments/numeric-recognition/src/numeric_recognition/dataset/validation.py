"""Read-only verification of exported numeric datasets."""

from copy import deepcopy
from pathlib import Path
import math

from tqdm.auto import tqdm
from synthetic_scenes.generation import sample_attempt_seed
from synthetic_scenes.augmentation import RESAMPLING_METHODS
from synthetic_scenes.sampling.policies.capture import CapturePolicy
from synthetic_scenes.sampling.utils import validate_weights
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy

from .crops import input_size, validate_display
from .generation_config import GenerationConfig, SPLITS, sample_assignments
from .loader import NumericDataset


def _read_configuration(data):
    """Translate legacy numeric metadata only for read-only dataset verification."""
    sampling = data["sampling"]
    capture = sampling["capture"]
    fields = ("resampling_weights", "upsampling_weights", "downsampling_weights")
    legacy = {"NEAREST", "BILINEAR", "BICUBIC", "LANCZOS", "BOX", "HAMMING"}
    if "resampling_weights" in capture or any(legacy.intersection(capture.get(field, {})) for field in fields):
        data = deepcopy(data)
        sampling = data["sampling"]
        capture = sampling["capture"]
        if "resampling_weights" in capture:
            if "upsampling_weights" in capture or "downsampling_weights" in capture:
                raise ValueError("Mixed historical and directional capture weights")
            weights = capture.pop("resampling_weights")
            capture.update(upsampling_weights=weights, downsampling_weights=weights)
        retired = False
        for field in fields:
            if field in capture:
                weights = capture[field]
                validate_weights(weights, legacy if legacy.intersection(weights) else set(RESAMPLING_METHODS), field)
                retired |= bool({"BOX", "HAMMING"}.intersection(weights))
                capture[field] = {name.lower(): weight for name, weight in weights.items()}
        if retired:
            # Verification uses saved crops, never replaying retired Pillow filters.
            # Validate the other capture settings with an unused default distribution.
            for field in fields:
                capture.pop(field, None)
            sampling["capture"] = CapturePolicy(**{
                **capture, "blur_weights": dict(capture["blur_weights"]),
                "jpeg_quality_weights": dict(capture["jpeg_quality_weights"]),
            }).to_dict()
    if "probability" in sampling["legibility"]:
        # Verification uses counts and assignments, never replays historical fitting.
        data = deepcopy(data)
        sampling = data["sampling"]
        old = sampling["legibility"]
        probability = old.pop("probability")
        if type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError("Invalid historical legibility probability")
        if "min_glyph_height" in old:
            if type(old.pop("glyph_requires_symbol_activation", None)) is not bool:
                raise ValueError("Invalid historical glyph activation")
        else:
            mode = old.pop("glyph_mode", None)
            heights = {None: 5., "off": None, "safe": 8., "extended": 5.}
            if mode not in heights:
                raise ValueError("Invalid historical glyph mode")
            old["min_glyph_height"] = heights[mode]
        for key in ("min_flag_size", "min_mine_size"):
            if key in old and old[key] is None:
                raise ValueError("Invalid historical symbol minimum")
        if not {"min_flag_size", "min_mine_size"}.intersection(old):
            old.update(min_flag_size=(3, 5), min_mine_size=(5, 5))
    if "generation_mode" in sampling["gameplay"]:
        data = deepcopy(data)
        sampling = data["sampling"]
        gameplay = sampling["gameplay"]
        if gameplay.pop("generation_mode") != "normal":
            raise ValueError("Invalid historical numeric gameplay mode")
        bounds = gameplay.pop("question_mark_count_range")
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(type(x) is not int or x < 1 for x in bounds) or bounds[0] > bounds[1]):
            raise ValueError("Invalid historical question mark count range")
        # Numeric verification uses the saved assignments and crops, without replaying games.
        sampling["gameplay"] = GameplayPolicy(**gameplay).to_dict()
    if "min_native_size" in sampling["board"]:
        data = deepcopy(data)
        board = data["sampling"]["board"]
        if "min_native_cell_size" in board or "resolution" in board:
            raise ValueError("Conflicting native cell size minima")
        board["min_native_cell_size"] = board.pop("min_native_size")
        return GenerationConfig.from_dict(data)
    if "resolution" not in sampling["board"]:
        return GenerationConfig.from_dict(data)

    data = deepcopy(data)
    sampling = data["sampling"]
    board = sampling["board"]
    snapshot = board.pop("resolution")
    limits = dict(snapshot["caps"])
    categories = board["board_dimension_distribution"]
    if (board["target_pitch"] or len(limits) != len(snapshot["caps"])
            or set(limits) != {item["range"][1] for item in categories.values()}):
        raise ValueError("Incompatible historical numeric resolution policy")
    board.update(min_native_cell_size=snapshot["native_minimum"],
                 min_target_pitch=snapshot["target_minimum"]["safe"],
                 native_cell_size_distribution=[[band, 1] for band in snapshot["bands"]
                                                if band[0] >= snapshot["native_minimum"]],
                 target_pitch_distribution=[[band, 1] for band in snapshot["bands"]],
                 resolution_caps={name: limits[item["range"][1]] for name, item in categories.items()})
    return GenerationConfig.from_dict(data)


def validate_dataset(root, *, verify_images=True, progress=True):
    """Validate saved settings, assignments, seed isolation, crops and optionally PNGs."""
    root = Path(root)
    datasets = {split: NumericDataset(root, split) for split in SPLITS}
    descriptor = datasets['train'].descriptor
    config = _read_configuration(descriptor['configuration'])
    source_seeds = set()
    sizes = {}
    for split, dataset in datasets.items():
        if dataset.descriptor != descriptor or len(dataset) != getattr(config, split):
            raise ValueError(f'Saved configuration or count differs: {split}')
        assignments = sample_assignments(config.seed, split, len(dataset))
        expected = {record['image'] for record in dataset.records}
        actual = {path.relative_to(dataset.directory).as_posix()
                  for path in (dataset.directory / 'images').iterdir() if path.is_file()}
        if expected != actual:
            raise ValueError(f'Image directory and manifest disagree: {split}')
        sizes[split] = 0
        for index, record in enumerate(tqdm(dataset.records, desc=f'Verify {split}', unit='crop', disable=not progress)):
            if (record['style'], record['component']) != assignments[index]:
                raise ValueError(f'Unexpected assignment: {split}/{record["id"]}')
            if record['source'].get('render_mode', 'full_region') != config.render_mode:
                raise ValueError(f'Unexpected render mode: {split}/{record["id"]}')
            if record['attempts'] > config.max_attempts:
                raise ValueError(f'Attempt limit exceeded: {split}/{record["id"]}')
            seed = record['source']['attempt_seed']
            expected_seed = sample_attempt_seed(config.seed, split, index, record['attempts'] - 1, 'source')
            if seed != expected_seed or seed in source_seeds:
                raise ValueError(f'Unexpected or repeated source seed: {split}/{record["id"]}')
            source_seeds.add(seed)
            validate_display(record, (0, 0, *record['size']), min_ink_height=config.min_ink_height,
                             min_ink_width=config.min_ink_width, min_ink_gap=config.min_ink_gap,
                             legacy_thresholds='numeric_legibility' not in record['source'])
            diagnostic = record['source'].get('numeric_legibility')
            if diagnostic is not None and not diagnostic['after']['minimum_met']:
                raise ValueError(f'Unmet saved numeric legibility target: {split}/{record["id"]}')
            if config.min_ink_gap:
                gaps = (diagnostic or {}).get('after', {}).get('gaps')
                if (gaps is None or gaps['minimum'] != config.min_ink_gap
                        or any(len(gaps[k]) != len(record['text']) - 1 or any(not math.isfinite(g) or g + 1e-7 < config.min_ink_gap for g in gaps[k])
                               for k in ('native', 'captured'))):
                    raise ValueError(f'Unmet saved ink gap target: {split}/{record["id"]}')
                # Recompute captured gaps from saved boxes; compare against
                # native geometry using the actual rounded capture scale.
                inks = [c['ink_box'] for c in record['characters']]
                scale = record['source']['captured_size'][0] / record['source']['native_size'][0]
                for a, b, native_gap, captured_gap in zip(inks, inks[1:], gaps['native'], gaps['captured']):
                    measured = b[0] - a[2]
                    if not (math.isclose(measured, captured_gap, abs_tol=1e-5)
                            and math.isclose(measured, native_gap * scale, abs_tol=1e-5)):
                        raise ValueError(f'Ink gap diagnostics disagree: {split}/{record["id"]}')
            sizes[split] += (dataset.directory / record['image']).stat().st_size
            if verify_images:
                image, _ = dataset[index]
                if image.size != input_size(record['size']):
                    raise ValueError(f'Unexpected model input size: {split}/{record["id"]}')
    return datasets, sizes
