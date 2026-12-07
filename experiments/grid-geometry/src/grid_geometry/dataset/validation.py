"""Validate completed PhaseGrid datasets for inspection and training."""
import json
import math
from pathlib import Path

from .loader import inspect_dataset

SPLITS = ("train", "val", "test")


def validate_saved_dataset(root):
    """Check dataset identity without scanning samples."""
    root = Path(root)
    if (root / "_INCOMPLETE").exists():
        raise ValueError("dataset generation is incomplete")
    for name in ("config.json", "manifest.jsonl", "statistics.json"):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    metadata = json.loads((root / "config.json").read_text())
    revision = metadata.get("generator_revision")
    if type(revision) is not int or revision not in (2, 3, 4, 5, 6, 7):
        raise ValueError("Unsupported generator_revision")
    if revision in (3, 4, 5, 6, 7):
        from hashlib import sha256
        excluded = {"config_sha256", "dataset_name", "workers", "progress", "provenance", "status"}
        def digest(excluded_fields):
            semantic = {key: value for key, value in metadata.items() if key not in excluded_fields}
            payload = json.dumps(semantic, sort_keys=True, separators=(",", ":"), allow_nan=False)
            return sha256(payload.encode("utf-8")).hexdigest()
        valid = (digest(excluded | {"png_compression"}),) if revision in (4, 5, 6, 7) else (digest(excluded | {"png_compression"}), digest(excluded))
        if metadata.get("config_sha256") not in valid:
            raise ValueError("Invalid geometry config_sha256")
    for key, expected in {"experiment": "grid-geometry", "generator": "phase-grid-v1",
                          "status": "complete"}.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Dataset {key}: expected {expected!r}, got {metadata.get(key)!r}")
    if revision in (4, 5, 6, 7):
        from copy import deepcopy
        policy = metadata['sampling']['policy']
        for name, count in (('effective_positive_policy', 1), ('effective_negative_policy', 0)):
            expected = deepcopy(policy)
            expected['board']['board_count_weights'] = [[count, 1]]
            if metadata.get(name) != expected:
                raise ValueError(f'invalid {name}')
        if tuple(metadata.get('input_size', ())) != (384, 384):
            raise ValueError('invalid inference input_size')
        if metadata['inference_preprocessing']['input_size'] != metadata['input_size']:
            raise ValueError('inconsistent inference input_size')
    return metadata


def validate_dataset(root):
    """Validate a completed dataset, including intentionally empty splits."""
    destination = Path(root)
    metadata = validate_saved_dataset(destination)
    if tuple(metadata["input_size"]) != (384, 384):
        raise ValueError("This workflow requires the model-compatible 384 x 384 input size")
    verification = inspect_dataset(destination)
    statistics = json.loads((destination / "statistics.json").read_text())
    with (destination / "manifest.jsonl").open() as manifest:
        records = [json.loads(line) for line in manifest if line.strip()]
    splits = SPLITS
    unavailable = []
    def optional_check(label, value):
        if value is None:
            unavailable.append(label)
        if value is False:
            raise ValueError(f"Integrity failure: {label}")

    for record in records:
        split, name = record["split"], record["sample_id"]
        if split not in splits or Path(name).name != name:
            raise ValueError(f"Integrity failure: invalid manifest identity {split}/{name}")
        saved = json.loads((destination / split / f"{name}.json").read_text())
        if saved != record:
            raise ValueError(f"Integrity failure: manifest metadata differs for {split}/{name}")
        if metadata['generator_revision'] in (4, 5, 6, 7):
            _validate_new_record(record, metadata)
    for split in splits:
        actual = sum(r.get("split") == split for r in records)
        accepted = statistics.get("accepted", {}).get("splits", {}).get(split, {}).get("totals", {}).get("images")
        optional_check(f"{split} accepted images", accepted == actual if accepted is not None else None)
        legacy = statistics.get("splits", {}).get(split, {})
        if metadata['generator_revision'] in (4, 5, 6, 7):
            from collections import Counter
            expected_objectives = dict(Counter(r['objective'] for r in records if r['split'] == split))
            if legacy.get('objectives') != expected_objectives or legacy.get('samples') != actual:
                raise ValueError(f'Integrity failure: {split} objective statistics')
            if accepted is None and actual == 0:
                accepted = 0
            if accepted != actual:
                raise ValueError(f'Integrity failure: {split} accepted images')
        optional_check(f"{split} statistics samples", legacy["samples"] == actual if "samples" in legacy else None)
        attempt = statistics.get("attempts", {}).get("splits", {}).get(split)
        if attempt and all(k in attempt for k in ("attempted", "accepted", "rejected")):
            ok = attempt["attempted"] == attempt["accepted"] + attempt["rejected"] and attempt["accepted"] == actual
            if "retries" in legacy: ok = ok and sum(legacy["retries"].values()) == attempt["rejected"]
            optional_check(f"{split} source attempts", ok)
        else:
            optional_check(f"{split} source attempts", None)
            if metadata['generator_revision'] in (4, 5, 6, 7):
                raise ValueError(f'Integrity failure: missing {split} attempt statistics')
    accepted_all = statistics.get("accepted", {}).get("overall", {}).get("totals", {}).get("images")
    optional_check("overall accepted images", accepted_all == len(records) if accepted_all is not None else None)
    attempt_all = statistics.get("attempts", {}).get("overall")
    if attempt_all and all(k in attempt_all for k in ("attempted", "accepted", "rejected")):
        optional_check("overall source attempts", attempt_all["attempted"] == attempt_all["accepted"] + attempt_all["rejected"] and attempt_all["accepted"] == len(records))
    else:
        optional_check("overall source attempts", None)
        if metadata['generator_revision'] in (4, 5, 6, 7):
            raise ValueError('Integrity failure: missing overall attempt statistics')

    if metadata['generator_revision'] in (4, 5, 6, 7):
        print('Dataset validation passed.')
        return verification

    positives = [r for r in records if r.get("board_id") is not None]
    pitch_checked = category_checked = 0
    for r in positives:
        requested, x, y, aspect = (r.get(k) for k in ("requested_pitch", "effective_pitch_x", "effective_pitch_y", "anisotropy_ratio"))
        if all(v is not None for v in (requested, x, y, aspect)):
            pitch_checked += 1
            if not (math.isclose(x, requested, rel_tol=1e-7, abs_tol=1e-7) and math.isclose(y, requested * aspect, rel_tol=1e-7, abs_tol=1e-7)):
                raise ValueError(f"Integrity failure: requested/realized pitch for {r['split']}/{r['sample_id']}")
        if r.get("requested_category") is not None and r.get("category") is not None:
            category_checked += 1
            if r["requested_category"] != r["category"]:
                raise ValueError(f"Integrity failure: requested/realized crop category for {r['split']}/{r['sample_id']}")
            crop, original = r.get("crop"), r.get("original_geometry")
            if crop and original and original.get("visible_box"):
                left, top, right, bottom = original["visible_box"]
                sides = sum((crop[0] < left < crop[2], crop[0] < right < crop[2],
                             crop[1] < top < crop[3], crop[1] < bottom < crop[3]))
                if sides != {"complete": 4, "interior": 0, "side": 1, "corner": 2}.get(r["category"]):
                    raise ValueError(f"Integrity failure: crop geometry for {r['split']}/{r['sample_id']}")
    if not pitch_checked: unavailable.append("requested/realized pitch")
    if not category_checked: unavailable.append("requested/realized crop category")
    budget = metadata.get("standalone_source_budget")
    standalone = [r for r in records if r.get("scene_mode") == "game" and r.get("source_size")]
    if budget is not None:
        violations = [r for r in standalone if max(r["source_size"]) > budget["max_dimension"] or r["source_size"][0] * r["source_size"][1] > budget["max_pixels"]]
        optional_check(f"standalone source budget ({len(standalone)} checked)", not violations if standalone else None)
    else:
        unavailable.append("standalone source budget")
    print("Dataset validation passed." + (" Unavailable checks: " + ", ".join(unavailable) if unavailable else ""))
    return verification


def _validate_new_record(record, config):
    from .targets import PhaseGeometry
    objective = record.get('objective')
    if objective not in ('positive', 'negative', 'hard_negative'):
        raise ValueError('invalid sample objective')
    if record.get('category') != objective:
        raise ValueError('objective and category disagree')
    board_id, geometry = record.get('board_id'), record.get('geometry')
    if (objective == 'positive') != (isinstance(board_id, str) and bool(board_id) and geometry is not None):
        raise ValueError('objective, board identity and geometry disagree')
    if objective != 'positive' and (board_id is not None or geometry is not None or record.get('board_dimensions') is not None):
        raise ValueError('negative sample has board geometry')
    if tuple(record.get('final_size', ())) != tuple(config['input_size']):
        raise ValueError('invalid final sample size')
    if any(key in record for key in ('known_box', 'known_mask', 'known_pixel_fraction')):
        raise ValueError('unexpected padding metadata')
    if type(record.get('attempt')) is not int or record['attempt'] < 0 or record['attempt'] >= config['max_attempts']:
        raise ValueError('invalid attempt identity')
    expected_seed = f"{config['seed']}:{record['split']}:{int(record['sample_id'])}:{record['attempt']}:scene"
    expected_selection = f"{config['seed']}:{record['split']}:{int(record['sample_id'])}:0:selection"
    if record.get('attempt_seed') != expected_seed or record.get('selection_seed') != expected_selection:
        raise ValueError('invalid deterministic seed')
    if sum(record.get('retries', {}).values()) != record['attempt']:
        raise ValueError('attempt and retry counts disagree')
    preprocessing, source = record['preprocessing'], record['source']
    if preprocessing.get('objective') != objective or source.get('scene_mode') != record.get('scene_mode'):
        raise ValueError('inconsistent source or preprocessing objective')
    for key in ('native_size', 'captured_size'):
        size = source.get(key)
        if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
            raise ValueError(f'invalid source {key}')
    scale = preprocessing.get('actual_scale')
    if (not isinstance(scale, list) or len(scale) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in scale)):
        raise ValueError('invalid preprocessing scales')
    if objective == 'positive':
        settings = config['inference_preprocessing']
        valid_scales = [settings['initial_scale'] * settings['scale_multiplier'] ** i
                        for i in range(settings['max_scale_trials'])]
    else:
        valid_scales = [item[0] for item in config['inference_preprocessing']['negative_scale_weights']]
    if preprocessing.get('nominal_scale') not in valid_scales:
        raise ValueError('invalid nominal preprocessing scale')
    if objective != 'positive' and source['scene_mode'] != 'desktop':
        raise ValueError('negative source must be desktop')
    if objective == 'hard_negative' and not source.get('designated_application'):
        raise ValueError('hard negative lacks designated application')
    if objective == 'positive':
        g = PhaseGeometry(**geometry)
        bounds = config['inference_preprocessing']
        if not all(bounds['min_pitch'] <= p <= bounds['max_pitch'] for p in (g.pitch_x, g.pitch_y)):
            raise ValueError('unsupported effective pitch')
        dims = record.get('board_dimensions')
        if not isinstance(dims, list) or len(dims) != 2 or any(type(n) is not int or n < 1 for n in dims):
            raise ValueError('invalid board dimensions')
        if source.get('native_board', {}).get('board_id') != board_id:
            raise ValueError('source board identity disagrees')
        if [source['native_board'].get('rows'), source['native_board'].get('columns')] != dims:
            raise ValueError('source board dimensions disagree')
        if any(not math.isclose(record.get('effective_pitch_' + axis, 0), value, rel_tol=1e-9, abs_tol=1e-9)
               for axis, value in (('x', g.pitch_x), ('y', g.pitch_y))):
            raise ValueError('effective pitches disagree with geometry')
    from .targets import phase_targets
    target, phase, occupancy = phase_targets(tuple(config['input_size']), PhaseGeometry(**geometry) if geometry else None,
        transition_ratio=config['transition_ratio'], occupancy_mode=config.get('occupancy_target_mode', 'smooth'))
    if not occupancy.all():
        raise ValueError('occupancy supervision is not full-canvas')
    actual_fractions = {'grid_occupancy_fraction': float(target[4].mean()),
                        'grid_coverage_fraction': float(phase.mean()) if geometry else None,
                        'phase_supervision_fraction': float(phase.mean()) if geometry else None}
    for key, expected in actual_fractions.items():
        value = record.get(key)
        if (expected is None and value is not None) or (expected is not None and
                (type(value) not in (int, float) or not math.isclose(value, expected, abs_tol=1e-7))):
            raise ValueError(f'inconsistent {key}')
    for key in ('grid_occupancy_fraction', 'grid_coverage_fraction', 'phase_supervision_fraction'):
        value = record.get(key)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError(f'invalid {key}')


def validate_training_dataset(root):
    """Require full integrity and nonempty splits for training."""
    verification = validate_dataset(root)
    if any(verification["split_counts"][split] == 0 for split in SPLITS):
        raise ValueError("The complete workflow requires nonempty train, val and test splits")
    return verification
