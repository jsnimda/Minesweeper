"""Validate completed PhaseGrid datasets for inspection and training."""
import json
import math
from pathlib import Path

from PIL import Image

from .config_identity import SUPPORTED_REVISIONS, config_fingerprint
from .targets import sample_fractions, validate_boundary_parameters, validate_known_box
from ..representation import REPRESENTATION_ID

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
    if type(revision) is not int or revision not in SUPPORTED_REVISIONS:
        raise ValueError("Unsupported generator_revision")
    if metadata.get("representation_id") != REPRESENTATION_ID:
        raise ValueError("incompatible dataset representation")
    validate_boundary_parameters(metadata.get("boundary_width_ratio"), metadata.get("boundary_min_width"))
    if metadata.get("config_sha256") != config_fingerprint(metadata):
        raise ValueError("Invalid geometry config_sha256")
    for key, expected in {"experiment": "grid-geometry", "generator": "phase-grid-v1",
                          "status": "complete"}.items():
        if metadata.get(key) != expected:
            raise ValueError(f"Dataset {key}: expected {expected!r}, got {metadata.get(key)!r}")
    # Dataset validation remains usable without the generation-only package.
    from copy import deepcopy
    policy = metadata["sampling"]["policy"]
    capture = policy["capture"]
    if capture["resize_probability"] != 0.0:
        raise ValueError("geometry generation requires capture resize_probability=0.0")
    supported = {"NEAREST", "BILINEAR", "BICUBIC", "LANCZOS"}
    if "resampling_weights" in capture:
        if "upsampling_weights" in capture or "downsampling_weights" in capture:
            raise ValueError("mixed legacy and directional capture weights")
        upsampling = capture["resampling_weights"]
    else:
        upsampling = capture["upsampling_weights"]
        weights = capture["downsampling_weights"]
        if (not isinstance(weights, dict) or not weights
                or any(k not in supported or type(v) not in (int, float) or not math.isfinite(v) or v < 0
                       for k, v in weights.items())
                or not 0 < sum(weights.values()) < math.inf or weights.get("NEAREST", 0) > 0):
            raise ValueError("invalid geometry downsampling weights")
    if any(weight > 0 and method not in supported for method, weight in upsampling.items()):
        raise ValueError("unsupported geometry observation resampling")
    for name, count in (("effective_positive_policy", 1), ("effective_negative_policy", 0)):
        expected = deepcopy(policy)
        expected["board"]["board_count_weights"] = [[count, 1]]
        if metadata.get(name) != expected:
            raise ValueError(f"invalid {name}")
    if tuple(metadata.get("input_size", ())) != (384, 384):
        raise ValueError("invalid input_size")
    return metadata


def validate_dataset(root):
    """Validate a completed dataset, including intentionally empty splits."""
    verification, _ = _validate_dataset(root)
    return verification


def _validate_dataset(root):
    destination = Path(root)
    metadata = validate_saved_dataset(destination)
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

    manifest = {}
    for record in records:
        split, name = record.get("split"), record.get("sample_id")
        if (split not in splits or not isinstance(name, str) or not name.isascii()
                or not name.isdigit() or Path(name).name != name):
            raise ValueError(f"Integrity failure: invalid manifest identity {split}/{name}")
        if (split, name) in manifest:
            raise ValueError("manifest and sample files differ: duplicate identity")
        manifest[split, name] = record

    ids = {}
    counts = {}
    expected = set()
    for split in splits:
        directory = destination / split
        if not directory.is_dir():
            raise ValueError(f"missing required split: {directory}")
        images = {path.stem for path in directory.glob("*.png")}
        annotations = {path.stem for path in directory.glob("*.json")}
        if images != annotations:
            raise ValueError(f"unpaired images and metadata in {directory}")
        counts[split] = len(images)
        if counts[split] != metadata[split]:
            raise ValueError(f"incorrect {split} sample count")
        ids[split] = set()
        for name in sorted(images):
            expected.add((split, name))
            record = manifest.get((split, name))
            if record is None:
                raise ValueError("manifest and sample files differ")
            saved = json.loads((directory / f"{name}.json").read_text())
            if saved != record:
                raise ValueError(f"Integrity failure: manifest metadata differs for {split}/{name}")
            with Image.open(directory / f"{name}.png") as image:
                if image.format != "PNG" or image.size != tuple(metadata["input_size"]):
                    raise ValueError(f"invalid image format or dimensions for {split}/{name}")
            board_id = record.get("board_id")
            if board_id is not None:
                if not isinstance(board_id, str) or not board_id:
                    raise ValueError("invalid board identity")
                ids[split].add(board_id)
    if set(manifest) != expected:
        raise ValueError("manifest and sample files differ")
    overlap = {f"{a}:{b}": len(ids[a] & ids[b]) for a, b in
               (("train", "val"), ("train", "test"), ("val", "test"))}
    if any(overlap.values()):
        raise ValueError(f"cross-split board identity overlap: {overlap}")
    for record in records:
        _validate_record(record, metadata)
    verification = {
        "split_counts": counts,
        "unique_board_ids": {split: len(values) for split, values in ids.items()},
        "board_identity_overlap": overlap,
    }
    for split in splits:
        actual = sum(r.get("split") == split for r in records)
        accepted = statistics.get("accepted", {}).get("splits", {}).get(split, {}).get("totals", {}).get("images")
        optional_check(f"{split} accepted images", accepted == actual if accepted is not None else None)
        legacy = statistics.get("splits", {}).get(split, {})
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
            raise ValueError(f'Integrity failure: missing {split} attempt statistics')
    accepted_all = statistics.get("accepted", {}).get("overall", {}).get("totals", {}).get("images")
    optional_check("overall accepted images", accepted_all == len(records) if accepted_all is not None else None)
    attempt_all = statistics.get("attempts", {}).get("overall")
    if attempt_all and all(k in attempt_all for k in ("attempted", "accepted", "rejected")):
        optional_check("overall source attempts", attempt_all["attempted"] == attempt_all["accepted"] + attempt_all["rejected"] and attempt_all["accepted"] == len(records))
    else:
        optional_check("overall source attempts", None)
        raise ValueError('Integrity failure: missing overall attempt statistics')

    print('Dataset validation passed.')
    return verification, metadata


def _validate_record(record, config):
    from .targets import PhaseGeometry
    objective = record.get('objective')
    if objective not in ('boundary', 'interior', 'negative', 'hard_negative'):
        raise ValueError('invalid sample objective')
    if record.get('category') != objective:
        raise ValueError('objective and category disagree')
    board_id, geometry = record.get('board_id'), record.get('geometry')
    positive = objective in ('boundary', 'interior')
    if positive != (isinstance(board_id, str) and bool(board_id) and geometry is not None):
        raise ValueError('objective, board identity and geometry disagree')
    if not positive and (board_id is not None or geometry is not None or record.get('board_dimensions') is not None):
        raise ValueError('negative sample has board geometry')
    if tuple(record.get('final_size', ())) != tuple(config['input_size']):
        raise ValueError('invalid final sample size')
    validate_known_box(tuple(config["input_size"]), record)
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
    nominal = preprocessing.get("nominal_scale")
    if (type(nominal) not in (int, float) or not math.isfinite(nominal)
            or any(not math.isclose(nominal, value, rel_tol=1e-9, abs_tol=1e-9) for value in scale)):
        raise ValueError("invalid nominal preprocessing scale")
    intent = record.get("observation_intent", {})
    if intent.get("objective") != objective:
        raise ValueError("observation objective disagrees with intent")
    crop = preprocessing.get("source_crop")
    if (not isinstance(crop, list) or len(crop) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in crop)
            or crop[0] >= crop[2] or crop[1] >= crop[3]):
        raise ValueError("invalid source crop")
    for actual, extent, pixels in zip(scale, (crop[2] - crop[0], crop[3] - crop[1]), config["input_size"]):
        if not math.isclose(actual * extent, pixels, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("crop transform disagrees with scale")
    if preprocessing.get("interpolation") not in ("NEAREST", "BILINEAR", "BICUBIC", "LANCZOS"):
        raise ValueError("invalid interpolation")
    capture_policy = config["sampling"]["policy"]["capture"]
    if "downsampling_weights" in capture_policy:
        weights = capture_policy["downsampling_weights" if nominal < 1 else "upsampling_weights"]
        if weights.get(preprocessing["interpolation"], 0) <= 0:
            raise ValueError("interpolation disabled by directional capture policy")
    radii = {
        "NEAREST": 0.0,
        "BILINEAR": 1.0,
        "BICUBIC": 2.0,
        "LANCZOS": 3.0,
    }
    radius = radii[preprocessing["interpolation"]]
    expected_known = []
    for start, length, factor, count in zip(crop[:2], source["captured_size"], scale, config["input_size"]):
        margin = radius * max(1.0, 1.0 / factor)
        lower = max(0, math.ceil((margin - start) * factor - 0.5))
        upper = min(count, math.ceil((length - margin - start) * factor - 0.5))
        expected_known.append((lower, upper))
    if record["known_box"] != [expected_known[0][0], expected_known[1][0],
                                expected_known[0][1], expected_known[1][1]]:
        raise ValueError("known_box disagrees with crop and interpolation support")
    band = intent.get("pitch_band")
    pitch = intent.get("desired_pitch" if positive else "reference_pitch")
    if (not isinstance(band, list) or len(band) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in band)
            or type(pitch) not in (int, float) or not math.isfinite(pitch)
            or not band[0] <= pitch <= band[1]):
        raise ValueError("invalid selected pitch")
    if not positive:
        reference = intent.get("reference_cell_size")
        if type(reference) is not int or not 12 <= reference <= 64:
            raise ValueError("invalid reference cell size")
        if not math.isclose(scale[0], pitch / reference, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("negative scale disagrees with reference")
    objective_key = "negative" if not positive else objective
    weights = config["sampling"]["observation"]["source_mode_weights"][objective_key]
    if weights.get(source["scene_mode"], 0) <= 0:
        raise ValueError("source mode disagrees with objective policy")
    if not positive and source['scene_mode'] != 'desktop':
        raise ValueError('negative source must be desktop')
    if objective == "hard_negative":
        application = source.get("designated_application")
        if not application:
            raise ValueError("hard negative lacks designated application")
        bounds = application.get("captured_visible_bounds")
        if (not isinstance(bounds, list) or len(bounds) != 4
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in bounds)
                or bounds[2] - bounds[0] < 16 or bounds[3] - bounds[1] < 16):
            raise ValueError("invalid designated application bounds")
        known = record["known_box"]
        source_known = (crop[0] + known[0] / scale[0], crop[1] + known[1] / scale[1],
                        crop[0] + known[2] / scale[0], crop[1] + known[3] / scale[1])
        overlaps = (max(0.0, min(bounds[2], source_known[2]) - max(bounds[0], source_known[0])),
                    max(0.0, min(bounds[3], source_known[3]) - max(bounds[1], source_known[1])))
        ratio = config["sampling"]["observation"]["hard_negative_min_overlap_ratio"]
        extents = (min(crop[2] - crop[0], bounds[2] - bounds[0]),
                   min(crop[3] - crop[1], bounds[3] - bounds[1]))
        if any(overlap + 1e-9 < ratio * extent for overlap, extent in zip(overlaps, extents)):
            raise ValueError("insufficient hard-negative application overlap")
        saved_overlap = preprocessing.get("visible_application_overlap")
        if (not isinstance(saved_overlap, list) or len(saved_overlap) != 2
                or any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                       for a, b in zip(overlaps, saved_overlap))):
            raise ValueError("hard-negative overlap metadata disagrees")
    if positive:
        g = PhaseGeometry(**geometry)
        if objective == 'boundary' and preprocessing.get('anchor_side') not in ('left', 'right', 'top', 'bottom'):
            raise ValueError('boundary objective lacks anchor')
        if objective == 'interior' and preprocessing.get('anchor_side') is not None:
            raise ValueError('interior objective has anchor')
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
        native = PhaseGeometry(**preprocessing["captured_geometry"])
        if not math.isclose(scale[0], pitch / native.pitch_x, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("positive scale disagrees with desired pitch")
        expected_geometry = native.transformed(scale[0], scale[1], -crop[0] * scale[0], -crop[1] * scale[1])
        for actual, expected in zip(
            (g.origin_x, g.origin_y, g.pitch_x, g.pitch_y, *g.visible_box),
            (expected_geometry.origin_x, expected_geometry.origin_y, expected_geometry.pitch_x,
             expected_geometry.pitch_y, *expected_geometry.visible_box),
        ):
            if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("transformed geometry disagrees with crop")
        kl, kt, kr, kb = record["known_box"]
        left, top, right, bottom = g.visible_box
        periods = (max(0.0, min(right, kr) - max(left, kl)) / g.pitch_x,
                   max(0.0, min(bottom, kb) - max(top, kt)) / g.pitch_y)
        minimum = config["sampling"]["observation"]["min_interior_periods"]
        if min(periods) + 1e-9 < minimum:
            raise ValueError("insufficient visible grid periods")
        if any(not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
               for a, b in zip(periods, preprocessing["visible_periods"])):
            raise ValueError("visible periods disagree with geometry")
        if objective == "boundary":
            anchor = preprocessing["anchor_side"]
            position = {"left": left / 384, "right": right / 384,
                        "top": top / 384, "bottom": bottom / 384}[anchor]
            exterior = {"left": (left - kl) / g.pitch_x, "right": (kr - right) / g.pitch_x,
                        "top": (top - kt) / g.pitch_y, "bottom": (kb - bottom) / g.pitch_y}[anchor]
            policy = config["sampling"]["observation"]
            free_extent = periods[1] * g.pitch_y if anchor in ("left", "right") else periods[0] * g.pitch_x
            if free_extent + 1e-9 < policy["min_free_axis_fraction"] * 384:
                raise ValueError("insufficient free-axis extent")
            if (not policy["boundary_position_range"][0] <= position <= policy["boundary_position_range"][1]
                    or exterior + 1e-9 < policy["min_exterior_periods"]
                    or not math.isclose(position, preprocessing["anchor_position"], abs_tol=1e-9)
                    or not math.isclose(exterior, preprocessing["anchor_exterior_periods"], abs_tol=1e-9)):
                raise ValueError("invalid boundary anchor evidence")
    actual_fractions = sample_fractions(tuple(config["input_size"]), PhaseGeometry(**geometry) if geometry else None, record["known_box"])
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
