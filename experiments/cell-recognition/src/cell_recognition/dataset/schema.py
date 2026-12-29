"""JSON contract for complete synthetic board observations, schema version 5.

Store dataset.json at the root and each observation as RGB image.png plus
annotation.json under <split>/<sample_id>/. IDs are zero-based decimal
indices padded to at least six digits. The split and ID together identify
an observation within a dataset. Every observation of a minefield board_id
must belong to one split. Retain repeated board and game-state IDs so the
exporter can report duplicates and reject cross-split leakage.
Keep attempt and acceptance diagnostics in a separate report so observed
distributions do not change the fingerprint of the requested configuration.
Published exports have dataset.json and no _INCOMPLETE marker.

Source geometry indexes the original stored PNG, in continuous pixel-edge
coordinates. Image and native sizes are [width, height]. Native size refers
to the physical grid before adding half-gap margins or any whole-image
resize. Target arrays are all row-major. The canonical cell_states also serve as visible class indices.
Future extraction should read the PNG and exact edges at the needed output
resolution. No cell crops or classifier preprocessing belong in this format.

The root manifest declares the synthetic board-identity evaluation policy.
Future held-out theme, palette, rare-state, large-board and real screenshot
evaluations need their own explicit policies, separate from this random split.
"""

from copy import deepcopy
from hashlib import sha256
import json
import math
import re

import numpy as np

from ..labels import (
    CONTENT_CLASSES, SURFACE_CLASSES, SURFACE_IGNORE_INDEX, VISIBLE_CLASSES,
    encode_cell_targets,
)
from .constants import SPLITS, STATUSES, THEMES
from .gameplay_mix import validate_normal_options, validate_random_probability


def _padded_extent(native, gap):
    """The saved lattice spans the physical extent plus the gap and odd-gap surplus."""
    return native + gap + gap % 2


def _saved_cap(board, rows, columns):
    if "resolution" not in board:
        longest = max(rows, columns)
        ranges = sorted((item["range"], name) for name, item in board["board_dimension_distribution"].items())
        for (low, high), name in ranges:
            if low <= longest <= high:
                return board["resolution_caps"][name]
        if longest < ranges[0][0][0]:
            return board["resolution_caps"][ranges[0][1]]
        if longest > ranges[-1][0][1]:
            return board["resolution_caps"][ranges[-1][1]]
        raise ValueError("Board dimension falls between resolution categories")
    caps = board["resolution"]["caps"]
    return next((cap for limit, cap in caps if max(rows, columns) <= limit), caps[-1][1])


def extraction_size(pitch_x, pitch_y):
    return max(8, min(32, round((pitch_x + pitch_y) / 2)))



SCHEMA_VERSION = 5
PREVIOUS_GENERATOR_REVISION = "cell-recognition-board-export-v7"
SNAPSHOT_GENERATOR_REVISION = "cell-recognition-board-export-v8"
LEGACY_GENERATOR_REVISION = "cell-recognition-board-export-v9"
ACTIVATION_GENERATOR_REVISION = "cell-recognition-board-export-v10"
NATIVE_GENERATOR_REVISION = "cell-recognition-board-export-v11"
GENERATOR_REVISION = "cell-recognition-board-export-v12"
DETERMINISTIC_REVISIONS = (GENERATOR_REVISION, NATIVE_GENERATOR_REVISION)
MARKER_REVISIONS = (*DETERMINISTIC_REVISIONS, ACTIVATION_GENERATOR_REVISION)
RESOLUTION_REVISIONS = (*MARKER_REVISIONS, LEGACY_GENERATOR_REVISION)
EVALUATION_POLICY = "synthetic_board_identity"
INCOMPLETE_MARKER = "_INCOMPLETE"


def label_contract() -> dict:
    """Return ordered class names and the surface ignore index for dataset.json."""
    return {
        "visible": list(VISIBLE_CLASSES),
        "surface": list(SURFACE_CLASSES),
        "content": list(CONTENT_CLASSES),
        "surface_ignore_index": SURFACE_IGNORE_INDEX,
    }


def dedicated_contract():
    from ..labels import DEDICATED_CLASSES, DEDICATED_CONTENT

    return {**label_contract(), "content": list(DEDICATED_CLASSES), "content_mapping": DEDICATED_CONTENT}


def config_fingerprint(config) -> str:
    """Hash semantic settings without requiring the generation package at runtime."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    snapshot = {key: value for key, value in config.to_dict().items()
                if key not in {"workers", "progress", "png_compression"}}
    normalized = json.loads(json.dumps(snapshot, allow_nan=False), object_pairs_hook=unique_pairs)
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _fields(record, names, context, *, optional=()):
    required = set(names.split())
    if type(record) is not dict or not required <= record.keys() <= required.union(optional):
        suffix = f" (optional: {', '.join(optional)})" if optional else ""
        raise ValueError(f"{context} fields must match: {names}{suffix}")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(value, name):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be a finite number")


def _size(values, name):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{name} must contain width and height")
    for value in values:
        _integer(value, name, 1)
    return tuple(values)


def _version(record):
    _integer(record["schema_version"], "schema_version", 1)
    if record["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported dataset schema version")


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _identity(value, pattern, name):
    if type(value) is not str or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {name}")


def validate_manifest(manifest: dict) -> "SavedGenerationConfig":
    """Validate dataset.json and return its effective sampling configuration."""
    if type(manifest) is not dict or "schema_version" not in manifest:
        raise ValueError("dataset manifest must contain schema_version")
    _version(manifest)
    _fields(manifest, "schema_version dataset_name evaluation_policy labels generation_config "
            "config_sha256 provenance", "dataset manifest")
    _text(manifest["dataset_name"], "dataset_name")
    if manifest["evaluation_policy"] != EVALUATION_POLICY:
        raise ValueError("unsupported evaluation policy")
    labels = manifest["labels"]
    if (type(labels) is not dict or labels != label_contract()
            or type(labels["surface_ignore_index"]) is not int):
        raise ValueError("manifest labels must match the versioned class contract")
    provenance = manifest["provenance"]
    _fields(provenance, "generator_revision renderer_revision source_revision environment",
            "dataset provenance")
    for name in ("generator_revision", "renderer_revision", "source_revision"):
        _text(provenance[name], name)
    if provenance["generator_revision"] not in (*RESOLUTION_REVISIONS, SNAPSHOT_GENERATOR_REVISION, PREVIOUS_GENERATOR_REVISION):
        raise ValueError('schema 5 requires the current generator revision')
    if type(provenance["environment"]) is not dict or not provenance["environment"]:
        raise ValueError("environment must describe the generation environment")

    config = SavedGenerationConfig(manifest["generation_config"])
    # v11 and v12 share the sampling envelope. Only the manifest identifies
    # which fitting semantics were used to produce the saved measurements.
    if config.generator_revision == GENERATOR_REVISION and provenance["generator_revision"] == NATIVE_GENERATOR_REVISION:
        config.generator_revision = NATIVE_GENERATOR_REVISION
    if config.generator_revision != provenance["generator_revision"]:
        raise ValueError("Generation policy disagrees with generator revision")
    if manifest["config_sha256"] != config_fingerprint(config):
        raise ValueError("config_sha256 does not match generation_config")
    return config


def _edges(values, count, extent, name):
    if not isinstance(values, (tuple, list)) or len(values) != count + 1:
        raise ValueError(f"{name} must contain one more edge than there are cells")
    for value in values:
        _number(value, name)
    if values[0] < 0 or values[-1] > extent or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError(f"{name} must be strictly increasing inside the source image")


def _source(source):
    _fields(source, "board_id game_state_id status rows columns image_size x_edges y_edges "
            "cell_states opened_surfaces rendering", "source", optional=("starting_markers",))
    _identity(source["board_id"], "board-[0-9a-f]{64}", "board_id")
    _identity(source["game_state_id"], "state-[0-9a-f]{64}", "game_state_id")
    if source["status"] is not None and source["status"] not in STATUSES:
        raise ValueError("unsupported game status")
    rows, columns = source["rows"], source["columns"]
    _integer(rows, "rows", 1)
    _integer(columns, "columns", 1)
    width, height = _size(source["image_size"], "image_size")
    _edges(source["x_edges"], columns, width, "x_edges")
    _edges(source["y_edges"], rows, height, "y_edges")

    rendering = source["rendering"]
    _fields(rendering, "mode renderer style theme native_size style_parameters", "rendering")
    style = rendering["style"]
    if type(style) is not str or style not in THEMES or rendering["theme"] not in THEMES[style]:
        raise ValueError("unsupported rendering style or theme")
    if rendering["mode"] != "grid":
        raise ValueError("schema 5 requires grid mode and opened surfaces")
    _text(rendering["renderer"], "renderer")
    _size(rendering["native_size"], "native_size")
    params = rendering["style_parameters"]
    required = {"cell_size", "base_cell_size", "cell_width", "cell_height", "pitch_x",
                "pitch_y", "pitch", "gap", "zoom", "font_family", "font_scale",
                "bold", "digit_palette", "mine_variant"}
    if style == "google":
        required.add("boundary_ratio")
    if type(params) is not dict or not required <= params.keys():
        raise ValueError("style_parameters must preserve effective renderer parameters")
    for name in ("cell_size", "base_cell_size", "cell_width", "cell_height", "pitch_x", "pitch_y", "pitch"):
        _integer(params[name], name, 1)
    _integer(params["gap"], "gap")
    for name in ("zoom", "font_scale"):
        _number(params[name], name)
    if params["zoom"] <= 0 or not .3 <= params["font_scale"] <= .9:
        raise ValueError("invalid effective renderer scale")
    _text(params["font_family"], "font_family")
    if type(params["bold"]) is not bool:
        raise ValueError("bold must be boolean")
    variants = ("classic", "flower") if style == "windows7" else ("classic",)
    if params["mine_variant"] not in variants:
        raise ValueError("unsupported mine_variant for style")
    if style == "google":
        _number(params["boundary_ratio"], "boundary_ratio")
        if not 0 <= params["boundary_ratio"] <= .25:
            raise ValueError("boundary_ratio must be in [0, .25]")
    palette = params["digit_palette"]
    if (not isinstance(palette, (tuple, list)) or len(palette) != 8
            or any(type(color) is not str or not re.fullmatch(r"#?(?:[a-fA-F0-9]{6}|[a-fA-F0-9]{8})", color)
                   for color in palette)):
        raise ValueError("digit_palette must contain eight hexadecimal colors")
    native_width, native_height = rendering['native_size']
    gap = params['gap']
    for axis, count, native, final, pitch, cell in (
        ('x_edges', columns, native_width, width, params['pitch_x'], params['cell_width']),
        ('y_edges', rows, native_height, height, params['pitch_y'], params['cell_height']),
    ):
        if pitch != cell + gap or native != count * pitch - gap:
            raise ValueError(f'{axis} native dimensions disagree with renderer pitch')
        scale = final / _padded_extent(native, gap)
        inset = (gap % 2) * scale / 2
        expected = [inset + i * pitch * scale for i in range(count + 1)]
        if any(not math.isclose(actual, target, rel_tol=0, abs_tol=1e-7)
               for actual, target in zip(source[axis], expected, strict=True)):
            raise ValueError(f'{axis} disagree with renderer cell boundaries')
    return (rows, columns), source_pitch(source)


def source_pitch(source: dict) -> tuple[float, float]:
    """Final repeat pitch along x and y from validated source annotations."""
    width, height = source["image_size"]
    rendering = source["rendering"]
    params = rendering["style_parameters"]
    native_width, native_height = (_padded_extent(n, params["gap"]) for n in rendering["native_size"])
    return (params["pitch_x"] * (width / native_width),
            params["pitch_y"] * (height / native_height))


def source_input_size(source: dict) -> tuple[int, int]:
    """Recommended square (height, width) adaptive extraction shape."""
    size = extraction_size(*source_pitch(source))
    return size, size


def _matrix(values, element_type, name):
    # Check JSON element types before NumPy can coerce a mixed boolean/integer row.
    if (not isinstance(values, (list, tuple))
            or any(not isinstance(row, (list, tuple)) for row in values)
            or any(type(value) is not element_type for row in values for value in row)):
        raise ValueError(f"{name} must be a row-major array of {element_type.__name__} values")
    return np.asarray(values)


def _targets(source, targets, shape):
    _fields(targets, "surface content surface_valid", "derived targets")
    states = _matrix(source["cell_states"], int, "cell_states")
    opened = source["opened_surfaces"]
    if opened is not None:
        opened = _matrix(opened, bool, "opened_surfaces")
    encoded = encode_cell_targets(states, opened_surfaces=opened)
    if encoded.visible.shape != shape:
        raise ValueError("cell_states must match board dimensions")
    for name in ("surface", "content", "surface_valid"):
        element_type = bool if name == "surface_valid" else int
        actual = _matrix(targets[name], element_type, name)
        expected = getattr(encoded, name)
        if not np.array_equal(actual, expected):
            raise ValueError(f"{name} targets must match encoded source annotations")
    return encoded.visible


def validate_annotation(annotation: dict, *, manifest: dict | None = None) -> None:
    """Validate one complete grid observation without reading files."""
    _fields(annotation, "schema_version split sample_id config_sha256 source targets provenance",
            "sample annotation")
    _version(annotation)
    split, sample_id = annotation["split"], annotation["sample_id"]
    if split not in SPLITS:
        raise ValueError("unsupported dataset split")
    _identity(sample_id, "[0-9]{6,}", "sample_id")
    if sample_id != f"{int(sample_id):06d}":
        raise ValueError("sample_id must use canonical zero padding")
    digest = annotation["config_sha256"]
    _identity(digest, "[0-9a-f]{64}", "config_sha256")
    config = None
    if manifest is not None:
        config = validate_manifest(manifest)
        if annotation["schema_version"] != manifest["schema_version"]:
            raise ValueError("annotation schema_version differs from manifest")
        if digest != manifest["config_sha256"]:
            raise ValueError("annotation config_sha256 does not match manifest")
        if int(sample_id) >= getattr(config, split):
            raise ValueError("sample_id is outside the manifest split count")
    source = annotation["source"]
    shape, final_pitch = _source(source)
    states = _targets(source, annotation["targets"], shape)
    validate_provenance(annotation, states, final_pitch, config)


_PROBABILITIES = ("starting_marker_probability", "remote_click_probability", "remote_flag_probability",
                  "no_flag_probability", "wrong_flag_probability", "question_mark_probability")
_RATIOS = ("flag_rate_range", "wrong_flag_ratio_range", "question_mark_ratio_range")


def _validate_gameplay_policy(gameplay, mode=None):
    if mode is None:
        _fields(gameplay, 'progress_category_weights progress_ranges finished_status_weights '
                'lost_progress_range elapsed_seconds_range '
                + ' '.join(_PROBABILITIES + _RATIOS), 'gameplay policy')
        for name in _PROBABILITIES:
            _range(gameplay[name], (0, 1), name)
        for name in _RATIOS:
            bounds = gameplay[name]
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2 or bounds[0] > bounds[1]:
                raise ValueError(f'Invalid {name}')
            for value in bounds:
                _range(value, (0, 1), name)
        if (gameplay['wrong_flag_probability'] and gameplay['question_mark_probability']
                and gameplay['wrong_flag_ratio_range'][1] + gameplay['question_mark_ratio_range'][1] > 1):
            raise ValueError('Combined conversion ratios exceed one')
    else:
        _fields(gameplay, 'progress_category_weights progress_ranges finished_status_weights '
                'lost_progress_range elapsed_seconds_range generation_mode question_mark_probability '
                'question_mark_count_range', f'{mode} gameplay policy')
        if gameplay['generation_mode'] != mode:
            raise ValueError(f'Invalid generation_mode for {mode} branch')
    domains = [('progress_category_weights', {'hidden', 'very_early', 'early', 'mid', 'late', 'finished'}),
               ('finished_status_weights', {'won', 'lost'})]
    for name, allowed in domains:
        weights = gameplay[name]
        if not isinstance(weights, dict) or not weights or not weights.keys() <= allowed:
            raise ValueError(f'Invalid {name}')
        for weight in weights.values():
            _range(weight, (0, math.inf), name)
        total = sum(weights.values())
        _number(total, name)
        if total <= 0:
            raise ValueError(f'No enabled {name}')
    ranges = gameplay['progress_ranges']
    _fields(ranges, 'early mid late', 'progress_ranges', optional=('very_early',))
    if gameplay['progress_category_weights'].get('very_early', 0) > 0 and 'very_early' not in ranges:
        raise ValueError('Missing very_early progress range')
    for name, bounds in (*ranges.items(), ('lost_progress_range', gameplay['lost_progress_range'])):
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f'Invalid {name} range')
        for value in bounds:
            _range(value, (0, 1), name)
        if bounds[0] > bounds[1] or (name != 'lost_progress_range' and not 0 < bounds[0] <= bounds[1] < 1):
            raise ValueError(f'Invalid {name} range')
    for name, minimum in [('elapsed_seconds_range', 0)] + ([('question_mark_count_range', 1)] if mode else []):
        bounds = gameplay[name]
        if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                or any(type(v) is not int or v < minimum for v in bounds) or bounds[0] > bounds[1]):
            raise ValueError(f'Invalid {name}')
    _range(gameplay['question_mark_probability'], (0, 1), 'question_mark_probability')


def _native_cell_minimum(board):
    """Read either spelling without changing the fingerprinted generation config."""
    if "min_native_size" in board:
        if "min_native_cell_size" in board:
            raise ValueError("Conflicting native cell size minima")
        return board["min_native_size"]
    return board["min_native_cell_size"]


def _validate_resolution(board, legibility):
    historical = "probability" in legibility
    if historical:
        _fields(legibility, "probability min_glyph_height glyph_requires_symbol_activation", "legibility policy",
                optional=("min_flag_size", "min_mine_size"))
    else:
        _fields(legibility, "min_glyph_height min_flag_size min_mine_size", "legibility policy")
    if "min_flag_size" in legibility or "min_mine_size" in legibility:
        for key in ("min_flag_size", "min_mine_size"):
            size = legibility.get(key)
            if size is None and not historical:
                continue
            if not isinstance(size, (list, tuple)) or len(size) != 2:
                raise ValueError("Invalid symbol minimum")
            for value in size:
                _integer(value, key, 1)
    height = legibility["min_glyph_height"]
    if height is not None:
        _number(height, "min_glyph_height")
        if height <= 0:
            raise ValueError("Invalid glyph height")
    if historical and type(legibility["glyph_requires_symbol_activation"]) is not bool:
        raise ValueError("Invalid glyph activation")
    native, pitch = _native_cell_minimum(board), board["min_target_pitch"]
    _integer(native, "min_native_cell_size", 1)
    _number(pitch, "min_target_pitch")
    caps = board["resolution_caps"]
    categories = board["board_dimension_distribution"]
    if (board["target_pitch"] is not True or pitch <= 0 or not caps
            or type(caps) is not dict or type(categories) is not dict or caps.keys() != categories.keys()):
        raise ValueError("Invalid target pitch policy")
    for cap in caps.values():
        _integer(cap, "resolution cap", 1)
    for name, minimum in (("native_cell_size_distribution", native), ("target_pitch_distribution", pitch)):
        entries = board[name]
        if not isinstance(entries, (list, tuple)) or not entries:
            raise ValueError(f"Invalid {name}")
        bands = []
        for band, weight in entries:
            lo, hi = _size(band, name)
            _range(weight, (0, math.inf), name)
            if lo >= hi:
                raise ValueError(f"Invalid {name} band")
            bands.append((lo, hi))
        bands.sort()
        if any(a[1] > b[0] for a, b in zip(bands, bands[1:])):
            raise ValueError(f"Overlapping {name} bands")
        _number(sum(weight for _, weight in entries), name)
        if any(not any(weight > 0 and lo >= minimum and hi <= cap for (lo, hi), weight in entries)
               for cap in caps.values()):
            raise ValueError(f"Invalid target pitch or native cell size policy: no eligible {name} band")
    for item in categories.values():
        _fields(item, "weight range", "board dimension category")
        _range(item["weight"], (0, math.inf), "dimension weight")
    if not any(item["weight"] > 0 for item in categories.values()):
        raise ValueError("No enabled board dimension category")
    ranges = sorted(_size(item["range"], "dimension range") for item in categories.values())
    if any(lo > hi for lo, hi in ranges) or any(a[1] >= b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Invalid board dimension ranges")


class SavedGenerationConfig:
    """Validate the saved envelope without reimplementing shared policy classes."""

    def __init__(self, data):
        self.historical = "native_probability" in data
        legacy = "normal_gameplay" in data
        common = 'train val test seed workers png_compression max_attempts progress standalone_source_budget sampling'
        if legacy:
            _fields(data, common + ' normal_probability normal_gameplay normal_mine_density_range '
                    'normal_use_standard_mine_counts', 'generation_config',
                    optional=('enforce_symbol_legibility', 'random_probability', 'native_probability', 'pitch_distribution'))
            validate_normal_options(data['normal_probability'], data['normal_mine_density_range'],
                                    data['normal_use_standard_mine_counts'])
            validate_random_probability(data['normal_probability'], data.get('random_probability', 0))
        else:
            # The first v10 review stored these weights inside the sampling snapshot.
            nested_weights = 'gameplay_mode_weights' in data['sampling']['gameplay']
            if nested_weights and 'gameplay_mode_weights' in data:
                raise ValueError('Duplicate gameplay_mode_weights')
            _fields(data, common if nested_weights else common + ' gameplay_mode_weights', 'generation_config', optional=('policy',))
            if 'policy' in data and data['policy'] not in ('safe', 'extended'):
                raise ValueError('Unknown sampling policy')
            owner = data['sampling']['gameplay'] if nested_weights else data
            weights = owner['gameplay_mode_weights']
            self.gameplay_mode_weights = deepcopy(weights)
            if not isinstance(weights, dict) or not weights or not weights.keys() <= {'normal', 'random'}:
                raise ValueError('Invalid gameplay_mode_weights')
            for weight in weights.values():
                _range(weight, (0, math.inf), 'gameplay_mode_weights')
            _number(sum(weights.values()), 'gameplay_mode_weights')
            if not sum(weights.values()):
                raise ValueError('No enabled gameplay_mode_weights')
        if type(data.get('enforce_symbol_legibility', False)) is not bool:
            raise ValueError('enforce_symbol_legibility must be boolean')
        self._data = deepcopy(data)
        for name in ('train', 'val', 'test', 'seed'):
            _integer(data[name], name)
            setattr(self, name, data[name])
        for name in ('workers', 'max_attempts'):
            _integer(data[name], name, 1)
        _integer(data['png_compression'], 'png_compression')
        if data['png_compression'] > 9 or type(data['progress']) is not bool:
            raise ValueError('Invalid generation execution settings')
        budget = data['standalone_source_budget']
        _fields(budget, 'max_dimension max_pixels', 'standalone_source_budget')
        for name in budget:
            _integer(budget[name], name, 1)
        policy = data['sampling']
        _fields(policy, 'appearance board gameplay game_ui desktop capture', 'sampling policy', optional=('legibility',))
        board = policy['board']
        self.generator_revision = (PREVIOUS_GENERATOR_REVISION if self.historical else
                                   SNAPSHOT_GENERATOR_REVISION if 'resolution' in board else
                                   LEGACY_GENERATOR_REVISION if legacy else
                                   ACTIVATION_GENERATOR_REVISION if "probability" in policy.get("legibility", {}) else
                                   GENERATOR_REVISION)
        if 'resolution_bands' in board:
            raise ValueError("Obsolete resolution policy")
        if self.generator_revision not in RESOLUTION_REVISIONS and any(
                name in board for name in ('min_native_size', 'min_native_cell_size', 'min_target_pitch', 'native_cell_size_distribution',
                                           'target_pitch_distribution', 'resolution_caps')):
            raise ValueError("Mixed resolution policies")
        if 'legibility' in policy and self.generator_revision not in RESOLUTION_REVISIONS:
            _fields(policy['legibility'], 'probability', 'legibility policy', optional=('glyph_mode',))
            if policy['legibility'].get('glyph_mode') not in (None, 'safe', 'extended', 'off'):
                raise ValueError('invalid glyph mode')
        if 'legibility' in policy:
            if self.generator_revision != GENERATOR_REVISION:
                _range(policy['legibility']['probability'], (0, 1), 'legibility probability')
            if 'enforce_symbol_legibility' in data:
                raise ValueError('Conflicting legibility policies')
        if any(type(value) is not dict for value in policy.values()):
            raise ValueError('Invalid saved sampling policy')
        try:
            board, gameplay, capture = policy['board'], policy['gameplay'], policy['capture']
            for name in ('board_size_weights', 'max_board_dimension_by_count', 'min_board_dimension',
                         'aspect_ratio_weights', 'portrait_probability', 'mine_density_range',
                         'board_dimension_distribution', 'use_standard_mine_counts', 'min_effective_cell_size'):
                board[name]
            if legacy:
                _validate_gameplay_policy(gameplay, 'balanced')
                _validate_gameplay_policy(data['normal_gameplay'], 'normal')
            else:
                if nested_weights:
                    gameplay = dict(gameplay)
                    del gameplay['gameplay_mode_weights']
                _validate_gameplay_policy(gameplay)
            for name in ('resize_range', 'brightness_range', 'contrast_range', 'blur_weights',
                         'jpeg_quality_weights', 'resize_probability'):
                capture[name]
            if 'resampling_weights' in capture:
                if 'upsampling_weights' in capture or 'downsampling_weights' in capture:
                    raise ValueError('Mixed legacy and directional capture weights')
            else:
                capture['upsampling_weights']
                weights = capture['downsampling_weights']
                if (not isinstance(weights, dict) or not weights
                        or any(k not in ('BILINEAR', 'BICUBIC', 'LANCZOS', 'BOX', 'HAMMING', 'NEAREST',
                                          'nearest', 'bilinear', 'bicubic', 'lanczos', 'mipmap')
                               or type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for k, v in weights.items())
                        or not 0 < sum(weights.values()) < math.inf):
                    raise ValueError('Invalid saved downsampling weights')
            probability = capture['resize_probability']
            _number(probability, 'resize_probability')
            if not 0 <= probability <= 1:
                raise ValueError('Invalid resize_probability')
            if probability != 0:
                raise ValueError('Generic resize_probability must be zero')
            if self.historical:
                _range(data["native_probability"], (0., 1.), "native_probability")
                if not data["pitch_distribution"] or not board["cell_size_distribution"]:
                    raise ValueError("Missing historical resolution settings")
                if "resolution" in board or "target_pitch" in board or board.get("cell_size_weights_by_longest_dimension"):
                    raise ValueError("Invalid historical board policy")
                for lo, hi, weight in data["pitch_distribution"]:
                    if not 8 <= lo < hi <= 64 or weight < 0:
                        raise ValueError("Invalid historical pitch band")
            else:
                if "pitch_distribution" in data or "cell_size_distribution" in board:
                    raise ValueError("Mixed resolution policies")
                if self.generator_revision in RESOLUTION_REVISIONS:
                    _validate_resolution(board, policy["legibility"])
                else:
                    self._validate_snapshot(board, policy)
            if dict(policy['game_ui']['game_zoom_weights']) != {1.: 1}:
                raise ValueError('game zoom must be fixed at one')
            style = policy['appearance']['style']
            for name in ('board_style_weights', 'appearance_mode_weights', 'windows7_theme_weights'):
                if type(style[name]) is not dict:
                    raise ValueError('Invalid saved appearance weights')
            if not isinstance(policy['game_ui']['game_zoom_weights'], (list, tuple)):
                raise ValueError('Invalid saved game zoom weights')
            if type(board['use_standard_mine_counts']) is not bool:
                raise ValueError('Invalid standard mine count flag')
            minimum = board['min_effective_cell_size']
            if minimum is not None:
                _number(minimum, 'min_effective_cell_size')
                if minimum <= 0:
                    raise ValueError('Invalid minimum effective cell size')
            for bounds in (board['mine_density_range'], gameplay['lost_progress_range'],
                           gameplay['elapsed_seconds_range'], capture['resize_range'],
                           capture['brightness_range'], capture['contrast_range']):
                if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
                    raise ValueError('Invalid saved policy range')
                for value in bounds:
                    _number(value, 'policy range')
                if bounds[0] > bounds[1]:
                    raise ValueError('Invalid saved policy range')
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f'Incomplete saved sampling policy: {exc}') from exc

    @staticmethod
    def _validate_snapshot(board, policy):
        resolution = board["resolution"]
        _fields(resolution, "native_minimum target_minimum bands caps", "resolution")
        bands = resolution["bands"]
        caps = resolution["caps"]
        if (board["target_pitch"] is not True or policy.get("legibility", {}).get("glyph_mode")
                not in ("safe", "extended") or not bands or not caps
                or resolution["native_minimum"] != resolution["target_minimum"]["safe"]
                or resolution["target_minimum"]["extended"] != bands[0][0]
                or resolution["native_minimum"] != bands[0][1]
                or any(lo >= hi for lo, hi in bands)
                or any(a[1] != b[0] for a, b in zip(bands, bands[1:]))
                or any(cap not in [hi for _, hi in bands] for _, cap in caps)
                or any(a[0] >= b[0] or a[1] <= b[1] for a, b in zip(caps, caps[1:]))):
            raise ValueError("Invalid target pitch policy")

    def to_dict(self):
        return deepcopy(self._data)


def build_annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
    """Build a schema 5 record from a completed source-generation attempt."""
    board, = annotations['boards']
    states, opened = board['cell_states'], board['opened_surfaces']
    targets = encode_cell_targets(states, opened_surfaces=opened)
    game = provenance['fitted_scene']['windows'][0]['content']
    rows, columns, mines = board['rows'], board['columns'], game['mine_count']
    width, height = image.size
    x_edges = list(board['x_edges'])
    y_edges = list(board['y_edges'])
    visible = targets.visible
    return {
        'schema_version': SCHEMA_VERSION, 'split': split, 'sample_id': sample_id,
        'config_sha256': config_sha256,
        'source': {'board_id': board['board_id'], 'game_state_id': board['game_state_id'],
                   'status': board['status'], 'rows': rows, 'columns': columns,
                   'image_size': [width, height], 'x_edges': x_edges, 'y_edges': y_edges,
                   'cell_states': deepcopy(states), 'opened_surfaces': deepcopy(opened),
                   **({'starting_markers': deepcopy(board['starting_markers'])} if 'starting_markers' in board else {}),
                   'rendering': {'mode': 'grid', 'renderer': board['renderer'], 'style': board['style'],
                                 'theme': board['theme'], 'native_size': list(provenance['native_size']),
                                 'style_parameters': deepcopy(board['style_parameters'])}},
        'targets': {'surface': targets.surface.tolist(), 'content': targets.content.tolist(),
                    'surface_valid': targets.surface_valid.tolist()},
        'provenance': {'attempt': attempt, 'attempt_seed': provenance['attempt_seed'],
                       'requested_scene': deepcopy(provenance['requested_scene']),
                       'fitted_scene': deepcopy(provenance['fitted_scene']),
                       'resolved_scene': deepcopy(provenance['resolved_scene']),
                       'sampling': deepcopy(provenance['sampling']),
                       'capture_transform': deepcopy(provenance['capture_transform']),
                       'final_pitch': list(provenance['final_pitch']),
                       'pitch_sampling': deepcopy(provenance['pitch_sampling']),
                       'requested_progress': provenance['requested_progress'],
                       'realized_progress': provenance['realized_progress'],
                       'mine_count': mines, 'mine_density': None if mines is None else mines / (rows * columns),
                       'generation_mode': board['generation_mode'], 'elapsed_seconds': game['elapsed_seconds'],
                       'revealed_count': int(np.count_nonzero(visible <= 8)),
                       'flag_count': int(np.count_nonzero(np.isin(visible, (10, 13, 15)))),
                       'visible_question_marks': int(np.count_nonzero(visible == 14))},
    }


def _close(a, b):
    _number(a, 'numeric provenance')
    _number(b, 'numeric provenance')
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-7)


def _range(value, bounds, name):
    _number(value, name)
    if len(bounds) != 2 or not bounds[0] <= value <= bounds[1]:
        raise ValueError(f'{name} outside saved policy')


def _enabled(weights, key, name):
    if type(weights) is not dict or type(weights.get(key)) not in (int, float) or weights[key] <= 0:
        raise ValueError(f'{name} disabled by saved policy')


def _size_budget(size, budget):
    width, height = _size(size, 'source size')
    if max(width, height) > budget['max_dimension'] or width * height > budget['max_pixels']:
        raise ValueError('source exceeds image budget')


def validate_provenance(annotation, states, final_pitch, config):
    """Validate saved evidence only; never regenerate or replay a sampled game."""
    try:
        _validate_provenance(annotation, states, final_pitch, config)
    except (KeyError, IndexError, TypeError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError(f'Invalid schema 5 provenance or saved policy: {exc}') from exc


def _validate_provenance(annotation, states, final_pitch, config):
    source, p = annotation['source'], annotation['provenance']
    _fields(p, 'attempt attempt_seed requested_scene fitted_scene resolved_scene sampling capture_transform '
            'final_pitch pitch_sampling requested_progress realized_progress mine_count mine_density generation_mode '
            'elapsed_seconds revealed_count flag_count visible_question_marks', 'schema 5 provenance')
    _integer(p['attempt'], 'attempt')
    random_mode = p['generation_mode'] == 'random'
    current = 'starting_markers' in source
    if config is not None and current != (config.generator_revision in MARKER_REVISIONS):
        raise ValueError('Starting marker annotations disagree with generator revision')
    if current:
        markers = _matrix(source['starting_markers'], bool, 'starting_markers')
        if markers.shape != states.shape or np.any(markers & (states != 9)):
            raise ValueError('Starting markers must mark hidden cells only')
        if not random_mode and (markers.sum() > 1 or (markers.any() and source['status'] != 'new')):
            raise ValueError('Invalid normal starting markers')
        if p['generation_mode'] == 'balanced':
            raise ValueError('Invalid generation mode')
        if not random_mode and np.any((states == 14) & (source['status'] != 'active')):
            raise ValueError('Visible normal question marks require an active game')
    for name in ('revealed_count', 'flag_count', 'visible_question_marks'):
        _integer(p[name], name)
    if not random_mode:
        for name in ('mine_count', 'elapsed_seconds'):
            _integer(p[name], name)
    if source['opened_surfaces'] is None or source['rendering']['mode'] != 'grid':
        raise ValueError('schema 5 requires grid mode and opened surfaces')
    width, height = source['image_size']
    native = source['rendering']['native_size']
    params = source['rendering']['style_parameters']
    padded = tuple(_padded_extent(n, params['gap']) for n in native)
    pitch_info = p['pitch_sampling']
    historical = 'path' in pitch_info
    _fields(pitch_info, 'path requested_pitch' if historical else 'requested_pitch', 'pitch sampling')
    if historical and (pitch_info['path'] not in ('native', 'scaled') or
                       (config is not None and not config.historical)):
        raise ValueError('Invalid historical pitch metadata')
    requested_pitch = pitch_info['requested_pitch']
    _range(requested_pitch, (0, math.inf), 'requested_pitch')
    if requested_pitch <= 0 or (historical and not 8 <= requested_pitch <= 64):
        raise ValueError('Invalid requested pitch')
    if params['pitch_x'] != params['pitch_y'] or params['zoom'] != 1:
        raise ValueError('Invalid native pitch geometry')
    capture = p['capture_transform']
    _fields(capture, 'resize_factor actual_scale brightness contrast blur jpeg_quality resampling', 'capture_transform')
    factor = capture['resize_factor']
    _number(factor, 'resize_factor')
    if factor <= 0 or tuple(max(1, round(n * factor)) for n in padded) != (width, height):
        raise ValueError('capture dimensions disagree with resize factor')
    if len(capture['actual_scale']) != 2 or any(not _close(a, b) for a, b in zip(capture['actual_scale'], (width/padded[0], height/padded[1]), strict=True)):
        raise ValueError('capture actual_scale disagrees with raster dimensions')
    if historical:
        if pitch_info['path'] == 'native' and factor != 1:
            raise ValueError('Historical native capture must have unit scale')
        if pitch_info['path'] == 'scaled' and any(not 8 - 1e-7 <= v <= 32 + 1e-7 for v in final_pitch):
            raise ValueError('Historical scaled pitch outside 8–32 px')
    elif not _close(factor, requested_pitch / params['pitch_x']):
        raise ValueError('resize_factor disagrees with pitch sampling')
    if len(p['final_pitch']) != 2 or any(not _close(a, b) for a, b in zip(p['final_pitch'], final_pitch, strict=True)):
        raise ValueError('final_pitch disagrees with renderer geometry')
    requested, fitted, resolved = (p[name] for name in ('requested_scene', 'fitted_scene', 'resolved_scene'))
    for scene in (requested, fitted, resolved):
        if scene['mode'] != 'grid' or len(scene['windows']) != 1 or scene['windows'][0]['type'] != 'minesweeper':
            raise ValueError('scene must contain one grid board')
    if {k: v for k, v in resolved.items() if k != 'layout'} != fitted:
        raise ValueError('resolved scene disagrees with fitted scene')
    layout = resolved['layout']
    if (len(layout) != 1 or layout[0]['index'] != 0
            or tuple(layout[0]['content_size']) != tuple(native)
            or layout[0]['cell_size'] != fitted['windows'][0]['content']['appearance']['cell_size']):
        raise ValueError('resolved layout disagrees with native render')
    before, game = requested['windows'][0]['content'], fitted['windows'][0]['content']
    comparable = deepcopy(requested)
    comparable['windows'][0]['content']['appearance']['cell_size'] = game['appearance']['cell_size']
    fitted_appearance = game['appearance']
    correction = fitted_appearance.get('legibility_capture_scale')
    legibility = params.get('symbol_legibility')
    saved = config.to_dict() if config is not None else None
    sampled = p['sampling']['games'][0]
    policy = saved['sampling'].get('legibility', {}) if saved is not None else sampled
    deterministic = (config.generator_revision in DETERMINISTIC_REVISIONS if config is not None
                     else 'min_flag_size' in sampled and 'symbol_legibility_enabled' not in sampled)
    glyph_height = fitted_appearance.get('minimum_glyph_height')
    if deterministic:
        if 'symbol_legibility_enabled' in sampled or 'minimum_glyph_height' not in sampled:
            raise ValueError('Invalid native legibility metadata')
        expected = policy['min_glyph_height'] if saved is not None else sampled['minimum_glyph_height']
        if glyph_height != expected or sampled['minimum_glyph_height'] != expected:
            raise ValueError('glyph legibility disagrees with saved policy')
        if (correction is not None) != any(sampled.get(key) is not None for key in
                                           ('minimum_glyph_height', 'min_flag_size', 'min_mine_size')):
            raise ValueError('legibility scale disagrees with native requirements')
    else:
        if saved is not None and 'legibility' in saved['sampling']:
            probability = policy['probability']
            enabled = sampled.get('symbol_legibility_enabled')
            if (type(enabled) is not bool or enabled != (correction is not None)
                    or (probability in (0, 1) and enabled != bool(probability))):
                raise ValueError('symbol legibility disagrees with saved probability or activation')
        elif saved is not None and saved.get('enforce_symbol_legibility', False) != (correction is not None):
            raise ValueError('symbol legibility disagrees with saved policy')
        if 'minimum_glyph_height' in sampled or glyph_height is not None:
            if 'minimum_glyph_height' not in sampled or sampled['minimum_glyph_height'] != glyph_height:
                raise ValueError('glyph legibility disagrees with activation')
            if saved is not None and 'legibility' in saved['sampling']:
                if 'min_glyph_height' in policy:
                    expected = policy['min_glyph_height']
                    if policy['glyph_requires_symbol_activation'] and not enabled:
                        expected = None
                else:
                    mode = policy.get('glyph_mode')
                    if mode is None:
                        mode = 'extended' if correction is not None else 'off'
                    expected = {'safe': 8., 'extended': 5., 'off': None}[mode]
                if glyph_height != expected:
                    raise ValueError('glyph legibility disagrees with saved policy')
        elif saved is not None and (config.generator_revision in (ACTIVATION_GENERATOR_REVISION, LEGACY_GENERATOR_REVISION)
                                    or policy.get('glyph_mode') is not None):
            raise ValueError('missing glyph legibility decision')
    if glyph_height is not None:
        _range(glyph_height, (0., math.inf), 'minimum glyph height')
        if glyph_height <= 0:
            raise ValueError('invalid glyph height')
        comparable['windows'][0]['content']['appearance']['minimum_glyph_height'] = glyph_height
    if correction is not None:
        if (not isinstance(correction, (tuple, list)) or len(correction) != 2
                or any(not _close(a, b) for a, b in zip(correction, capture['actual_scale'], strict=True))):
            raise ValueError('legibility scale disagrees with capture')
        comparable['windows'][0]['content']['appearance']['legibility_capture_scale'] = correction
        explicit_pitch = (config.generator_revision == GENERATOR_REVISION if config is not None
                          else 'legibility_pitch_scale' in fitted_appearance)
        if explicit_pitch:
            pitch_scale = fitted_appearance.get('legibility_pitch_scale')
            if (not isinstance(pitch_scale, (tuple, list)) or len(pitch_scale) != 2
                    or any(not _close(a, b) for a, b in zip(pitch_scale, correction, strict=True))):
                raise ValueError('legibility pitch scale disagrees with capture')
            comparable['windows'][0]['content']['appearance']['legibility_pitch_scale'] = pitch_scale
    minima = {}
    # Older annotations predate the per-board size fields.
    has_sizes = any(key in sampled or key in fitted_appearance for key in ("min_flag_size", "min_mine_size"))
    for kind in ('flag', 'mine'):
        key = f'min_{kind}_size'
        expected = policy.get(key) if deterministic or has_sizes else None
        if deterministic and key not in sampled:
            raise ValueError('missing native symbol minimum')
        for value, target in ((sampled.get(key), expected),
                              (fitted_appearance.get(key), expected if correction is not None else None)):
            if value is None and target is None:
                continue
            if not isinstance(value, (list, tuple)) or len(value) != 2 or target is None or tuple(value) != tuple(target):
                raise ValueError('symbol minimum disagrees with policy or activation')
            for dimension in value:
                _integer(dimension, key, 1)
        if expected is not None and correction is not None:
            comparable['windows'][0]['content']['appearance'][key] = fitted_appearance[key]
            minima[kind] = tuple(expected)
    if correction is not None or glyph_height is not None:
        diagnostic_scale = capture['actual_scale'] if correction is not None else (1., 1.)
        _validate_symbol_legibility(legibility, diagnostic_scale, params, glyph_height,
                                    correction is not None, 'minimum_glyph_height' in sampled, minima,
                                    deterministic=deterministic,
                                    minimum_stage=config.generator_revision == GENERATOR_REVISION if config else None)
    elif legibility is not None:
        raise ValueError('unrequested symbol legibility')
    if comparable != fitted or game['appearance']['cell_size'] > before['appearance']['cell_size']:
        raise ValueError('fitting may only reduce cell size and set legibility options')
    if ((game['status'] is None and not random_mode)
            or (game['status'], source['status']) not in {(s, s) for s in ('new', 'active', 'won', 'lost', None)} | {('active', 'won'), ('lost', 'won')}
            or (game['rows'], game['columns'], game['mine_count'], game['generation_mode'], game['elapsed_seconds']) != (
                source['rows'], source['columns'], p['mine_count'], p['generation_mode'], p['elapsed_seconds'])):
        raise ValueError('game request disagrees with board provenance')
    rendering = source['rendering']
    appearance = game['appearance']
    if (appearance['style'] != rendering['style'] or appearance.get('theme', 'default') != rendering['theme']
            or appearance['cell_size'] != rendering['style_parameters']['base_cell_size']
            or not _close(appearance['zoom'], rendering['style_parameters']['zoom'])):
        raise ValueError('fitted appearance disagrees with renderer')
    if random_mode:
        if any(value is not None for value in (source['status'], game['status'], game['mine_count'],
                game['progress'], game['elapsed_seconds'], p['mine_count'], p['mine_density'],
                p['requested_progress'], p['realized_progress'], p['elapsed_seconds'])):
            raise ValueError('Random visual boards cannot have gameplay values')
        if p['sampling']['games'][0]['gameplay_category'] is not None:
            raise ValueError('Random visual boards cannot have a gameplay category')
        if source['rendering']['style'] != 'windows7' and np.any(states == 15):
            raise ValueError('flag_on_mine requires Windows 7')
        opened = _matrix(source['opened_surfaces'], bool, 'opened_surfaces')
        if not np.array_equal(opened, ~np.isin(states, (9, 10, 14))):
            raise ValueError('visual opened surfaces disagree with cell states')
        payload = json.dumps(list(states.shape)).encode('ascii') + states.astype(np.int8).tobytes()
        if current:
            payload += markers.tobytes()
        digest = sha256(payload).hexdigest()
        if source['board_id'] != 'board-' + digest or source['game_state_id'] != 'state-' + digest:
            raise ValueError('visual board identity disagrees with cells')
        if ((p['revealed_count'], p['flag_count'], p['visible_question_marks']) !=
                (int(np.count_nonzero(states <= 8)), int(np.count_nonzero(np.isin(states, (10, 13, 15)))),
                 int(np.count_nonzero(states == 14)))):
            raise ValueError('visible counts disagree with cells')
    else:
        if not _close(game['progress'], p['requested_progress']):
            raise ValueError('requested progress disagrees with game')
        area, mines = states.size, p['mine_count']
        if not 0 < mines < area or not _close(p['mine_density'], mines / area):
            raise ValueError('invalid mine count or density')
        revealed = int(np.count_nonzero(states <= 8))
        flags = int(np.count_nonzero(np.isin(states, (10, 13, 15))))
        marks = int(np.count_nonzero(states == 14))
        safe = area - mines
        if ((revealed, flags, marks) != (p['revealed_count'], p['flag_count'], p['visible_question_marks'])
                or revealed > safe or not _close(p['realized_progress'], revealed / safe)):
            raise ValueError('visible counts or realized progress disagree with cells')
        status = source['status']
        if np.any(states == 15) and not (status == 'lost' and source['rendering']['style'] == 'windows7'):
            raise ValueError('flag_on_mine requires a Windows 7 lost-game appearance')
        if status == 'lost' and source['rendering']['style'] == 'windows7' and np.any(states == 10):
            raise ValueError('Windows 7 lost-game flags must be annotated flag_on_mine')
        if ((status == 'new' and (revealed != 0 or np.any(states != 9) or p['elapsed_seconds'] != 0))
                or (status == 'active' and not 0 < revealed < safe)
                or (status == 'won' and revealed != safe)
                or (status == 'lost' and np.count_nonzero(states == 12) != 1)):
            raise ValueError('visible cells disagree with game status')
        if p['generation_mode'] not in ('normal', 'balanced'):
            raise ValueError('Invalid generation mode')
        if status == 'active' and np.any(np.isin(states, (11, 12, 13))):
            raise ValueError('active game displays a lost-game cell')
        if status == 'won' and np.count_nonzero(states == 10) != mines:
            raise ValueError('won game must display flags on all mines')
        if not current and p['generation_mode'] == 'normal':
            limit = game.get('question_mark_limit', 0)
            _integer(limit, 'question_mark_limit')
            if marks > limit or (limit and game['status'] not in ('active', 'lost')):
                raise ValueError('normal game question marks disagree with request')
    if config is None:
        return
    data = config.to_dict()
    if config.historical:
        if not historical:
            raise ValueError('Missing historical pitch metadata')
        probability = data['native_probability']
        if (pitch_info['path'] == 'native' and probability == 0) or (pitch_info['path'] == 'scaled' and probability == 1):
            raise ValueError('Historical pitch path disabled by policy')
        if not any(lo <= requested_pitch <= hi and weight > 0 for lo, hi, weight in data['pitch_distribution']):
            raise ValueError('Requested pitch outside enabled bands')
        minimum_body = data['sampling']['board']['min_effective_cell_size']
        if minimum_body is not None and any(params['cell_size'] * scale < minimum_body
                                            for scale in capture['actual_scale']):
            raise ValueError('Effective cell body below saved policy minimum')
    else:
        board_policy = data['sampling']['board']
        cap = _saved_cap(board_policy, game['rows'], game['columns'])
        if 'resolution' in board_policy:
            resolution = board_policy['resolution']
            minimum = resolution['target_minimum'][data['sampling']['legibility']['glyph_mode']]
            native = resolution['native_minimum']
        else:
            minimum = board_policy['min_target_pitch']
            native = _native_cell_minimum(board_policy)
            if not any(weight > 0 and minimum <= lo <= requested_pitch <= hi <= cap
                       for (lo, hi), weight in board_policy['target_pitch_distribution']):
                raise ValueError('Requested pitch outside enabled bands')
        if not minimum <= requested_pitch <= cap:
            raise ValueError('Requested pitch outside enabled bands')
        if not native <= params['cell_size'] <= cap:
            raise ValueError('Native cell size outside policy')
        if glyph_height is not None and legibility['font']['native_dimensions'][1] + 1e-7 < glyph_height:
            raise ValueError('Native glyph height below policy')
    for size in (padded, (width, height)):
        _size_budget(size, data['standalone_source_budget'])
    expected_seed = f"{data['seed']}:{annotation['split']}:{int(annotation['sample_id'])}:{p['attempt']}:scene"
    if p['attempt_seed'] != expected_seed or p['attempt'] >= data['max_attempts']:
        raise ValueError('invalid attempt seed or attempt number')
    mode = p['generation_mode']
    policy = data['sampling']
    if current:
        gameplay = policy['gameplay']
        _enabled(config.gameplay_mode_weights, mode, 'Generation mode')
        if not random_mode:
            actual = game.get('gameplay_options', {})
            if set(actual) != set(_PROBABILITIES + _RATIOS) or any(
                    actual[key] != gameplay[key] for key in _PROBABILITIES) or any(
                    tuple(actual[key]) != tuple(gameplay[key]) for key in _RATIOS):
                raise ValueError('Gameplay options disagree with saved policy')
            if source['status'] == 'new' and gameplay['starting_marker_probability'] in (0, 1):
                if bool(markers.any()) != bool(gameplay['starting_marker_probability']):
                    raise ValueError('Starting markers disagree with saved policy')
        _matches_policy(p, source, policy, game, before)
        return
    probability = data['normal_probability']
    if mode == 'random':
        if data.get('random_probability', 0) <= 0:
            raise ValueError('Generation mode disabled by saved policy')
    elif mode == 'normal' and probability > 0:
        policy = {**policy, 'gameplay': data['normal_gameplay'], 'board': {
            **policy['board'], 'mine_density_range': data['normal_mine_density_range'],
            'use_standard_mine_counts': data['normal_use_standard_mine_counts']}}
    elif mode != 'balanced' or probability + data.get('random_probability', 0) >= 1:
        raise ValueError('Generation mode disabled by saved policy')
    _matches_policy(p, source, policy, game, before)


def _validate_symbol_legibility(record, capture_scale, params, height, symbols, native_policy, minima=None, *, deterministic=False, minimum_stage=None):
    # Historical records used a joint native/capture width and height target.
    targets = {}
    if height is not None:
        targets['font'] = None
    elif symbols and not native_policy and not deterministic:
        targets['font'] = (3., 5.)
    if deterministic:
        targets.update(minima)
        if params.get('mine_design') == 'asterisk':
            targets.pop('mine', None)
    elif symbols:
        targets['flag'] = (minima or {}).get('flag', (3., 5.))
        # Mirror the renderer's applicability rule for standalone dataset readers.
        # Asterisk mines use the board font. Implicit designs are graphical.
        if params.get('mine_design') != 'asterisk':
            targets['mine'] = (minima or {}).get('mine', (5., 5.))
    _fields(record, ' '.join(targets), 'symbol_legibility')
    if minimum_stage is None:
        minimum_stage = deterministic and any('minimum_stage_dimensions' in item for item in record.values())
    for kind, target in targets.items():
        item = record[kind]
        minimum_field = 'minimum_glyph_height' if target is None else 'minimum_dimensions'
        if deterministic:
            minimum_field += ' original_dimensions'
        if minimum_stage:
            minimum_field += ' minimum_stage_dimensions'
        _fields(item, 'multiplier sampled_scale effective_scale native_dimensions final_dimensions '
                'minimum_met within_safe_extent ' + minimum_field, 'symbol legibility record')
        _range(item['multiplier'], (1., math.inf), 'symbol multiplier')
        sampled = params.get(f'{kind}_scale', 1.)
        if not _close(item['sampled_scale'], sampled) or sampled <= 0 or not _close(
                item['effective_scale'], sampled * item['multiplier']):
            raise ValueError('symbol scale disagrees with sampled scale or multiplier')
        for field in ('native_dimensions', 'final_dimensions', 'minimum_dimensions') if target else ('native_dimensions', 'final_dimensions'):
            values = item[field]
            if not isinstance(values, (list, tuple)) or len(values) != 2:
                raise ValueError('invalid symbol dimensions')
            for value in values:
                _range(value, (0., math.inf), 'symbol dimension')
        native, final = item['native_dimensions'], item['final_dimensions']
        if deterministic:
            original = item['original_dimensions']
            if not isinstance(original, (list, tuple)) or len(original) != 2:
                raise ValueError('invalid original dimensions')
            for value, resolved in zip(original, native, strict=True):
                _range(value, (0., math.inf), 'original dimension')
                if not _close(value * item['multiplier'], resolved):
                    raise ValueError('original dimensions disagree with multiplier')
        scales = capture_scale if kind == 'font' else (min(capture_scale),) * 2
        measured = native
        if minimum_stage:
            measured = item['minimum_stage_dimensions']
            if not isinstance(measured, (list, tuple)) or len(measured) != 2:
                raise ValueError('invalid minimum-stage dimensions')
            for value, resolved, factor in zip(measured, native, scales, strict=True):
                _range(value, (0., math.inf), 'minimum-stage dimension')
                if not _close(value, resolved * min(1., factor)):
                    raise ValueError('minimum-stage dimensions disagree with pitch')
        if any(
                not _close(a * scale, b) for a, scale, b in zip(native, scales, final, strict=True)):
            raise ValueError('symbol dimensions disagree with capture or minimum')
        if target is None:
            if not _close(item['minimum_glyph_height'], height) or item['multiplier'] > 4:
                raise ValueError('invalid native glyph requirement')
            met = measured[1] + 1e-7 >= height
        else:
            if tuple(item['minimum_dimensions']) != target:
                raise ValueError('incorrect symbol minimum')
            if not deterministic and not minima:
                measured = [min(a, b) for a, b in zip(native, final, strict=True)]
            met = all(a + 1e-7 >= minimum for a, minimum in zip(measured, target, strict=True))
        if deterministic and item['multiplier'] > 1:
            if minimum_stage:
                original = [v * min(1., factor) for v, factor in zip(original, scales, strict=True)]
            already_met = (original[1] >= height if target is None else
                           all(a >= b for a, b in zip(original, target, strict=True)))
            if already_met:
                raise ValueError('unnecessary symbol enlargement')
        if type(item['minimum_met']) is not bool or item['minimum_met'] != met:
            raise ValueError('incorrect symbol minimum status')
        if type(item['within_safe_extent']) is not bool or (item['multiplier'] > 1 and not item['within_safe_extent']):
            raise ValueError('unsafe symbol enlargement')


def _matches_policy(p, source, policy, game, before):
    sampling = p['sampling']
    if len(sampling['games']) != 1:
        raise ValueError('expected one sampling record')
    sampled = sampling['games'][0]
    board, board_policy = sampled['board'], policy['board']
    branch = board['branch']
    _enabled(board_policy['board_size_weights'], branch, 'board branch')
    rows, columns = source['rows'], source['columns']
    if (board['rows'], board['columns'], board['mine_count']) != (rows, columns, p['mine_count']):
        raise ValueError('sampled board differs from game')
    dimensions = {'beginner': (9, 9), 'intermediate': (16, 16), 'expert': (16, 30)}
    counts = {'beginner': 10, 'intermediate': 40, 'expert': 99}
    if branch in dimensions and (rows, columns) != dimensions[branch]:
        raise ValueError('standard board dimensions disagree with branch')
    if branch not in (*dimensions, 'variable'):
        raise ValueError('invalid board branch')
    maximum = dict(board_policy['max_board_dimension_by_count'])[1]
    if not all(board_policy['min_board_dimension'] <= n <= maximum for n in (rows, columns)):
        raise ValueError('board dimensions outside saved policy')
    ratio = board['aspect_ratio']
    if branch == 'variable':
        _number(ratio, 'aspect_ratio')
        longer, shorter = max(rows, columns), min(rows, columns)
        if 'resolution_caps' in board_policy and not any(
                item['weight'] > 0 and item['range'][0] <= longer <= item['range'][1]
                for item in board_policy['board_dimension_distribution'].values()):
            raise ValueError('Variable board outside enabled dimension categories')
        if (ratio <= 0 or round(longer / ratio) != shorter
                or not any(weight > 0 and lo <= ratio <= min(hi, maximum / board_policy['min_board_dimension'])
                           for (lo, hi), weight in board_policy['aspect_ratio_weights'])):
            raise ValueError('sampled aspect ratio disagrees with policy or dimensions')
        portrait = board_policy['portrait_probability']
        if (rows > columns and portrait == 0) or (columns > rows and portrait == 1):
            raise ValueError('board orientation disabled by policy')
    elif ratio is not None:
        raise ValueError('standard board cannot have an aspect ratio draw')
    area, mines = rows * columns, p['mine_count']
    if p['generation_mode'] == 'random':
        pass
    elif branch in dimensions and board_policy['use_standard_mine_counts']:
        if mines != counts[branch]:
            raise ValueError('standard board mine count disagrees with policy')
    else:
        lo, hi = board_policy['mine_density_range']
        min_count = max(1, min(area - 1, round(area * lo)))
        max_count = max(1, min(area - 1, round(area * hi)))
        if not min_count <= mines <= max_count:
            raise ValueError('mine count outside rounded density range')
    if 'cell_size_distribution' in board_policy:
        distribution = board_policy['cell_size_distribution']
        cell = distribution[board['cell_size_category']]
        if cell['weight'] <= 0 or not cell['range'][0] <= board['cell_size'] <= cell['range'][1]:
            raise ValueError('sampled cell size outside policy')
        if board['cell_size'] != before['appearance']['cell_size']:
            raise ValueError('sampled cell size disagrees with request')
        minimum = min(entry['range'][0] for entry in distribution.values())
        if not min(minimum, board['cell_size']) <= game['appearance']['cell_size'] <= board['cell_size']:
            raise ValueError('fitted cell size is outside shared fitting limits')
    else:
        native = (board_policy['resolution']['native_minimum'] if 'resolution' in board_policy
                  else _native_cell_minimum(board_policy))
        cap = _saved_cap(board_policy, rows, columns)
        if 'native_cell_size_distribution' in board_policy and not any(
                weight > 0 and native <= lo <= board['cell_size'] <= (hi if hi == cap else hi - 1) and hi <= cap
                for (lo, hi), weight in board_policy['native_cell_size_distribution']):
            raise ValueError('sampled cell size outside policy')
        if not native <= board['cell_size'] <= cap:
            raise ValueError('sampled cell size outside policy')
        adjustment = sampled.get('native_cell_size_adjustment', sampled.get('native_size_adjustment', {}))
        if not board['cell_size'] <= before['appearance']['cell_size'] <= cap or (
                adjustment and adjustment['initial'] != board['cell_size']):
            raise ValueError('sampled cell size disagrees with request')
        if not native <= game['appearance']['cell_size'] <= before['appearance']['cell_size']:
            raise ValueError('fitted cell size is outside shared fitting limits')
    if p['generation_mode'] != 'random':
        gameplay = policy['gameplay']
        category = sampled['gameplay_category']
        _enabled(gameplay['progress_category_weights'], category, 'gameplay category')
        status = game['status']
        if category == 'hidden':
            if status != 'new' or p['requested_progress'] != 0:
                raise ValueError('hidden category requires a new game')
        elif category == 'finished':
            if status not in ('won', 'lost'):
                raise ValueError('finished category requires won or lost')
            _enabled(gameplay['finished_status_weights'], status, 'finished status')
            if status == 'won' and p['requested_progress'] != 1:
                raise ValueError('won game requires complete requested progress')
            if status == 'lost':
                _range(p['requested_progress'], gameplay['lost_progress_range'], 'lost progress')
        else:
            if status != 'active':
                raise ValueError('progress category requires an active game')
            _range(p['requested_progress'], gameplay['progress_ranges'][category], 'active progress')
        if p['generation_mode'] != gameplay.get('generation_mode', 'normal') or sampled['generation_mode'] != p['generation_mode']:
            raise ValueError('generation mode disagrees with policy')
        if status != 'new':
            _range(p['elapsed_seconds'], gameplay['elapsed_seconds_range'], 'elapsed seconds')
        if gameplay.get('generation_mode') == 'normal' and game.get('question_mark_limit', 0):
            if gameplay['question_mark_probability'] == 0:
                raise ValueError('question mark requests disabled by saved policy')
            _range(game['question_mark_limit'], gameplay['question_mark_count_range'], 'question_mark_limit')
    elif sampled['generation_mode'] != 'random':
        raise ValueError('generation mode disagrees with policy')
    style_policy = policy['appearance']['style']
    _enabled(style_policy['board_style_weights'], source['rendering']['style'], 'board style')
    _enabled(style_policy['appearance_mode_weights'], sampled['appearance']['appearance_mode'], 'appearance mode')
    if source['rendering']['style'] == 'windows7':
        _enabled(style_policy['windows7_theme_weights'], source['rendering']['theme'], 'theme')
    parameters = source['rendering']['style_parameters']
    for key in ('font_family', 'font_scale', 'bold', 'font_sx', 'font_sy', 'font_dx', 'font_dy'):
        if key in game['appearance'] and game['appearance'][key] != parameters[key]:
            raise ValueError(f'rendered {key} disagrees with appearance request')
    if sampled['appearance']['appearance_mode'] == 'mixed':
        font_policy = policy['appearance']['font']
        for key in ('font_scale', 'font_sx', 'font_sy', 'font_dx', 'font_dy'):
            if key in game['appearance']:
                _range(game['appearance'][key], font_policy[key + '_range'], key)
    zoom = game['appearance']['zoom']
    if not any(_close(zoom, key) and weight > 0 for key, weight in policy['game_ui']['game_zoom_weights']):
        raise ValueError('game zoom disabled by policy')
    capture = p['capture_transform']
    cp = policy['capture']
    if cp['resize_probability'] != 0:
        raise ValueError('Generic resize_factor sampling must be disabled')
    for field, bounds in (('brightness', 'brightness_range'), ('contrast', 'contrast_range')):
        _range(capture[field], cp[bounds], field)
    for field, weights in (('blur', 'blur_weights'), ('jpeg_quality', 'jpeg_quality_weights')):
        if not any(value == capture[field] and weight > 0 for value, weight in cp[weights]):
            raise ValueError(f'{field} disabled by policy')
    weights = cp['upsampling_weights'] if 'upsampling_weights' in cp else cp['resampling_weights']
    if min(capture['actual_scale']) < 1:
        weights = cp.get('downsampling_weights', weights)
    _enabled(weights, capture['resampling'], 'resampling')
    sampled_capture = sampling['capture']
    if any(sampled_capture[name] != capture[name] for name in ('resize_factor', 'brightness', 'contrast', 'blur', 'jpeg_quality', 'resampling')):
        raise ValueError('capture sampling disagrees with transform')
