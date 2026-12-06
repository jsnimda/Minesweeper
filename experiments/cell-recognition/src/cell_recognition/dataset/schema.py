"""JSON contract for complete synthetic board observations, versions 1–3.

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
to the entire render before any whole-image resize. Target arrays are all
row-major. The canonical cell_states also serve as visible class indices.
Future extraction should read the PNG and exact edges at the needed output
resolution. No cell crops or classifier preprocessing belong in this format.

The root manifest declares the synthetic board-identity evaluation policy.
Future held-out theme, palette, rare-state, large-board and real screenshot
evaluations need their own explicit policies, separate from this random split.
"""

from hashlib import sha256
import json
import math
import re

import numpy as np

from .palette_policy import validate_palette_record

from ..labels import (
    CONTENT_CLASSES, SURFACE_CLASSES, SURFACE_IGNORE_INDEX, VISIBLE_CLASSES,
    encode_cell_targets,
)
from .constants import SPLITS
from .sampling_config import (
    BOARD_RANGES, PROGRESS_RANGES, STATUSES,
    TARGET_NUMBERS, THEMES, LEGACY_STYLES, LegacySamplingConfig, SamplingConfig,
)


SCHEMA_VERSION = 3
LEGACY_EXPORT_SCHEMA_VERSION = 2
SCHEMA3_GENERATOR_REVISION = "cell-recognition-board-export-v4"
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


def config_fingerprint(config: SamplingConfig) -> str:
    """Hash semantic settings without requiring the generation package at runtime.

    Historical configurations retain their original complete-snapshot hash.
    Schema 3 follows geometry by excluding execution-only settings.
    """
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    snapshot = config.to_dict()
    if set(snapshot) == {"train", "val", "test", "seed", "workers", "png_compression", "max_attempts",
                         "progress", "standalone_source_budget", "sampling"}:
        snapshot = {key: value for key, value in snapshot.items()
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
    if record["schema_version"] not in (1, 2, 3):
        raise ValueError("unsupported dataset schema version")


def _text(value, name):
    if type(value) is not str or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _identity(value, pattern, name):
    if type(value) is not str or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {name}")


def validate_manifest(manifest: dict) -> SamplingConfig:
    """Validate dataset.json and return its effective sampling configuration."""
    if type(manifest) is not dict or "schema_version" not in manifest:
        raise ValueError("dataset manifest must contain schema_version")
    _version(manifest)
    config_field = "generation_config" if manifest["schema_version"] == 3 else "sampling_config"
    _fields(manifest, f"schema_version dataset_name evaluation_policy labels {config_field} "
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
    if manifest['schema_version'] == 3 and provenance['generator_revision'] != SCHEMA3_GENERATOR_REVISION:
        raise ValueError('schema 3 requires the current generator revision')
    if type(provenance["environment"]) is not dict or not provenance["environment"]:
        raise ValueError("environment must describe the generation environment")

    if manifest["schema_version"] == 3:
        from .schema_v3 import SavedGenerationConfig
        config = SavedGenerationConfig(manifest[config_field])
    else:
        config_type = LegacySamplingConfig if manifest["schema_version"] == 1 else SamplingConfig
        config = config_type.from_dict(manifest[config_field])
    if manifest["config_sha256"] != config_fingerprint(config):
        raise ValueError(f"config_sha256 does not match {config_field}")
    return config


def _edges(values, count, extent, name):
    if not isinstance(values, (tuple, list)) or len(values) != count + 1:
        raise ValueError(f"{name} must contain one more edge than there are cells")
    for value in values:
        _number(value, name)
    if values[0] < 0 or values[-1] > extent or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError(f"{name} must be strictly increasing inside the source image")


def _source(source, version):
    _fields(source, "board_id game_state_id status rows columns image_size x_edges y_edges "
            "cell_states opened_surfaces rendering", "source")
    _identity(source["board_id"], "board-[0-9a-f]{64}", "board_id")
    _identity(source["game_state_id"], "state-[0-9a-f]{64}", "game_state_id")
    if source["status"] not in STATUSES:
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
    if rendering["mode"] not in ("grid", "game", "desktop"):
        raise ValueError("unsupported render mode")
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
    if version in (2, 3) and rendering['mode'] == 'grid':
        native_width, native_height = rendering['native_size']
        gap = params['gap']
        for axis, count, native, final, pitch, cell in (
            ('x_edges', columns, native_width, width, params['pitch_x'], params['cell_width']),
            ('y_edges', rows, native_height, height, params['pitch_y'], params['cell_height']),
        ):
            if pitch != cell + gap or native != count * pitch - gap:
                raise ValueError(f'{axis} native dimensions disagree with renderer pitch')
            expected = [0., *(float(index * pitch - gap / 2) * final / native
                              for index in range(1, count)), float(final)]
            if any(not math.isclose(actual, target, rel_tol=0, abs_tol=1e-7)
                   for actual, target in zip(source[axis], expected, strict=True)):
                raise ValueError(f'{axis} disagree with renderer cell boundaries')
    return (rows, columns), source_pitch(source)


def source_pitch(source: dict) -> tuple[float, float]:
    """Final repeat pitch along x and y from validated source annotations."""
    width, height = source["image_size"]
    rendering = source["rendering"]
    native_width, native_height = rendering["native_size"]
    params = rendering["style_parameters"]
    return (params["pitch_x"] * (width / native_width),
            params["pitch_y"] * (height / native_height))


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


def _sampling(provenance, source, states, final_pitch, config, version):
    _fields(provenance, "sample_seed game_seed scene_seed appearance_seed board_category pitch_bin "
            "requested_pitch appearance_policy progress_category requested_progress realized_progress "
            "mine_count elapsed_seconds generation_mode target_category target_position target_observed "
            "requested_question_marks visible_question_marks", "sample provenance",
            optional=("flag_count", "revealed_count", "strong_palette" if version == 1 else "requested_appearance"))
    for name in ("sample_seed", "game_seed", "scene_seed", "appearance_seed", "pitch_bin",
                 "mine_count", "elapsed_seconds", "requested_question_marks", "visible_question_marks"):
        _integer(provenance[name], name)
    _integer(provenance["requested_pitch"], "requested_pitch", 1)
    category = provenance["board_category"]
    appearance = provenance["appearance_policy"]
    if type(category) is not str or category not in BOARD_RANGES:
        raise ValueError("unsupported board category")
    if version == 1 and source["rendering"]["style"] not in LEGACY_STYLES:
        raise ValueError("unsupported schema-v1 rendering style")
    if version == 2:
        requested = provenance.get("requested_appearance")
        rendering = source["rendering"]
        if (appearance != "shared" or not isinstance(requested, dict)
                or requested.get("style") != rendering["style"] or requested.get("theme") != rendering["theme"]
                or requested.get("cell_size") != rendering["style_parameters"]["base_cell_size"]
                or requested.get("zoom") != 1.):
            raise ValueError("shared appearance request disagrees with rendering")
    elif appearance not in ("faithful", "moderate", "strong"):
        raise ValueError("unsupported appearance policy")
    if appearance == "strong":
        rendering = source["rendering"]
        validate_palette_record(provenance.get("strong_palette"), rendering["style"], rendering["style_parameters"])
    elif "strong_palette" in provenance:
        raise ValueError("strong palette provenance requires the strong appearance policy")
    status = source["status"]
    requested = provenance["requested_progress"]
    realized = provenance["realized_progress"]
    mines = provenance["mine_count"]
    _number(requested, "requested_progress")
    _number(realized, "realized_progress")
    if (not 0 <= requested <= 1 or (status == "active" and not 0 < requested < 1)
            or (status == "new" and (requested != 0 or provenance["elapsed_seconds"] != 0))
            or (status == "won" and requested != 1)):
        raise ValueError("requested_progress or timer is incompatible with game status")
    progress = provenance["progress_category"]
    if (status == "active" and (type(progress) is not str or progress not in PROGRESS_RANGES)
            or status != "active" and progress is not None):
        raise ValueError("progress_category applies only to active games")
    safe = states.size - mines
    safe_revealed = np.count_nonzero(states <= VISIBLE_CLASSES.index("eight"))
    if (safe <= 0 or (status == "lost" and mines == 0) or safe_revealed > safe
            or (status == "new" and not np.all(states == VISIBLE_CLASSES.index("hidden")))
            or (status == "active" and not 0 < safe_revealed < safe)
            or (status == "won" and safe_revealed != safe)
            or not 0 <= realized <= 1
            or not math.isclose(realized, safe_revealed / safe, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("mine_count or realized_progress disagrees with visible cells")
    flags = np.count_nonzero(np.isin(states, [VISIBLE_CLASSES.index("flag"),
                                            VISIBLE_CLASSES.index("wrong_flag")]))
    for name, expected in (("flag_count", flags), ("revealed_count", safe_revealed)):
        if name in provenance:
            _integer(provenance[name], name)
            if provenance[name] != expected:
                raise ValueError(f"{name} disagrees with visible cells")

    target = provenance["target_category"]
    position = provenance["target_position"]
    observed = provenance["target_observed"]
    mode = provenance["generation_mode"]
    if mode == "normal":
        if any(value is not None for value in (target, position, observed)):
            raise ValueError("normal generation cannot have targeted provenance")
    elif mode == "targeted":
        if (status == "new" or type(target) is not str or target not in TARGET_NUMBERS
                or mines < TARGET_NUMBERS[target]):
            raise ValueError("unsupported target for this game")
        if (not isinstance(position, (tuple, list)) or len(position) != 2
                or any(type(i) is not int or not 0 <= i < n for i, n in zip(position, states.shape))):
            raise ValueError("target_position must be an in-bounds [row, column]")
        if observed is not True or states[tuple(position)] != TARGET_NUMBERS[target]:
            raise ValueError("accepted targeted observations must display the requested target at target_position")
    else:
        raise ValueError("unsupported generation mode")

    marks = provenance["requested_question_marks"]
    visible_marks = provenance["visible_question_marks"]
    if (visible_marks != np.count_nonzero(states == VISIBLE_CLASSES.index("question_mark"))
            or not visible_marks <= marks <= states.size
            or (status == "active" and visible_marks != marks)
            or (marks and status not in ("active", "lost"))):
        raise ValueError("question mark counts disagree with visible cells or game status")
    if config is not None:
        _matches_sampling_config(provenance, source, final_pitch, config)


def _matches_sampling_config(provenance, source, final_pitch, config):
    category = provenance["board_category"]
    axis_ranges = config.dimensions[category]
    axes = source["rows"], source["columns"]
    if not config.board_weights[category] or not all(
        lo <= axis <= hi for axis, (lo, hi) in zip(axes, axis_ranges)
    ):
        raise ValueError("board dimensions or category disagree with sampling config")
    index = provenance["pitch_bin"]
    if index >= len(config.pitch_bins):
        raise ValueError("pitch_bin is absent from the sampling config")
    lower, upper, weight = config.pitch_bins[index]
    if not weight or not all(lower <= p <= upper for p in (provenance["requested_pitch"], *final_pitch)):
        raise ValueError("requested and realized pitch must lie in the selected pitch bin")
    rendering = source["rendering"]
    status = source["status"]
    if isinstance(config, LegacySamplingConfig):
        enabled = config.style_weights[rendering["style"]] and config.appearance_weights[provenance["appearance_policy"]]
    else:
        enabled = config.appearance["board_style_weights"].get(rendering["style"])
    if not (enabled and config.status_weights[status]):
        raise ValueError("observation uses a disabled status, style or appearance policy")
    if "strong_palette" in provenance:
        palette = provenance["strong_palette"]
        policy = config.strong_palette
        if (not policy.relationship_weights[palette["requested_relationship"]]
                or not policy.digit_mode_weights[palette["digit_mode"]]
                or palette["candidates"] > policy.max_candidates):
            raise ValueError("strong palette provenance disagrees with the sampling policy")
    if status == "active":
        progress = provenance["progress_category"]
        lo, hi = config.active_progress_ranges[progress]
        value = provenance["requested_progress"]
        if not config.active_progress_weights[progress] or not (lo <= value < hi or progress == "late" and value == hi):
            raise ValueError("requested_progress falls outside its enabled active category")
    if status == "lost":
        lo, hi = config.lost_progress_range
        if not lo <= provenance["requested_progress"] <= hi:
            raise ValueError("requested_progress falls outside the lost progress range")
    target = provenance["target_category"]
    if target is not None and (not config.targeted_fraction or not config.target_weights[target]):
        raise ValueError("observation uses a disabled target")
    marks = provenance["requested_question_marks"]
    if marks:
        lo, hi = config.question_mark_count_range
        if not config.question_mark_probability[status] or not lo <= marks <= hi:
            raise ValueError("requested question marks disagree with sampling config")
    if not all(config.limits.allows(*size) for size in (rendering["native_size"], source["image_size"])):
        raise ValueError("native or final canvas exceeds source limits")


def validate_annotation(annotation: dict, *, manifest: dict | None = None) -> None:
    """Validate one complete observation without reading files.

    Preserve the renderer's full effective style_parameters. Supply its
    opened_surfaces mask for new observations. Explicit null is reserved for
    annotations without recorded surface evidence and uses the label encoder's
    fallback, including ignored flags. Derived targets must match the encoder
    exactly. With a manifest, also validate the index, policy and fingerprint.
    """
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
    shape, final_pitch = _source(source, annotation['schema_version'])
    states = _targets(source, annotation["targets"], shape)
    if annotation["schema_version"] == 3:
        from .schema_v3 import validate_provenance
        validate_provenance(annotation, states, final_pitch, config)
    else:
        _sampling(annotation["provenance"], source, states, final_pitch, config, annotation["schema_version"])
