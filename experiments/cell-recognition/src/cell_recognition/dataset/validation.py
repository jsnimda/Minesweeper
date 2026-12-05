"""Independent, read-only validation of a published board collection."""

from collections import defaultdict
from copy import deepcopy
import json
import math
from numbers import Integral
from pathlib import Path

import numpy as np

from .loader import (
    InvalidBoardExtraction, _load_board, _load_metadata, _open_dataset, _read_json, _split_inventory,
)
from .sampling_config import SPLITS
from .statistics import DatasetStatistics


_LEVELS = ("metadata", "images", "extraction")
_UNRECONSTRUCTIBLE = [
    "attempts", "rejected draws and distributions", "retry history",
    "rejection reasons", "rejected cross-split identities",
    "palette candidate totals across all attempted requests",
]


def _diagnostic(stage, message, split=None, sample_id=None):
    return {"stage": stage, "split": split, "sample_id": sample_id, "message": str(message)}


def _check_extraction(board, extracted, height, width):
    metadata, cells = board.metadata, extracted.extraction
    shape = (metadata.rows, metadata.columns)
    if cells.images.shape != (*shape, height, width, 3) or cells.images.dtype != np.uint8:
        raise ValueError("extracted images do not match the requested board shape and RGB uint8 type")
    if cells.valid.shape != shape or cells.valid.dtype != np.bool_ or not cells.valid.all():
        raise ValueError("extraction validity mask does not match a complete board")
    rectangles = np.empty((*shape, 4), dtype=np.float64)
    rectangles[..., 0], rectangles[..., 2] = metadata.x_edges[:-1], metadata.x_edges[1:]
    rectangles[..., 1], rectangles[..., 3] = metadata.y_edges[:-1, None], metadata.y_edges[1:, None]
    if cells.source_rectangles.dtype != np.float64 or not np.array_equal(cells.source_rectangles, rectangles):
        raise ValueError("extracted source rectangles disagree with the stored lattice edges")
    if extracted.metadata is not metadata:
        raise ValueError("extracted board does not retain its source supervision and identity")
    flat = extracted.flatten()
    y, x = np.indices(shape)
    if (not np.array_equal(flat.row_indices, y.ravel())
            or not np.array_equal(flat.column_indices, x.ravel())
            or not np.array_equal(flat.extraction_valid, cells.valid.ravel())
            or not np.array_equal(flat.source_rectangles, rectangles.reshape(-1, 4))
            or any(not np.array_equal(getattr(flat, name), getattr(metadata, name).ravel())
                   for name in ("visible", "surface", "content", "surface_valid"))):
        raise ValueError("flattened cell indices or targets do not match the source board order")


class _Identities:
    def __init__(self):
        self.values = {kind: defaultdict(lambda: defaultdict(list)) for kind in ("board", "game_state")}

    def observe(self, metadata):
        for kind, identity in (("board", metadata.board_id), ("game_state", metadata.game_state_id)):
            self.values[kind][identity][metadata.split].append(metadata.sample_id)

    def summary(self):
        result = {}
        for kind, identities in self.values.items():
            duplicates = {split: {} for split in SPLITS}
            overlaps = {}
            for identity, owners in identities.items():
                if len(owners) > 1:
                    overlaps[identity] = dict(owners)
                for split, samples in owners.items():
                    if len(samples) > 1:
                        duplicates[split][identity] = samples
            result[kind] = {
                "unique": len(identities),
                "unique_by_split": {
                    split: sum(split in owners for owners in identities.values()) for split in SPLITS
                },
                "within_split_duplicates": duplicates,
                "cross_split_overlaps": overlaps,
            }
        return result


def _compare_generation_report(root, report, split_stats, complete_annotations):
    result = {"status": "not_checked", "compared_fields": [], "mismatches": [],
              "not_reconstructible": list(_UNRECONSTRUCTIBLE)}
    path = root / "generation_report.json"
    if not path.exists():
        result["status"] = "missing"
        report["warnings"].append(_diagnostic(
            "generation_report", "generation_report.json is absent. A completed dataset may omit this sidecar.",
        ))
        return result
    try:
        recorded = _read_json(path)
        # The returned diagnostics must themselves be valid JSON.
        json.dumps(recorded, allow_nan=False)
    except (OSError, ValueError) as exc:
        result["status"] = "invalid"
        report["errors"].append(_diagnostic("generation_report", exc))
        return result

    def compare(parts, expected):
        field = ".".join(parts)
        result["compared_fields"].append(field)
        value = recorded
        missing = False
        for part in parts:
            if not isinstance(value, dict) or part not in value:
                missing = True
                break
            value = value[part]
        # JSON equality also distinguishes booleans from integer counts.
        if missing or json.dumps(value, sort_keys=True) != json.dumps(expected, sort_keys=True):
            result["mismatches"].append({
                "field": field, "expected": expected, "recorded": None if missing else value, "missing": missing,
            })
            split = parts[1] if parts[0] == "splits" else None
            report["errors"].append(_diagnostic(
                "generation_report", f"{field} differs from stored dataset records", split,
            ))

    compare(("status",), "complete")
    compare(("config_sha256",), report["config_sha256"])
    for split, stats in split_stats.items():
        if split not in complete_annotations:
            continue
        prefix = ("splits", split)
        compare((*prefix, "exported_boards"), stats.visible.boards)
        compare((*prefix, "board_distributions", "accepted"), stats.accepted_distributions())
        compare((*prefix, "cell_counts"), stats.cell_counts())
    full = len(complete_annotations) == len(SPLITS)
    if full:
        boards = sum(stats.visible.boards for stats in split_stats.values())
        compare(("totals", "exported_boards"), boards)
        for kind, plural in (("board", "boards"), ("game_state", "game_states")):
            unique = report["identities"][kind]["unique"]
            compare(("identities", f"unique_{plural}"), unique)
            compare(("identities", f"accepted_duplicate_{plural}"), boards - unique)
        compare(("identities", "cross_split_isolated"), not report["identities"]["board"]["cross_split_overlaps"])
    result["skipped_splits"] = [split for split in SPLITS if split not in complete_annotations]
    result["status"] = "mismatch" if result["mismatches"] else "matched" if full else "partial"
    return result


def _compare_generation_report_v3(root, report, manifest, split_stats, complete_annotations):
    result = {'status': 'invalid', 'compared_fields': [], 'mismatches': [],
              'not_reconstructible': ['individual rejection reasons', 'elapsed generation time']}
    path = root / 'generation_report.json'
    try:
        recorded = _read_json(path)
        json.dumps(recorded, allow_nan=False)
        if type(recorded) is not dict:
            raise ValueError('generation report must be an object')
    except (OSError, ValueError, TypeError) as exc:
        report['errors'].append(_diagnostic('generation_report', exc))
        return result

    def compare(path, expected):
        name = '.'.join(path)
        result['compared_fields'].append(name)
        value = recorded
        for part in path:
            if not isinstance(value, dict) or part not in value:
                value = None
                break
            value = value[part]
        if json.dumps(value, sort_keys=True) != json.dumps(expected, sort_keys=True):
            result['mismatches'].append({'field': name, 'expected': expected, 'recorded': value})
            report['errors'].append(_diagnostic('generation_report', f'{name} differs from stored dataset records'))

    def error(message):
        report['errors'].append(_diagnostic('generation_report', message))
        result['mismatches'].append({'field': 'accounting', 'message': message})

    for key, expected in (('schema_version', 3), ('status', 'complete'),
                          ('dataset_name', manifest['dataset_name']), ('config_sha256', manifest['config_sha256']),
                          ('generator_revision', manifest['provenance']['generator_revision']), ('failure', None)):
        compare((key,), expected)
    totals = {'requested_boards': 0, 'exported_boards': 0, 'attempts': 0, 'rejections': 0}
    for split, stats in split_stats.items():
        entry = recorded.get('splits', {}).get(split) if isinstance(recorded.get('splits'), dict) else None
        if not isinstance(entry, dict):
            error(f'missing {split} accounting')
            continue
        requested = manifest['generation_config'][split]
        exported = stats.visible.boards
        compare(('splits', split, 'requested_boards'), requested)
        if split in complete_annotations:
            for key, value in (('exported_boards', exported),
                               ('attempts', stats.attempts), ('rejections', stats.attempts - exported)):
                compare(('splits', split, key), value)
            compare(('splits', split, 'statistics'), stats.summary(extraction_requested=False))
        for key in totals:
            value = entry.get(key)
            if type(value) is not int or value < 0:
                error(f'invalid {split} {key}')
            else:
                totals[key] += value
        reasons = entry.get('rejection_reasons')
        if (not isinstance(reasons, dict) or any(type(k) is not str or not k or type(v) is not int or v <= 0
                                                   for k, v in reasons.items())
                or sum(reasons.values()) != entry.get('rejections')):
            error(f'invalid {split} rejection accounting')
        if (type(entry.get('attempts')) is int and type(entry.get('rejections')) is int
                and type(entry.get('exported_boards')) is int
                and entry['attempts'] != entry['rejections'] + entry['exported_boards']):
            error(f'inconsistent {split} attempt accounting')
        duration, rate = entry.get('duration_seconds'), entry.get('boards_per_second')
        if (type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0
                or type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0
                or type(entry.get('exported_boards')) is not int or entry['exported_boards'] < 0
                or not math.isclose(rate, entry.get('exported_boards', 0) / duration if duration else 0., rel_tol=1e-9)):
            error(f'invalid {split} timing')
    for key, value in totals.items():
        compare(('totals', key), value)
    duration = recorded.get('totals', {}).get('duration_seconds') if isinstance(recorded.get('totals'), dict) else None
    rate = recorded.get('totals', {}).get('boards_per_second') if isinstance(recorded.get('totals'), dict) else None
    if (type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0
            or type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0
            or not math.isclose(rate, totals['exported_boards'] / duration if duration else 0., rel_tol=1e-9)):
        error('invalid overall timing')
    if len(complete_annotations) == len(SPLITS):
        overall = deepcopy(report['statistics'])
        overall['supervision']['extraction'] = None
        compare(('statistics',), overall)
        boards = totals['exported_boards']
        for kind, plural in (('board', 'boards'), ('game_state', 'game_states')):
            unique = report['identities'][kind]['unique']
            compare(('identities', f'unique_{plural}'), unique)
            compare(('identities', f'accepted_duplicate_{plural}'), boards - unique)
        compare(('identities', 'cross_split_isolated'), not report['identities']['board']['cross_split_overlaps']
                and not report['identities']['game_state']['cross_split_overlaps'])
    result['status'] = 'mismatch' if result['mismatches'] else 'matched' if len(complete_annotations) == len(SPLITS) else 'partial'
    return result


def _validate_samples(root, manifest, config, report, level_index, height, width):
    overall = DatasetStatistics()
    split_stats = {split: DatasetStatistics() for split in SPLITS}
    identities = _Identities()
    complete_annotations = set()
    for split, stats in split_stats.items():
        directory = root / split
        expected = getattr(config, split)
        result = {
            "expected_boards": expected, "discovered_boards": 0, "inventory_valid": False,
            "annotations_validated": 0, "images_validated": 0, "boards_extracted": 0,
        }
        report["splits"][split] = result
        report["checks"]["inventory"] = True
        try:
            sample_ids, issues = _split_inventory(directory, expected)
        except OSError as exc:
            sample_ids, issues = (), [(None, None, exc)]
        result["discovered_boards"] = len(sample_ids)
        result["inventory_valid"] = not issues
        for sample_id, _, issue in issues:
            report["errors"].append(_diagnostic("inventory", issue, split, sample_id))
        missing = {(sample_id, filename) for sample_id, filename, _ in issues}
        for sample_id in sample_ids:
            if (sample_id, "annotation.json") in missing:
                continue
            sample_dir = directory / sample_id
            report["checks"]["annotations"] = True
            try:
                metadata = _load_metadata(sample_dir, sample_id, split, manifest)
            except (OSError, ValueError, OverflowError) as exc:
                report["errors"].append(_diagnostic("annotation", exc, split, sample_id))
                continue
            result["annotations_validated"] += 1
            identities.observe(metadata)
            stats.observe(metadata)
            overall.observe(metadata)
            if level_index < 1 or (sample_id, "image.png") in missing:
                continue
            report["checks"]["images"] = True
            try:
                board = _load_board(sample_dir, metadata)
            except (OSError, ValueError) as exc:
                report["errors"].append(_diagnostic("image", exc, split, sample_id))
                continue
            result["images_validated"] += 1
            if level_index == 2:
                report["checks"]["extraction"] = True
                _extract_one(board, result, report, stats, overall, height, width)
            del board
        if result["annotations_validated"] == expected and directory.is_dir():
            complete_annotations.add(split)
        result["statistics"] = stats.summary(extraction_requested=level_index == 2)
    report["statistics"] = overall.summary(extraction_requested=level_index == 2)
    report["checks"]["identities"] = report["checks"]["annotations"]
    report["identities"] = identities.summary()
    for kind, summary in report["identities"].items():
        for identity, owners in summary["cross_split_overlaps"].items():
            report["errors"].append(_diagnostic(
                "identities", f"{kind} identity {identity} occurs in multiple splits: {owners}",
            ))
    return split_stats, complete_annotations


def _extract_one(board, result, report, stats, overall, height, width):
    metadata = board.metadata
    try:
        extracted = board.extract(output_height=height, output_width=width)
        mask = extracted.extraction.valid
        if mask.shape == (metadata.rows, metadata.columns) and mask.dtype == np.bool_:
            valid = int(np.count_nonzero(mask))
            for accumulator in (stats, overall):
                accumulator.observe_extraction_mask(valid, int(mask.size) - valid)
        _check_extraction(board, extracted, height, width)
    except InvalidBoardExtraction as exc:
        if exc.valid_count + exc.invalid_count == metadata.rows * metadata.columns:
            for accumulator in (stats, overall):
                accumulator.observe_extraction_mask(exc.valid_count, exc.invalid_count)
        report["errors"].append(_diagnostic("extraction", exc, metadata.split, metadata.sample_id))
    except ValueError as exc:
        report["errors"].append(_diagnostic("extraction", exc, metadata.split, metadata.sample_id))
    else:
        result["boards_extracted"] += 1


def validate_dataset(
    root: str | Path, *, level: str = "images", output_height: int = 32, output_width: int = 32,
) -> dict:
    """Return JSON-ready findings from stored files without modifying them.

    Invalid call arguments raise ValueError. Integrity failures populate
    errors and make valid false. The scan continues through discoverable
    expected samples after local failures. Statistics describe validated
    annotations, even when a corresponding PNG fails. A missing sidecar
    and absent classes are warnings. Checks flags mean attempted, and split
    counts show how many files completed each level successfully.
    """
    if level not in _LEVELS:
        raise ValueError("level must be metadata, images or extraction")
    level_index = _LEVELS.index(level)
    if level_index == 2:
        if any(not isinstance(size, Integral) or isinstance(size, (bool, np.bool_)) or size <= 0
               for size in (output_height, output_width)):
            raise ValueError("output_height and output_width must be positive integers")
        output_height, output_width = int(output_height), int(output_width)
    report = {
        "valid": False, "schema_version": None, "config_sha256": None, "level": level,
        "extraction_size": [output_height, output_width] if level_index == 2 else None,
        "checks": dict.fromkeys(
            ("manifest", "inventory", "annotations", "images", "extraction", "identities", "generation_report"), False,
        ),
        "errors": [], "warnings": [], "splits": {}, "statistics": None, "identities": None,
        "generation_report": {"status": "not_checked"},
    }
    report["checks"]["manifest"] = True
    try:
        root, manifest, config = _open_dataset(root)
    except (OSError, ValueError, OverflowError) as exc:
        report["errors"].append(_diagnostic("manifest", exc))
        return report
    report.update(schema_version=manifest["schema_version"], config_sha256=manifest["config_sha256"])
    split_stats, complete_annotations = _validate_samples(
        root, manifest, config, report, level_index, output_height, output_width,
    )
    report["generation_report"] = (_compare_generation_report_v3(root, report, manifest, split_stats, complete_annotations)
                                   if manifest['schema_version'] == 3
                                   else _compare_generation_report(root, report, split_stats, complete_annotations))
    report["checks"]["generation_report"] = report["generation_report"]["status"] != "missing"
    for split, stats in [(None, report["statistics"]),
                         *((name, result["statistics"]) for name, result in report["splits"].items())]:
        absent = stats["supervision"]["visible"]["absent_classes"]
        if stats["boards"] and absent:
            report["warnings"].append(_diagnostic("coverage", f"Absent visible classes: {', '.join(absent)}", split))
    report["valid"] = not report["errors"]
    return report
