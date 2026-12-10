"""Compact recognition and pixel decision summaries for evaluation reports."""

import math


def recognition_counts(records):
    """Return (numerator, denominator) pairs; correctness is required for TPs."""
    positives = [r for r in records if r['positive']]
    complete = [r for r in positives if r['complete']]
    partial = [r for r in positives if not r['complete']]
    negative = [r for r in records if not r['positive']]
    local_tp = sum(bool(r['local_accepted'] and r['local_correct'] is True) for r in positives)
    counts = {
        'Local lattice precision': (local_tp, sum(bool(r['local_accepted']) for r in records)),
        'Local lattice recall': (local_tp, len(positives)),
    }
    if all("global" in r for r in records):
        complete_tp = sum(bool(r["global"]["accepted"] and r["global"]["correct"] is True) for r in complete)
        counts.update({
            "Complete board precision": (complete_tp, sum(bool(r["global"]["accepted"]) for r in records)),
            "Complete board recall": (complete_tp, len(complete)),
            "Partial board false acceptance rate": (sum(bool(r["global"]["accepted"]) for r in partial), len(partial)),
            "Negative false acceptance rate": (sum(bool(r["global"]["accepted"]) for r in negative), len(negative)),
        })
    if not any("local_policy" in r for r in records) and all("local_geometry_correct" in r for r in positives):
        geometry_tp = sum(bool(r["local_accepted"] and r["local_geometry_correct"] is True) for r in positives)
        counts.update({
            "Local geometry precision": (geometry_tp, sum(bool(r["local_accepted"]) for r in records)),
            "Local geometry recall": (geometry_tp, len(positives)),
        })
    return counts


def outcome_matrix(records):
    """Global acceptance wins; otherwise use its input crop's local acceptance.

    These are decisions, irrespective of geometric correctness. The middle
    outcome is a local lattice without global board acceptance; it does not
    assert that the visible board is partial.
    """
    counts = [[0] * 3 for _ in range(3)]
    for r in records:
        row = 2 if not r['positive'] else 0 if r['complete'] else 1
        g = r['global']
        col = 0 if g['accepted'] else 1 if g['local_accepted'] else 2
        counts[row][col] += 1
    return counts


def occupancy_matrix(report):
    c = report['target_metrics']['all']['occupancy_confusion']
    return [[c['tp'], c['fn']], [c['fp'], c['tn']]]


def fraction(pair):
    n, d = pair
    return f'{n / d:.2%} ({n}/{d})' if d else f'Unavailable ({n}/{d})'


def plot_matrices(matrices, row_labels, column_labels, title):
    """Plot ground-truth rows with a fixed, shared percentage scale."""
    import numpy as np
    import matplotlib.pyplot as plt

    if not matrices:
        raise ValueError("at least one matrix is required")
    fig, axes = plt.subplots(1, len(matrices), figsize=(4.5 * len(matrices), 3.5), squeeze=False)
    for ax, (split, counts) in zip(axes[0], matrices.items()):
        values = np.array(counts, dtype=int)
        totals = values.sum(axis=1)
        normalized = np.divide(values * 100., totals[:, None],
                               out=np.full(values.shape, np.nan), where=totals[:, None] != 0)
        ax.imshow(normalized, vmin=0, vmax=100, cmap='Blues')
        for row in range(len(row_labels)):
            for col in range(len(column_labels)):
                text = 'Unavailable\n(0)' if not totals[row] else f'{normalized[row, col]:.2f}%\n({values[row, col]:,})'
                ax.text(col, row, text, ha='center', va='center', fontsize=8,
                        color='white' if totals[row] and normalized[row, col] > 55 else 'black')
        ax.set(title=split, xlabel='Prediction', ylabel='Ground truth')
        ax.set_xticks(range(len(column_labels)), column_labels, rotation=25, ha='right')
        ax.set_yticks(range(len(row_labels)), row_labels)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def grouped_recognition(records, metadata, key):
    """Group saved decisions with each metric's own eligible denominator."""
    groups = {}
    for record in records:
        value = key(metadata[record["sample_id"]])
        label = str(value) if value is not None else "Unavailable"
        groups.setdefault(label, []).append(record)
    return {label: {"samples": len(group), "counts": recognition_counts(group)}
            for label, group in sorted(groups.items())}


def target_prediction_summary(report, group="all"):
    """Present saved supervised metrics; phase displacement is not lattice error."""
    metrics = (report.get("target_metrics") or {}).get(group) or {}
    keys = (
        "loss", "phase_loss", "occupancy_loss", "boundary_loss",
        "phase_mae_radians_x", "phase_mae_radians_y", "precision", "recall", "iou",
        "boundary_precision", "boundary_recall", "boundary_iou", "boundary_f1",
        "phase_quality", "fitness",
    )
    result = {key: metrics.get(key) for key in keys}
    result['occupancy_objective'] = metrics.get('occupancy_objective')
    result['occupancy_balanced_bce'] = metrics.get('occupancy_balanced_bce')
    regions = metrics.get('occupancy_regions') or {}
    result['occupancy_regions'] = {
        region: {key: (regions.get(region) or {}).get(key)
                 for key in ('pixels', 'precision', 'recall', 'iou', 'bce_mean')}
        for region in ('critical', 'noncritical', 'whole')
    }
    for axis in ("x", "y"):
        angle = result[f"phase_mae_radians_{axis}"]
        result[f"phase_displacement_percent_pitch_{axis}"] = (
            100 * angle / (2 * math.pi) if angle is not None else None
        )
    confusion = metrics.get("occupancy_confusion")
    result["occupancy_confusion"] = (
        [[confusion["tp"], confusion["fn"]], [confusion["fp"], confusion["tn"]]]
        if isinstance(confusion, dict) and all(confusion.get(k) is not None for k in ("tp", "fp", "fn", "tn"))
        else None
    )
    sides = metrics.get("boundary_sides") or {}
    result["boundary_sides"] = {
        side: {metric: (sides.get(side) or {}).get(metric) for metric in ("precision", "recall")}
        for side in ("left", "right", "top", "bottom")
    }
    return result


def _count_rate(numerator, denominator):
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def dimension_recovery(records):
    """Exact global dimensions, conditional on geometry and over all complete crops."""
    complete = [r for r in records if r["positive"] and r.get("complete") is True]
    if any("global" not in r for r in records) or any("correct" not in r["global"] for r in complete):
        return {
            "eligible_complete": len(complete),
            "recovered_geometry": None,
            "rows": None,
            "columns": None,
            "joint": None,
        }
    recovered = [r for r in complete if r["global"].get("correct") is not None]
    result = {"eligible_complete": len(complete), "recovered_geometry": len(recovered)}
    for name, keys in (("rows", ("rows_correct",)), ("columns", ("columns_correct",)),
                       ("joint", ("rows_correct", "columns_correct"))):
        if any(any(type(r["global"].get(key)) is not bool for key in keys) for r in recovered):
            result[name] = None
            continue
        correct = [r for r in recovered if all(r["global"][key] for key in keys)]
        result[name] = {
            "conditional_on_recovered": _count_rate(len(correct), len(recovered)),
            "all_complete": _count_rate(len(correct), len(complete)),
            "accepted_all_complete": _count_rate(sum(bool(r["global"]["accepted"]) for r in correct), len(complete)),
        }
    return result


def equivalent_boundary_summary(records):
    """Summarize saved equivalent-line localization before and after acceptance."""
    positives = [r for r in records if r["positive"]]
    sides = ("left", "right", "top", "bottom")
    if any("local_policy" in r for r in records) or any(not isinstance(r.get("equivalent_boundaries"), dict)
           or not isinstance(r["equivalent_boundaries"].get("sides"), dict)
           or any(side not in r["equivalent_boundaries"]["sides"] for side in sides)
           for r in positives):
        return None
    def summarize(direction, accepted):
        items = [(r, r["equivalent_boundaries"]["sides"][side]) for r in positives for side in direction]
        available = [s for r, s in items if s["predicted"] is not None and (not accepted or r["local_accepted"])]
        correct = sum(s["correct"] is True for s in available)
        errors = [s["error_px"] for s in available]
        relative = [s["error_cells"] for s in available]
        selected = [s for s in available if s["line_correct"]]
        return {
            "precision": _count_rate(correct, len(available)),
            "recall": _count_rate(correct, len(items)),
            "line_selection": _count_rate(len(selected), len(available)),
            "mean_error_px": sum(errors) / len(errors) if errors else None,
            "mean_error_cells": sum(relative) / len(relative) if relative else None,
            "mean_error_selected_line_px": sum(s["error_px"] for s in selected) / len(selected) if selected else None,
        }
    return {
        "hypothesis": summarize(sides, False),
        "accepted": summarize(sides, True),
        "by_side": {side: {"hypothesis": summarize((side,), False), "accepted": summarize((side,), True)}
                    for side in sides},
    }


def recognition_summary(records, *, include_details=True):
    """Keep hypothesis correctness and validation decisions separate."""
    positives = [r for r in records if r["positive"]]
    complete = [r for r in positives if r.get("complete") is True]
    result = {
        "samples": len(records),
        "positives": len(positives),
        "complete": len(complete),
        "counts": recognition_counts(records),
    }
    if include_details:
        result["dimensions"] = dimension_recovery(records)
        result["equivalent_boundaries"] = equivalent_boundary_summary(records)
    negatives = [r for r in records if not r["positive"]]
    result["negative_local_false_acceptance"] = _count_rate(
        sum(bool(r["local_accepted"]) for r in negatives), len(negatives),
    )
    for name, group, key, accepted in (
        ("local_lattice", positives, "local_correct", lambda r: r["local_accepted"]),
        ("local_geometry", positives, "local_geometry_correct", lambda r: r["local_accepted"]),
        ("complete_board", complete, "global", lambda r: r["global"]["accepted"]),
    ):
        if name == "complete_board":
            if any("global" not in r for r in records):
                result[name] = None
                continue
            values = [r["global"].get("correct") for r in group]
            available = all("correct" in r["global"] for r in group)
        else:
            values = [r.get(key) for r in group]
            available = all(key in r for r in group) and not (name == "local_geometry" and any("local_policy" in r for r in records))
        if not available:
            result[name] = None
            continue
        result[name] = {
            "hypothesis_available": _count_rate(sum(value is not None for value in values), len(group)),
            "correct_hypothesis": _count_rate(sum(value is True for value in values), len(group)),
            "accepted": _count_rate(sum(bool(accepted(r)) for r in group), len(group)),
            "correct_accepted": _count_rate(sum(value is True and bool(accepted(r)) for r, value in zip(group, values)), len(group)),
            "correct_rejected": sum(value is True and not accepted(r) for r, value in zip(group, values)),
            "incorrect_hypothesis": sum(value is False for value in values),
            "unavailable_hypothesis": sum(value is None for value in values),
        }
    for key in ("pitch_error_x", "pitch_error_y", "alignment_error_x", "alignment_error_y"):
        values = [r[key] for r in positives if r.get(key) is not None]
        result[f"mean_{key}"] = sum(values) / len(values) if values else None
    return result


def performance_summary(performance):
    """Format recorded host intervals without changing their recorded scope."""
    if performance is None:
        return None
    seconds, count = performance["seconds"], performance["samples"]
    return {
        "semantics": performance.get("semantics"),
        "seconds": seconds,
        "samples": count,
        "samples_per_second": performance.get("samples_per_second"),
        "operations": {
            name: {
                "seconds": value,
                "percent": 100 * value / seconds if seconds else None,
                "seconds_per_sample": value / count if count else None,
            }
            for name, value in performance["durations"].items()
        },
    }


def pitch_intervals(dataset_config):
    """Read configured bands without importing dataset generation dependencies."""
    entries = dataset_config.get("sampling", {}).get("observation", {}).get("pitch_distribution")
    if entries is None:
        return None
    try:
        intervals = sorted((float(band[0]), float(band[1])) for band, _ in entries if len(band) == 2)
        if (len(intervals) != len(entries) or any(not math.isfinite(a) or not math.isfinite(b) or a <= 0 or a >= b
                                                  for a, b in intervals)
                or any(a[1] > b[0] for a, b in zip(intervals, intervals[1:]))):
            raise ValueError("invalid pitch intervals")
    except (TypeError, ValueError, IndexError) as error:
        raise ValueError("invalid pitch intervals") from error
    return intervals


def interval_label(value, intervals):
    """Use [low, high) intervals, with the last upper endpoint inclusive.

    Values within 1e-7 absolute or 1e-9 relative of an endpoint are snapped
    to it; other values outside configured intervals remain visible.
    """
    if value is None or intervals is None:
        return "Unavailable"
    if type(value) not in (int, float) or not math.isfinite(value):
        return "Invalid"
    for endpoint in sorted({edge for interval in intervals for edge in interval}):
        if math.isclose(value, endpoint, rel_tol=1e-9, abs_tol=1e-7):
            value = endpoint
            break
    for index, (low, high) in enumerate(intervals):
        if low <= value < high or (index == len(intervals) - 1 and value == high):
            return f"[{low:g}, {high:g}{']' if index == len(intervals) - 1 else ')'}"
    return "Out of range"


def realized_crop_category(metadata, *, positive=None):
    """Classify observed truncation independently of the sampling objective."""
    category = metadata.get("category")
    objective = metadata.get("objective")
    if positive is False or objective in ("negative", "hard_negative"):
        return objective or category
    if category in ("complete", "side", "corner", "negative", "hard_negative", "other partial"):
        return category
    sides = (metadata.get("preprocessing") or {}).get("truncated_sides")
    if not isinstance(sides, dict) or set(sides) != {"left", "right", "top", "bottom"}:
        return None
    if any(type(value) is not bool for value in sides.values()):
        return "Invalid"
    count = sum(sides.values())
    if count == 0:
        return "complete"
    if count == 4:
        return "interior"
    if count == 3:
        return "side"
    if count == 2 and sides["left"] != sides["right"] and sides["top"] != sides["bottom"]:
        return "corner"
    return "other partial"


def _resampling(metadata):
    preprocessing = metadata.get("preprocessing") or {}
    scales = preprocessing.get("actual_scale")
    if scales is None:
        transform = metadata.get("transform") or {}
        scales = (transform.get("scale_x"), transform.get("scale_y"))
    if not isinstance(scales, (list, tuple)) or len(scales) != 2 or any(value is None for value in scales):
        return None
    if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in scales):
        return "Invalid"
    low, high = min(scales), max(scales)
    return ("mixed" if low < 1 < high else "upsampled" if high > 1
            else "downsampled" if low < 1 else "unchanged")


def grouped_evaluation(records, metadata, dataset_config):
    """Group evaluated records by saved intent and observed properties.

    Pitch uses configured horizontal positive pitch bands. Coverage is in
    fractions [0,.5), [.5,.75), [.75,.9), [.9,1]; visible periods use the
    smaller axis and [0,2), [2,4), [4,8), [8,infinity).
    """
    bands = pitch_intervals(dataset_config)
    coverage_bands = [(0, .5), (.5, .75), (.75, .9), (.9, 1)]
    period_bands = [(0, 2), (2, 4), (4, 8), (8, float("inf"))]

    def groups_for(record, item):
        preprocessing = item.get("preprocessing") or {}
        source = item.get("source") or {}
        native = source.get("native_board") or {}
        sampling = source.get("sampling") or {}
        games = sampling.get("games") or []
        appearance = (games[0].get("appearance") or {}) if games and isinstance(games[0], dict) else {}
        periods = preprocessing.get("visible_periods")
        if not record["positive"]:
            pitch = "Not applicable (negative)"
            visible = "Not applicable (negative)"
        else:
            pitch = interval_label(item.get("effective_pitch_x"), bands)
            if periods is None:
                visible = "Unavailable"
            elif (not isinstance(periods, (tuple, list)) or len(periods) != 2
                  or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in periods)):
                visible = "Invalid"
            else:
                visible = interval_label(min(periods), period_bands)
        return {
            "Sampling objective": item.get("objective"),
            "Realized crop category": (realized_crop_category(item, positive=record["positive"])
                                       or (record.get("category") if not record["positive"] else None)),
            "Positive horizontal pitch interval (px)": pitch,
            "Source mode": item.get("scene_mode") or source.get("scene_mode"),
            "Resampling direction": _resampling(item),
            "Known-pixel coverage": interval_label(item.get("known_pixel_fraction"), coverage_bands),
            "Visible periods (minimum axis)": visible,
            "Anchor direction": ("Not applicable (negative)" if not record["positive"]
                                 else preprocessing.get("anchor_side") or ("None" if "anchor_side" in preprocessing else None)),
            "Board style": native.get("style"),
            "Appearance mode": appearance.get("appearance_mode"),
            "Interpolation method": preprocessing.get("interpolation"),
        }

    grouped = {}
    for record in records:
        item = metadata.get(record["sample_id"], {})
        for dimension, label in groups_for(record, item).items():
            label = str(label) if label is not None else "Unavailable"
            grouped.setdefault(dimension, {}).setdefault(label, []).append(record)
    def group_summary(group):
        summary = recognition_summary(group, include_details=False)
        return {key: summary[key] for key in (
            "samples", "positives", "complete", "counts", "local_lattice", "local_geometry",
            "complete_board", "negative_local_false_acceptance",
        )}
    pitch_title = "Positive horizontal pitch interval (px)"
    ordered_pitch = [interval_label(low, bands) for low, _ in bands] if bands is not None else []
    def ordered_groups(dimension, groups):
        if dimension != pitch_title:
            return sorted(groups.items())
        labels = [label for label in ordered_pitch if label in groups]
        labels.extend(sorted(label for label in groups if label not in labels))
        return [(label, groups[label]) for label in labels]
    return {dimension: {label: group_summary(group) for label, group in ordered_groups(dimension, groups)}
            for dimension, groups in grouped.items()}


def physical_boundary_summary(records):
    """Summarize observable physical sides without assigning missing errors."""
    names = ("left", "right", "top", "bottom")
    available = [r["global"]["physical_boundaries"] for r in records
                 if isinstance(r.get("global", {}).get("physical_boundaries"), dict)]
    if not available:
        return None

    def summarize(sides):
        eligible = [s for s in sides if s.get("eligible") is True]
        recovered = [s for s in eligible if s.get("position") is not None]
        confirmed = [s for s in eligible if s.get("confirmed") is True and s.get("position") is not None]
        def mean(items, key):
            values = [s[key] for s in items if s.get(key) is not None]
            return {"count": len(values), "mean": sum(values) / len(values) if values else None}
        return {
            "eligible": len(eligible),
            "recovered": len(recovered),
            "confirmed": len(confirmed),
            "recovery_rate": _count_rate(len(recovered), len(eligible)),
            "confirmation_rate": _count_rate(len(confirmed), len(eligible)),
            "error_px": mean(recovered, "error_px"),
            "error_cells": mean(recovered, "error_cells"),
            "confirmed_error_px": mean(confirmed, "error_px"),
            "confirmed_error_cells": mean(confirmed, "error_cells"),
            "confirmed_unobservable": sum(s.get("confirmed") is True for s in sides if s.get("eligible") is False),
        }
    by_side = {name: summarize([item[name] for item in available if name in item]) for name in names}
    return {
        "aggregate": summarize([item[name] for item in available for name in names if name in item]),
        "by_side": by_side,
    }
