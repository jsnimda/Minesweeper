"""Independent checkpoint evaluation; geometry thresholds are diagnostic."""
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np

from ..representation import CHANNEL_COUNT
import torch

from ..dataset.loader import PhaseDataset
from ..dataset.targets import PhaseGeometry
from ..dataset.equivalent_boundaries import equivalent_boundaries
from ..recognition.decoder import DecodeResult, decode_phase
from ..recognition.boundary_snap import (
    extract_boundary_peak, extract_projected_boundary_peak, snap_boundary,
)
from ..recognition.boundary_projection import project_boundary_batch, boundary_projections_to_cpu
from ..recognition.phase_evidence import project_phase_batch, phase_projections_to_cpu
from ..recognition.global_phase import PhaseObservation, estimate_local_phase_lattice
from ..training.metrics import TargetMetrics
from ..training.train import checkpoint_occupancy_objective
from ..models.unet import phase_predictions
from ..models.factory import load_checkpoint_model
from ..recognition.validation import validate_phase
from ..recognition.global_geometry import GlobalSettings, recognize_global
from ..recognition.tiles import TileObservation
from ..training.device import select_device

REPORT_VERSION = 3  # Historical single-crop and dense local reports.
COMPACT_REPORT_VERSION = 4
LOCAL_POLICY = "compact_lattice_and_physical_sides"
LOCAL_ALIGNMENT = "nearest_predicted_edge_at_visible_target_anchor"
BOUNDARY_TOLERANCE_PX = 1.5
SIDES = ('left', 'top', 'right', 'bottom')


def boundary_record(metadata, hypothesis):
    """Compare local extent lines in sample coordinates, without clipping.

    The nearest ground-truth lattice line (half-pitch ties go upward) defines
    line selection; localization is measured to the nearest allowed side target.
    """
    g = PhaseGeometry(**metadata['geometry'])
    size = metadata.get('final_size')
    known = metadata.get('known_box')
    if known is None:
        if size is None:
            raise ValueError('sample requires known_box or final_size')
        known = (0, 0, *size)
    targets = equivalent_boundaries(g, metadata['board_dimensions'], known)
    predicted = ((hypothesis.x.origin, hypothesis.y.origin, hypothesis.x.end, hypothesis.y.end)
                 if hypothesis else (None,) * 4)
    origins = (g.origin_x, g.origin_y, g.origin_x, g.origin_y)
    pitches = (g.pitch_x, g.pitch_y, g.pitch_x, g.pitch_y)
    sides = {}
    for name, value, origin, pitch in zip(SIDES, predicted, origins, pitches):
        choices = getattr(targets, name)
        matched = min(choices, key=lambda target: abs(value - target)) if value is not None else None
        error = abs(value - matched) if value is not None else None
        line = (math.floor((value - origin) / pitch + .5) ==
                round((matched - origin) / pitch)) if value is not None else None
        sides[name] = {'targets': list(choices), 'predicted': value, 'matched': matched,
                       'line_correct': line, 'error_px': error,
                       'error_cells': error / pitch if error is not None else None,
                       'correct': bool(line and error <= BOUNDARY_TOLERANCE_PX) if value is not None else None}
    # Individual midpoint choices can form a zero-area box. Check all valid
    # alternatives, rather than choosing a canonical box or combining sides.
    valid_box = any(all(pred is not None and
                        math.floor((pred-origin)/pitch + .5) == round((target-origin)/pitch) and
                        abs(pred-target) <= BOUNDARY_TOLERANCE_PX
                        for pred, target, origin, pitch in zip(predicted, box, origins, pitches))
                    for box in targets.valid_boxes())
    return {'sides': sides, 'valid_box_correct': valid_box}


def geometry_record(metadata, result, validation):
    positive = metadata.get('geometry') is not None
    accepted = bool(validation and validation.accepted)
    record = {'sample_id': metadata['sample_id'], 'positive': positive, 'complete': metadata.get('complete'),
              'category': metadata.get('category', 'unknown'), 'pitch_bin': metadata.get('actual_pitch_bin_x'),
              'decoder_status': result.status, 'decoder_reasons': list(result.reasons),
              'accepted': accepted, 'local_accepted': bool(validation and validation.local_accepted),
              'local_reasons': list(validation.local_reasons) if validation else ['no hypothesis'],
              'local_correct': None, 'local_geometry_correct': None,
              'accepted_local_geometry_correct': False,
              'validation_reasons': list(validation.reasons) if validation else ['no hypothesis'], 'correct': None}
    if positive:
        record['equivalent_boundaries'] = boundary_record(metadata, result.hypotheses[0] if result.hypotheses else None)
    if not positive or not result.hypotheses:
        return record
    h, g = result.hypotheses[0], metadata['geometry']
    dx, dy = abs(h.x.pitch-g['pitch_x']), abs(h.y.pitch-g['pitch_y'])
    def alignment(origin, expected, pitch):
        return abs((origin-expected + pitch/2) % pitch - pitch/2)
    ax, ay = alignment(h.x.origin, g['origin_x'], g['pitch_x']), alignment(h.y.origin, g['origin_y'], g['pitch_y'])
    record.update(pitch_error_x=dx, pitch_error_y=dy, alignment_error_x=ax, alignment_error_y=ay)
    record['local_correct'] = bool(max(dx/g['pitch_x'], dy/g['pitch_y'], ax/g['pitch_x'], ay/g['pitch_y']) <= .10)
    if 'equivalent_boundaries' in record:
        record['local_geometry_correct'] = bool(record['local_correct'] and record['equivalent_boundaries']['valid_box_correct'])
        record['accepted_local_geometry_correct'] = bool(record['local_accepted'] and record['local_geometry_correct'])
    # Extents are assessable only for complete samples. Partial crops may not
    # expose physical endpoints or total dimensions.
    if metadata.get('complete'):
        rows, columns = metadata['board_dimensions']
        box = g['visible_box']
        boundaries = [h.x.visible_start, h.y.visible_start, h.x.visible_end, h.y.visible_end]
        errors = [abs(a-b) if a is not None else None for a,b in zip(boundaries, box)]
        record.update(rows_correct=h.rows == rows, columns_correct=h.columns == columns, boundary_errors=errors)
        record['correct'] = bool(h.rows == rows and h.columns == columns and max(dx/g['pitch_x'], dy/g['pitch_y'], ax/g['pitch_x'], ay/g['pitch_y']) <= .10 and all(e is not None and e <= 1.5 for e in errors))
    else:
        record['correct'] = record['local_correct']
    return record


def summarize(records):
    n = len(records); positives = [r for r in records if r['positive']]; negatives = [r for r in records if not r['positive']]
    accepted = [r for r in positives if r['accepted']]
    def rate(a, b): return a / b if b else None
    def mean(key):
        vals = [r[key] for r in positives if key in r]
        return sum(vals)/len(vals) if vals else None
    complete = [r for r in positives if 'rows_correct' in r]
    boundary = [e for r in complete for e in r['boundary_errors'] if e is not None]
    categories = {}
    for category in ('complete', 'interior', 'side', 'corner', 'negative', 'hard_negative', 'unknown'):
        group = [r for r in records if r.get('category', 'unknown') == category]
        categories[category] = {'samples': len(group),
            'valid_local': sum(r.get('local_accepted', False) for r in group),
            'correct_local': sum(r.get('local_correct') is True for r in group),
            'incorrect_local': sum(r.get('local_correct') is False for r in group),
            'missing_local': sum(r.get('local_correct') is None for r in group),
            'correct_local_rejected': sum(r.get('local_correct') is True and not r.get('local_accepted', False) for r in group),
            'valid_complete': sum(r['accepted'] for r in group),
            'incorrect_accepted_complete': sum(bool(r['accepted'] and r.get('complete') and r['correct'] is False) for r in group),
            'correct_complete_rejected': sum(bool(r.get('complete') and r['correct'] is True and not r['accepted']) for r in group),
            'negative_false_acceptance': sum(r['accepted'] for r in group if not r['positive'])}
    return {'samples': n, 'positives': len(positives), 'negatives': len(negatives), 'by_category': categories,
            'local_geometry_recovery': summarize_local_geometry(records),
            'decoder_success_rate': rate(sum(r['decoder_status'] == 'fitted' for r in records), n),
            'acceptance_rate': rate(sum(r['accepted'] for r in records), n),
            'correct_among_accepted_positive': rate(sum(r['correct'] is True for r in accepted), len(accepted)),
            'correct_recovery_positive': rate(sum(r['accepted'] and r['correct'] is True for r in positives), len(positives)),
            'incorrect_accepted_positive_rate': rate(sum(r['accepted'] and r['correct'] is False for r in positives), len(positives)),
            'false_rejection_positive_rate': rate(sum(not r['accepted'] for r in positives), len(positives)),
            'false_acceptance_negative_rate': rate(sum(r['accepted'] for r in negatives), len(negatives)),
            'mean_pitch_error_x_px': mean('pitch_error_x'), 'mean_pitch_error_y_px': mean('pitch_error_y'),
            'mean_alignment_error_x_px': mean('alignment_error_x'), 'mean_alignment_error_y_px': mean('alignment_error_y'),
            'complete_with_hypothesis': len(complete),
            'row_accuracy_complete': rate(sum(r['rows_correct'] for r in complete), len(complete)),
            'column_accuracy_complete': rate(sum(r['columns_correct'] for r in complete), len(complete)),
            'mean_boundary_error_px': rate(sum(boundary), len(boundary)), 'boundary_count': len(boundary),
            'decoder_reasons': dict(Counter(reason for r in records for reason in r['decoder_reasons'])),
            'validation_reasons': dict(Counter(reason for r in records for reason in r['validation_reasons']))}


def summarize_local_geometry(records):
    """Correctness-aware sample and positive-side counts, before and after validation."""
    positives = [r for r in records if r['positive']]
    if any('equivalent_boundaries' not in r or 'local_geometry_correct' not in r for r in positives):
        raise ValueError('local geometry metrics require equivalent-boundary records')
    def rate(n, d): return n / d if d else None
    def sample_counts(key):
        correct_hypotheses = sum(r.get(key) is True for r in positives)
        tp = sum(r.get('local_accepted', False) and r.get(key) is True for r in positives)
        fp = sum(r.get('local_accepted', False) and (not r['positive'] or r.get(key) is not True) for r in records)
        fn = len(positives) - tp
        return {'correct_hypotheses': correct_hypotheses, 'correct_accepted': tp,
                'tp': tp, 'fp': fp, 'fn': fn,
                'tn': sum(not r.get('local_accepted', False) for r in records if not r['positive']),
                'precision': rate(tp, tp + fp), 'recall': rate(tp, tp + fn)}
    def boundaries(group, accepted, direction=None):
        items = [(r, r['equivalent_boundaries']['sides'][side]) for r in group
                 for side in ((direction,) if direction else SIDES)]
        available = [(r, s) for r, s in items if s['predicted'] is not None and (not accepted or r['local_accepted'])]
        tp = sum(s['correct'] is True for _, s in available)
        incorrect = len(available) - tp
        missing = len(items) - len(available)
        errors = [s['error_px'] for _, s in available]
        relative = [s['error_cells'] for _, s in available]
        selected = [s for _, s in available if s['line_correct']]
        return {'expected': len(items), 'correct': tp, 'incorrect': incorrect, 'missing_or_rejected': missing,
                'precision': rate(tp, tp + incorrect), 'recall': rate(tp, len(items)),
                'line_selection_rate': rate(len(selected), len(available)),
                'mean_error_px': rate(sum(errors), len(errors)),
                'mean_error_cells': rate(sum(relative), len(relative)),
                'mean_error_selected_line_px': rate(sum(s['error_px'] for s in selected), len(selected)),
                'available': len(available)}
    with_targets = [r for r in positives if 'equivalent_boundaries' in r]
    def breakdown(group):
        return {'lattice': sample_counts_for(group, 'local_correct'),
                'geometry': sample_counts_for(group, 'local_geometry_correct'),
                'hypothesis_boundaries': boundaries(group, False),
                'accepted_boundaries': boundaries(group, True)}
    def sample_counts_for(group, key):
        # Category and pitch breakdowns contain positive samples only.
        tp = sum(r.get('local_accepted', False) and r.get(key) is True for r in group if r['positive'])
        fp = sum(r.get('local_accepted', False) and (not r['positive'] or r.get(key) is not True) for r in group)
        pos = sum(r['positive'] for r in group)
        return {'correct_hypotheses': sum(r.get(key) is True for r in group if r['positive']),
                'correct_accepted': tp, 'precision': rate(tp, tp + fp), 'recall': rate(tp, pos)}
    return {'lattice': sample_counts('local_correct'), 'geometry': sample_counts('local_geometry_correct'),
            'hypothesis_boundaries': boundaries(with_targets, False),
            'accepted_boundaries': boundaries(with_targets, True),
            'by_direction': {side: {'hypothesis': boundaries(with_targets, False, side),
                                     'accepted': boundaries(with_targets, True, side)} for side in SIDES},
            'by_category': {category: breakdown([r for r in with_targets if r['category'] == category])
                            for category in ('complete', 'interior', 'side', 'corner')},
            'by_pitch_bin': {str(pitch): breakdown([r for r in with_targets if r.get('pitch_bin') == pitch])
                             for pitch in sorted({r['pitch_bin'] for r in with_targets if r.get('pitch_bin') is not None})},
            'negative_by_category': {category: {'samples': len(group),
                'accepted': sum(r['local_accepted'] for r in group),
                'false_acceptance_rate': rate(sum(r['local_accepted'] for r in group), len(group))}
                for category in ('negative', 'hard_negative')
                for group in [[r for r in records if not r['positive'] and r['category'] == category]]}}


def known_region(metadata, fields):
    """Return the pixel-center-selected known crop and its image-space box."""
    if np.ndim(fields) != 3 or fields.shape[0] != CHANNEL_COUNT:
        raise ValueError("expected nine-channel predictions")
    height, width = fields.shape[1:]
    box = metadata.get('known_box', (0, 0, width, height))
    x0, y0, x1, y1 = (math.ceil(float(v) - .5) for v in box)
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    return fields[:, y0:y1, x0:x1], (x0, y0, x1, y1)


def local_recognition(metadata, fields):
    """Validate in crop coordinates, then return hypotheses in image coordinates.

    Signal and occupancy profile arrays remain indexed within the known crop.
    """
    values, (x0, y0, _, _) = known_region(metadata, fields)
    if min(values.shape[1:]) < 2:
        return DecodeResult('insufficient_evidence', (), reasons=('known region too small',)), None
    decoded = decode_phase(values)
    h = decoded.hypotheses[0] if decoded.hypotheses else None
    local = validate_phase(values, h, decoder_status=decoded.status) if h else None
    if not (x0 or y0):
        return decoded, local

    def candidate(value, offset):
        return replace(value, origin_mod_pitch=(value.origin_mod_pitch + offset) % value.pitch)

    def extent(value, offset):
        return replace(value, origin=value.origin + offset,
                       visible_start=None if value.visible_start is None else value.visible_start + offset,
                       visible_end=None if value.visible_end is None else value.visible_end + offset)

    hypotheses = tuple(replace(h, x=extent(h.x, x0), y=extent(h.y, y0),
                               x_evidence=candidate(h.x_evidence, x0),
                               y_evidence=candidate(h.y_evidence, y0)) for h in decoded.hypotheses)
    candidates = {axis: tuple(candidate(c, offset) for c in decoded.frequency_candidates.get(axis, ()))
                  for axis, offset in (('x', x0), ('y', y0)) if axis in decoded.frequency_candidates}
    return replace(decoded, hypotheses=hypotheses, frequency_candidates=candidates), local


def physical_boundary_record(metadata, sides):
    """Compare physical sides only where target generation observes them."""
    geometry = metadata.get("geometry")
    if geometry is None:
        return {side: {"eligible": False, "observable": False, "target": None,
                       "position": (sides.get(side) or {}).get("physical_position"),
                       "confirmed": bool((sides.get(side) or {}).get("confirmed")),
                       "error_px": None, "error_cells": None} for side in SIDES}
    left, top, right, bottom = geometry["visible_box"]
    x0, y0, x1, y1 = metadata["known_box"]
    result = {}
    for name, coordinate, low, high, along_low, along_high, known_low, known_high, pitch in (
        ("left", left, x0, x1, top, bottom, y0, y1, geometry["pitch_x"]),
        ("top", top, y0, y1, left, right, x0, x1, geometry["pitch_y"]),
        ("right", right, x0, x1, top, bottom, y0, y1, geometry["pitch_x"]),
        ("bottom", bottom, y0, y1, left, right, x0, x1, geometry["pitch_y"]),
    ):
        # Match target generation's inclusive tangential center selection and
        # half-open known box. No side is observable without a sampled center.
        first = max(math.ceil(along_low - .5), math.ceil(known_low - .5))
        last = min(math.floor(along_high - .5), math.ceil(known_high - .5) - 1)
        eligible = bool(low <= coordinate < high and first <= last)
        side = sides.get(name) or {}
        position = side.get("physical_position")
        error = abs(float(position) - coordinate) if eligible and position is not None else None
        result[name] = {
            "eligible": eligible,
            "observable": eligible,
            "target": float(coordinate) if eligible else None,
            "position": float(position) if position is not None else None,
            "confirmed": bool(side.get("confirmed")),
            "error_px": error,
            "error_cells": error / pitch if error is not None else None,
        }
    return result



LOCAL_BOUNDARY_MARGIN = 0.15


def local_boundary_record(metadata, fields, hypothesis):
    """Measure predicted physical sides without reconstructing a rectangle.

    The known crop only masks predictions; target visibility and the central
    subset are determined independently from annotations. Snap using the
    predicted lattice, then express its edge in the ground-truth index system.
    """
    values, box = known_region(metadata, fields)
    x0, y0, _, _ = box
    peaks = {}
    for side, channel, offset in (("left", 5, x0), ("right", 6, x0), ("top", 7, y0), ("bottom", 8, y0)):
        peak = extract_boundary_peak(values[channel], side) if min(values.shape[1:]) > 0 else None
        peaks[side] = replace(peak, physical_position=peak.physical_position + offset) if peak is not None else None
    lattice = ({axis: (getattr(hypothesis, axis).origin, getattr(hypothesis, axis).pitch)
                for axis in ("x", "y")} if hypothesis is not None else None)
    return _score_local_boundaries(metadata, box, fields.shape[1:], peaks, lattice)


def _score_local_boundaries(metadata, box, shape, peaks, lattice):
    targets = physical_boundary_record({**metadata, "known_box": box}, {})
    geometry = metadata.get("geometry")
    height, width = shape
    sides = {}
    for side, axis, length in (
        ("left", "x", width),
        ("right", "x", width),
        ("top", "y", height),
        ("bottom", "y", height),
    ):
        target = targets[side]["target"]
        eligible = targets[side]["eligible"]
        peak = peaks[side]
        position = peak.physical_position if peak is not None else None
        extent = lattice[axis] if lattice is not None else None
        snapped = snap_boundary(position, origin=extent[0], pitch=extent[1]) if position is not None and extent is not None else None
        central = bool(eligible and LOCAL_BOUNDARY_MARGIN <= target / length <= 1 - LOCAL_BOUNDARY_MARGIN)
        expected_index = predicted_index = integer_error = physical_error = physical_error_cells = None
        if eligible:
            pitch = geometry[f"pitch_{axis}"]
            origin = geometry[f"origin_{axis}"]
            rows, columns = metadata["board_dimensions"]
            expected_index = {"left": 0, "top": 0, "right": columns, "bottom": rows}[side]
            if position is not None:
                physical_error = abs(position - target)
                physical_error_cells = physical_error / pitch
            if snapped is not None:
                predicted_index = snap_boundary(snapped.lattice_coordinate, origin=origin, pitch=pitch).lattice_index
                integer_error = abs(predicted_index - expected_index)
        sides[side] = {
            "eligible": eligible,
            "central": central,
            "target": target,
            "position": position,
            "snapped_coordinate": snapped.lattice_coordinate if snapped is not None else None,
            "expected_index": expected_index,
            "predicted_index": predicted_index,
            "integer_error": integer_error,
            "exact": integer_error == 0 if integer_error is not None else None,
            "error_px": physical_error,
            "error_cells": physical_error_cells,
            "supporting_pixels": peak.supporting_pixels if peak is not None else 0,
        }
    return sides


def compact_local_record(metadata, fields, known_mask):
    """Score one observation using the production compact phase and side evidence.

    Fields are activated (1, 9, H, W) on the inference device. The CPU mask is
    the same known-pixel mask used by target metrics. Neither annotations nor
    target visibility participate in fitting or selecting peaks.
    """
    height, width = fields.shape[2:]
    mask = known_mask.numpy()
    device_mask = known_mask.unsqueeze(0).to(fields.device)
    (phase,) = phase_projections_to_cpu(*project_phase_batch(fields, device_mask))
    (projections,) = boundary_projections_to_cpu(*project_boundary_batch(fields, device_mask))
    lattice = estimate_local_phase_lattice(PhaseObservation(phase, (0., 0.), (1., 1.)))
    peaks = {
        side: extract_projected_boundary_peak(projection, side, known_mask=mask)
        for side, projection in zip(("left", "right", "top", "bottom"), projections)
    }
    axes = ({axis: (getattr(lattice, f"origin_{axis}"), getattr(lattice, f"pitch_{axis}"))
             for axis in ("x", "y")} if lattice is not None else None)
    geometry = metadata.get("geometry")
    accepted = lattice is not None
    record = {
        "sample_id": metadata["sample_id"],
        "positive": geometry is not None,
        "complete": metadata.get("complete"),
        "category": metadata.get("category", "unknown"),
        "pitch_bin": metadata.get("actual_pitch_bin_x"),
        "local_policy": LOCAL_POLICY,
        "decoder_status": "fitted" if accepted else "insufficient_evidence",
        "decoder_reasons": [] if accepted else ["no reliable compact lattice"],
        "local_accepted": accepted,
        "local_correct": None,
        "local_lattice": None if axes is None else {
            f"{key}_{axis}": float(value)
            for axis, (origin, pitch) in axes.items()
            for key, value in (("origin", origin), ("pitch", pitch))
        },
    }
    # Preserve the existing pixel-center known-region scoring convention.
    box = metadata.get("known_box", (0, 0, width, height))
    x0, y0, x1, y1 = (math.ceil(float(value) - .5) for value in box)
    box = (max(0, x0), max(0, y0), min(width, x1), min(height, y1))
    record["local_boundaries"] = _score_local_boundaries(metadata, box, (height, width), peaks, axes)
    if geometry is not None and axes is not None:
        record.update(score_local_lattice(axes, geometry, box))
    return record


def score_local_lattice(axes, geometry, box):
    """Measure pitch and phase at a grid line near the observed board center."""
    record = {}
    errors = []
    for axis, low, high, visible_low, visible_high in (
        ("x", box[0], box[2], geometry["visible_box"][0], geometry["visible_box"][2]),
        ("y", box[1], box[3], geometry["visible_box"][1], geometry["visible_box"][3]),
    ):
        origin, pitch = axes[axis]
        target_pitch = geometry[f"pitch_{axis}"]
        # Anchor at the true grid line nearest the observed board center,
        # not a potentially distant off-canvas first board edge.
        center = (max(low, visible_low) + min(high, visible_high)) / 2
        anchor = snap_boundary(center, origin=geometry[f"origin_{axis}"], pitch=target_pitch).lattice_coordinate
        alignment = abs(snap_boundary(anchor, origin=origin, pitch=pitch).lattice_coordinate - anchor)
        pitch_error = abs(pitch - target_pitch)
        record[f"alignment_anchor_{axis}"] = float(anchor)
        record[f"pitch_error_{axis}"] = float(pitch_error)
        record[f"alignment_error_{axis}"] = float(alignment)
        errors.extend((pitch_error / target_pitch, alignment / target_pitch))
    record["local_correct"] = bool(max(errors) <= .10)
    return record


def summarize_local_boundaries(records):
    """Aggregate side counts; missing measurements stay in the denominator."""
    def rate(n, d):
        return n / d if d else None

    def summarize_sides(items):
        eligible = [s for s in items if s["eligible"]]
        recovered = [s for s in eligible if s["position"] is not None]
        snapped = [s for s in eligible if s["integer_error"] is not None]
        exact = sum(s["exact"] is True for s in snapped)
        absent = [s for s in items if not s["eligible"]]
        false = sum(s["position"] is not None for s in absent)
        total_error = sum(s["integer_error"] for s in snapped)
        return {
            "eligible": len(eligible),
            "recovered": len(recovered),
            "missing": len(eligible) - len(recovered),
            "snapped": len(snapped),
            "exact": exact,
            "incorrect": len(snapped) - exact,
            "recovery_rate": rate(len(recovered), len(eligible)),
            "exact_accuracy": rate(exact, len(eligible)),
            "total_integer_error": total_error if snapped else None,
            "mean_integer_error": rate(total_error, len(snapped)),
            "mean_error_px": rate(sum(s["error_px"] for s in recovered), len(recovered)),
            "mean_error_cells": rate(sum(s["error_cells"] for s in recovered), len(recovered)),
            "absent": len(absent),
            "false_detections": false,
            "false_detection_rate": rate(false, len(absent)),
        }

    def breakdown(items):
        return {
            "all": summarize_sides(items),
            "central": summarize_sides([s for s in items if s["central"]]),
        }

    by_direction = {side: [r["local_boundaries"][side] for r in records] for side in SIDES}
    return {
        **breakdown([s for items in by_direction.values() for s in items]),
        "by_direction": {side: breakdown(items) for side, items in by_direction.items()},
        "negative": summarize_sides([s for r in records if not r.get("positive", False) for s in r["local_boundaries"].values()]),
    }

def global_record(metadata, fields, strategy="d7.5"):
    """Evaluate the lab's single-crop global stage on known source pixels."""
    values, (x0, y0, x1, y1) = known_region(metadata, fields)
    if min(values.shape[1:]) < 2:
        record = {'accepted': False, 'local_accepted': False, 'reasons': ['known region too small'],
                  'correct': None, 'strategy': strategy}
        if strategy == "joint_boundary":
            record["physical_boundaries"] = physical_boundary_record(metadata, {})
        return record
    decoded = decode_phase(values)
    h = decoded.hypotheses[0] if decoded.hypotheses else None
    local = validate_phase(values, h, decoder_status=decoded.status) if h else None
    observation = TileObservation((0, 0, x1-x0, y1-y0), h, bool(local and local.local_accepted),
                                  local.local_reasons if local else decoded.reasons, values)
    result = recognize_global([observation], values.shape[1:], GlobalSettings(strategy=strategy))
    record = {'accepted': result.accepted, 'reasons': list(result.reasons), 'correct': None,
              'strategy': strategy, 'local_accepted': bool(local and local.local_accepted), 'known_region': [x0, y0, x1, y1]}
    if strategy == "boundary_aware":
        diagnostic = result.experimental
        record["boundary_aware"] = {
            key: diagnostic.get(key) for key in (
                "initial_indices", "selected_indices", "side_index_changes", "occupancy_score",
                "boundary_score", "combined_score", "competing_margin", "competing_indices", "neighbor_margins",
                "search_radius_cells", "search_candidates", "search_work", "duration_ms",
            )
        }
        sides = {}
        for name, evidence in result.boundaries.items():
            translated = dict(evidence)
            offset = x0 if name in ("left", "right") else y0
            along_offset = y0 if name in ("left", "right") else x0
            if translated.get("physical_position") is not None:
                translated["physical_position"] += offset
            translated["segments"] = [
                {**segment, "range": tuple(value + along_offset for value in segment["range"])}
                for segment in evidence.get("segments", ())
            ]
            sides[name] = translated
        record["boundary_aware"]["sides"] = sides
        record["boundary_aware"]["incomplete"] = result.incomplete
    if strategy == "joint_boundary":
        reconstruction = result.experimental.get("reconstruction") or {}
        def translated_hypothesis(hypothesis):
            if hypothesis is None:
                return None
            result_h = {key: hypothesis.get(key) for key in (
                "indices", "rows", "columns", "occupancy_score", "boundary_score", "score",
                "interior_observed_area", "interior_coverage", "mean_interior_occupancy",
                "explained_occupancy_fraction", "unexplained_exterior_occupancy", "signed_occupancy",
                "candidate_sources",
            )}
            edges = hypothesis.get("edges")
            result_h["edges"] = [float(v) + offset for v, offset in zip(edges, (x0, y0, x0, y0))] if edges else None
            return result_h
        geom = result.geometry
        sides = {}
        for name, item in result.boundaries.items():
            entry = dict(item)
            offset = x0 if name in ("left", "right") else y0
            if entry.get("physical_position") is not None:
                entry["physical_position"] = float(entry["physical_position"]) + offset
            sides[name] = entry
        def json_value(value):
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {key: json_value(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_value(item) for item in value]
            return value
        record["joint_boundary"] = json_value({
            "candidate": translated_hypothesis(reconstruction.get("hypothesis")),
            "alternative": translated_hypothesis(reconstruction.get("alternative")),
            "side_alternatives": {side: translated_hypothesis(h) for side, h in (reconstruction.get("side_alternatives") or {}).items()},
            "accepted_dimensions": [int(geom.rows), int(geom.columns)] if result.accepted and geom is not None else None,
            "sides": sides,
            "incomplete": bool(result.incomplete),
            "status": reconstruction.get("status"),
            "reason": reconstruction.get("reason"),
            "score_margin": reconstruction.get("score_margin"),
            "side_margins": reconstruction.get("side_margins"),
            "tie_count": reconstruction.get("tie_count"),
            "changed_indices": reconstruction.get("changed_indices"),
            "work": reconstruction.get("diagnostics"),
            "measurements": result.measurements,
        })
        record["physical_boundaries"] = physical_boundary_record(metadata, sides)
    if metadata.get('complete') and metadata.get('geometry') and result.geometry is not None:
        g, geom = metadata['geometry'], result.geometry
        rows, columns = metadata['board_dimensions']
        edges = [geom.x_edges[0]+x0, geom.y_edges[0]+y0, geom.x_edges[-1]+x0, geom.y_edges[-1]+y0]
        errors = [abs(float(a)-b) for a, b in zip(edges, g['visible_box'])]
        px, py = float(np.diff(geom.x_edges).mean()), float(np.diff(geom.y_edges).mean())
        ax = abs((edges[0]-g['origin_x']+g['pitch_x']/2) % g['pitch_x']-g['pitch_x']/2)
        ay = abs((edges[1]-g['origin_y']+g['pitch_y']/2) % g['pitch_y']-g['pitch_y']/2)
        record.update(rows_correct=geom.rows == rows, columns_correct=geom.columns == columns, boundary_errors=errors)
        record['correct'] = bool(geom.rows == rows and geom.columns == columns and max(abs(px-g['pitch_x'])/g['pitch_x'], abs(py-g['pitch_y'])/g['pitch_y'], ax/g['pitch_x'], ay/g['pitch_y']) <= .10 and max(errors) <= 1.5)
    return record


def summarize_global(records):
    complete = [r for r in records if r['positive'] and r['complete']]
    negative = [r for r in records if not r['positive']]
    partial = [r for r in records if r['positive'] and not r['complete']]
    def count(group, predicate): return sum(bool(predicate(r['global'])) for r in group)
    return {'complete_samples': len(complete), 'complete_accepted': count(complete, lambda g: g['accepted']),
            'complete_correct_accepted': count(complete, lambda g: g['accepted'] and g['correct'] is True),
            'complete_incorrect_accepted': count(complete, lambda g: g['accepted'] and g['correct'] is False),
            'complete_correct_rejected': count(complete, lambda g: not g['accepted'] and g['correct'] is True),
            'complete_with_geometry': count(complete, lambda g: g['correct'] is not None),
            'complete_rows_correct': count(complete, lambda g: g.get('rows_correct', False)),
            'complete_columns_correct': count(complete, lambda g: g.get('columns_correct', False)),
            'partial_samples': len(partial), 'partial_complete_accepted': count(partial, lambda g: g['accepted']),
            'negative_samples': len(negative), 'negative_accepted': count(negative, lambda g: g['accepted'])}


def performance_record(started, durations, sample_count):
    """Finish an exclusive host timing breakdown before the sidecar write."""
    elapsed = time.perf_counter() - started
    durations = dict(durations)
    durations["overhead"] = max(0.0, elapsed - sum(durations.values()))
    return {
        "schema_version": 1,
        "semantics": (
            "Host perf_counter intervals without explicit accelerator synchronization; intervals "
            "may include earlier asynchronous work. Inference includes the finite-output check. "
            "Target metrics include target and mask transfers to the inference device. "
            "Compact local recognition includes activation, device projection, vector transfer and scoring; "
            "explicit historical single-crop evaluation includes dense prediction transfer. "
            "Preparation begins at evaluate entry. "
            "Report includes aggregation, serialization and report write. Total ends "
            "after the report write and before the performance sidecar write; wrapper "
            "provenance and metadata writes are outside this scope."
        ),
        "seconds": elapsed,
        "durations": durations,
        "samples": sample_count,
        "samples_per_second": sample_count / elapsed if elapsed > 0 else None,
    }


def evaluate(checkpoint, dataset_root, split='val', device='auto', limit=None, seed=42, output=None, global_geometry=False, global_strategy='d7.5', *, progress=True):
    from tqdm.auto import tqdm

    started = time.perf_counter()
    durations = {name: 0.0 for name in (
        "preparation", "sample_loading", "inference", "target_metrics",
        "local_recognition", "global_recognition", "report",
    )}
    GlobalSettings(strategy=global_strategy)
    if limit is not None and limit <= 0: raise ValueError('limit must be positive')
    if output and Path(output).exists(): raise FileExistsError(output)
    if output and Path(output).with_suffix('.performance.json').exists():
        raise FileExistsError(Path(output).with_suffix('.performance.json'))
    dataset = PhaseDataset(dataset_root, split, require_nonempty=True)
    indices = np.sort(np.random.default_rng(seed).choice(len(dataset), min(limit or len(dataset), len(dataset)), replace=False))
    device = select_device(device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = load_checkpoint_model(state).to(device).eval()
    objective = checkpoint_occupancy_objective(state)
    metrics = TargetMetrics(state['config']['occupancy_weight'], state['config']['boundary_weight'],
                            occupancy_objective=objective); records = []
    durations["preparation"] += time.perf_counter() - started
    with tqdm(indices, desc=f"{split} observations", unit="observation", disable=not progress) as observations, torch.inference_mode():
        for index in observations:
            mark = time.perf_counter()
            s = dataset.load_sample(int(index))
            durations["sample_loading"] += time.perf_counter() - mark
            mark = time.perf_counter()
            logits = model(s.image.unsqueeze(0).to(device))
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f'non-finite output for {s.metadata["sample_id"]}')
            durations["inference"] += time.perf_counter() - mark
            mark = time.perf_counter()
            # Dense metrics stay on the inference device; compact geometry transfers vectors only.
            metrics.update(
                logits,
                s.targets.unsqueeze(0).to(device),
                s.phase_mask.unsqueeze(0).to(device),
                s.occupancy_mask.unsqueeze(0).to(device),
                torch.tensor([s.metadata.get("geometry") is not None], device=device),
                critical_mask=s.critical_mask.unsqueeze(0).to(device),
            )
            durations["target_metrics"] += time.perf_counter() - mark
            mark = time.perf_counter()
            if global_geometry:
                # Historical explicit single-crop evaluation remains available.
                fields = phase_predictions(logits.cpu())[0].numpy()
                decoded, validation = local_recognition(s.metadata, fields)
                record = geometry_record(s.metadata, decoded, validation)
                durations["local_recognition"] += time.perf_counter() - mark
                mark = time.perf_counter()
                record["global"] = global_record(s.metadata, fields, global_strategy)
                durations["global_recognition"] += time.perf_counter() - mark
            else:
                record = compact_local_record(s.metadata, phase_predictions(logits), s.occupancy_mask)
                durations["local_recognition"] += time.perf_counter() - mark
            records.append(record)
    from .reporting import recognition_summary

    mark = time.perf_counter()
    report = {'report_version': REPORT_VERSION if global_geometry else COMPACT_REPORT_VERSION,
              'local_geometry_criteria': {'lattice_pitch_and_alignment_max_fraction': .10,
                  'boundary_localization_max_px': BOUNDARY_TOLERANCE_PX,
                  'midpoint_tolerance_fraction': .05,
                  'line_selection': 'nearest ground-truth lattice line; half-pitch ties toward increasing coordinates',
                  'boundary_order': list(SIDES)},
              'checkpoint': str(checkpoint), 'dataset_root': str(dataset_root), 'split': split, 'subset_seed': seed, 'subset_limit': limit, 'sample_ids': [r['sample_id'] for r in records], 'target_metrics': metrics.compute(), 'geometry': summarize(records) if global_geometry else recognition_summary(records), 'records': records}
    if not global_geometry:
        report["local_policy"] = LOCAL_POLICY
        report["local_geometry_criteria"] = {
            "lattice_pitch_and_alignment_max_fraction": .10,
            "lattice_alignment": LOCAL_ALIGNMENT,
            "physical_boundary_central_margin": LOCAL_BOUNDARY_MARGIN,
            "boundary_order": list(SIDES),
        }
        report["local_boundaries"] = summarize_local_boundaries(records)
    if global_geometry:
        report['global_geometry_single_crop'] = summarize_global(records)
        report['global_geometry_single_crop']['strategy'] = global_strategy
        if global_strategy == "joint_boundary":
            from .reporting import physical_boundary_summary
            report['global_geometry_single_crop']['physical_boundaries'] = physical_boundary_summary(records)
    if output:
        path = Path(output)
        with path.open('x', encoding='utf-8') as f: json.dump(report, f, indent=2, allow_nan=False)
    durations["report"] += time.perf_counter() - mark
    performance = performance_record(started, durations, len(records))
    if output:
        with path.with_suffix('.performance.json').open('x', encoding='utf-8') as f:
            json.dump(performance, f, indent=2, allow_nan=False)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True); p.add_argument('--dataset-root', required=True); p.add_argument('--split', choices=('train','val','test'), default='val'); p.add_argument('--device', default='auto'); p.add_argument('--limit', type=int); p.add_argument('--seed', type=int, default=42); p.add_argument('--output', required=True)
    p.add_argument('--global-geometry', action='store_true', help='also evaluate the final single-crop global recognition stage')
    p.add_argument('--global-strategy', choices=('d7.5', 'd7.6', 'boundary_aware', 'joint_boundary'), default='d7.5')
    a = p.parse_args(); evaluate(a.checkpoint, a.dataset_root, a.split, a.device, a.limit, a.seed, a.output, a.global_geometry, a.global_strategy)


if __name__ == '__main__': main()
