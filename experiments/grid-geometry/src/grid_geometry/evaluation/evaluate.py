"""Independent checkpoint evaluation; geometry thresholds are diagnostic."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

import torch

from ..dataset.loader import PhaseDataset
from ..recognition.boundary_snap import (
    extract_projected_boundary_peak, snap_boundary,
)
from ..recognition.boundary_projection import project_boundary_batch, boundary_projections_to_cpu
from ..recognition.phase_evidence import project_phase_batch, phase_projections_to_cpu
from ..recognition.global_phase import PhaseObservation, estimate_local_phase_lattice
from ..training.metrics import TargetMetrics
from ..training.train import checkpoint_occupancy_objective
from ..models.unet import phase_predictions
from ..models.factory import load_checkpoint_model
from ..training.device import select_device

REPORT_VERSION = 3  # Historical single-crop and dense local reports.
COMPACT_REPORT_VERSION = 4
LOCAL_POLICY = "compact_lattice_and_physical_sides"
LOCAL_ALIGNMENT = "nearest_predicted_edge_at_visible_target_anchor"
SIDES = ('left', 'top', 'right', 'bottom')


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
            "The historical global_recognition timing key is retained at zero. "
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


def evaluate(checkpoint, dataset_root, split='val', device='auto', limit=None, seed=42, output=None, *, progress=True):
    from tqdm.auto import tqdm

    started = time.perf_counter()
    # Keep the historical performance schema; single-crop global recognition is no longer executed.
    durations = {name: 0.0 for name in (
        "preparation", "sample_loading", "inference", "target_metrics",
        "local_recognition", "global_recognition", "report",
    )}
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
            record = compact_local_record(s.metadata, phase_predictions(logits), s.occupancy_mask)
            durations["local_recognition"] += time.perf_counter() - mark
            records.append(record)
    from .reporting import recognition_summary

    mark = time.perf_counter()
    report = {
        "report_version": COMPACT_REPORT_VERSION,
        "local_policy": LOCAL_POLICY,
        "local_geometry_criteria": {
            "lattice_pitch_and_alignment_max_fraction": .10,
            "lattice_alignment": LOCAL_ALIGNMENT,
            "physical_boundary_central_margin": LOCAL_BOUNDARY_MARGIN,
            "boundary_order": list(SIDES),
        },
        "checkpoint": str(checkpoint),
        "dataset_root": str(dataset_root),
        "split": split,
        "subset_seed": seed,
        "subset_limit": limit,
        "sample_ids": [r["sample_id"] for r in records],
        "target_metrics": metrics.compute(),
        "geometry": recognition_summary(records),
        "records": records,
        "local_boundaries": summarize_local_boundaries(records),
    }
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
    a = p.parse_args(); evaluate(a.checkpoint, a.dataset_root, a.split, a.device, a.limit, a.seed, a.output)


if __name__ == '__main__': main()
