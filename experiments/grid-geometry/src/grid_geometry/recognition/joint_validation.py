"""Conservative validation for joint lattice and physical-side hypotheses.

Unknown exterior evidence cannot establish a complete board. Near ties remain
provisional; exact ties between distinct rectangles are rejected.
"""
import math
from dataclasses import asdict

import numpy as np

from .global_geometry import GlobalGeometry, GlobalResult, _integrals, _region
from .joint_boundary import extract_evidence, reconstruct


def recognize_joint(observations, shape, settings, probabilities, weights, lattice):
    occupancy = probabilities[0]
    reasons = []
    incomplete = False
    diagnostic = {}

    def finish(geometry=None, *, boundaries=None, measurements=None, cells=None):
        return GlobalResult(
            lattice,
            geometry,
            not reasons and geometry is not None,
            tuple(reasons),
            occupancy,
            weights,
            None if cells is None else cells[0],
            None if cells is None else cells[1],
            boundaries or {},
            measurements or {},
            strategy="joint_boundary",
            experimental=diagnostic,
            incomplete=incomplete,
            boundary_probabilities=probabilities[1:],
        )

    if lattice is None:
        reasons.append("no valid local lattice")
        incomplete = True
        return finish()
    values = (lattice.pitch_x, lattice.pitch_y, lattice.origin_x, lattice.origin_y,
              lattice.residual_x, lattice.residual_y)
    if not all(math.isfinite(v) for v in values) or min(lattice.pitch_x, lattice.pitch_y) <= 0:
        reasons.append("invalid lattice")
        return finish()
    if lattice.ambiguous:
        reasons.append("competing lattice hypotheses")
    if any(observations[i].local_valid for i in lattice.rejected):
        reasons.append("incompatible valid tile lattice")
    if (lattice.residual_x > settings.max_lattice_residual * lattice.pitch_x
            or lattice.residual_y > settings.max_lattice_residual * lattice.pitch_y):
        reasons.append("global lattice residual exceeds tolerance")
    height, width = shape
    try:
        evidence = extract_evidence(
            occupancy,
            probabilities[1:],
            weights > 0,
            pitch_x=lattice.pitch_x,
            pitch_y=lattice.pitch_y,
            origin_x=lattice.origin_x,
            origin_y=lattice.origin_y,
            domain=(0., 0., float(width), float(height)),
            boundary_settings=settings.boundary,
            rectangular_settings=settings.rectangular,
        )
        reconstruction = reconstruct(
            evidence,
            settings=settings.joint,
            boundary_settings=settings.boundary,
            rectangular_settings=settings.rectangular,
        )
    except (ValueError, OverflowError, FloatingPointError) as error:
        if "work limit" in str(error):
            reasons.append(f"joint evidence work limit exceeded: {error}")
            incomplete = True
        else:
            reasons.append(f"invalid joint evidence: {error}")
        return finish()
    diagnostic["reconstruction"] = {
        "status": reconstruction.status,
        "reason": reconstruction.reason,
        "diagnostics": reconstruction.diagnostics,
        "candidates": {side: [asdict(c) for c in candidates] for side, candidates in reconstruction.candidates.items()},
        "hypothesis": asdict(reconstruction.hypothesis) if reconstruction.hypothesis else None,
        "alternative": asdict(reconstruction.alternative) if reconstruction.alternative else None,
        "side_alternatives": {side: asdict(h) if h else None for side, h in reconstruction.side_alternatives.items()},
        "score_margin": reconstruction.score_margin,
        "side_margins": reconstruction.side_margins,
        "changed_indices": reconstruction.changed_indices,
        "tie_count": reconstruction.tie_count,
    }
    if reconstruction.status != "complete" or reconstruction.hypothesis is None:
        reasons.append(reconstruction.reason or "no rectangle evidence")
        incomplete = True
        return finish()
    hypothesis = reconstruction.hypothesis
    left, top, right, bottom = hypothesis.indices
    if (right <= left or bottom <= top or hypothesis.columns != right - left
            or hypothesis.rows != bottom - top):
        reasons.append("invalid candidate lattice dimensions")
        return finish()
    xs = lattice.origin_x + np.arange(left, right + 1) * lattice.pitch_x
    ys = lattice.origin_y + np.arange(top, bottom + 1) * lattice.pitch_y
    geometry = GlobalGeometry(xs, ys, (left, right), (top, bottom))
    cfg = settings.rectangular
    cells = evidence.cells
    l, r = left - cells.x_start, right - cells.x_start
    t, b = top - cells.y_start, bottom - cells.y_start
    cov = cells.coverage[t:b, l:r]
    means = cells.mean_occupancy[t:b, l:r]
    observed = cov >= cfg.min_coverage
    supported = observed & (means >= settings.min_cell_occupancy)
    if not observed.all():
        reasons.append("incomplete interior coverage")
        incomplete = True
    if (supported.mean() < cfg.min_cell_fraction
            or np.any(supported.mean(axis=0) < cfg.min_strip_fraction)
            or np.any(supported.mean(axis=1) < cfg.min_strip_fraction)):
        reasons.append("insufficient rectangular cell support")
    if hypothesis.mean_interior_occupancy is None or hypothesis.mean_interior_occupancy < cfg.min_interior_occupancy:
        reasons.append("insufficient interior occupancy")
    if hypothesis.explained_occupancy_fraction is None or hypothesis.explained_occupancy_fraction < cfg.min_explained_fraction:
        reasons.append("unexplained exterior occupancy")
    valid_pixels = np.zeros(shape, dtype=bool)
    for index in lattice.inliers:
        observation = observations[index]
        x0, y0, x1, y1 = observation.box
        valid_pixels[y0:y1, x0:x1] |= True if observation.known_mask is None else observation.known_mask
    phase_integrals = _integrals(valid_pixels.astype(float), valid_pixels)
    for row in range(hypothesis.rows):
        for column in range(hypothesis.columns):
            box = (xs[column] + .2 * lattice.pitch_x, ys[row] + .2 * lattice.pitch_y,
                   xs[column] + .8 * lattice.pitch_x, ys[row] + .8 * lattice.pitch_y)
            _, coverage = _region(phase_integrals, box)
            if coverage < cfg.min_coverage:
                reasons.append("incomplete valid lattice coverage")
                incomplete = True
                break
        else:
            continue
        break
    if reconstruction.tie_count > 1:
        reasons.append("tied competing geometry")
    boundaries = {}
    validation_work = 0
    for side, index, first, last in (
        ("left", left, top, bottom), ("right", right, top, bottom),
        ("top", top, left, right), ("bottom", bottom, left, right),
    ):
        measurement = hypothesis.sides[side]
        vertical = side in ("left", "right")
        line_offset = index - (cells.x_start if vertical else cells.y_start)
        segment_offset = cells.y_start if vertical else cells.x_start
        start, end = first - segment_offset, last - segment_offset
        strips = evidence.transitions[side]
        inside = strips.interior_mean[line_offset, start:end]
        outside = strips.exterior_mean[line_offset, start:end]
        ic = strips.interior_coverage[line_offset, start:end]
        oc = strips.exterior_coverage[line_offset, start:end]
        observable = np.isfinite(inside) & np.isfinite(outside) & (ic >= cfg.min_coverage) & (oc >= cfg.min_coverage)
        conflict = observable & (outside >= settings.min_cell_occupancy)
        count = int(conflict.sum())
        run = longest = 0
        for value in conflict:
            run = run + 1 if value else 0
            longest = max(longest, run)
        contradiction = ((count > cfg.max_conflict_run and count / len(conflict) > cfg.max_exterior_fraction)
                         or (longest > cfg.max_conflict_run and longest / len(conflict) > cfg.max_conflict_run_fraction))
        if contradiction:
            state = "conflicting occupancy continuation"
            reasons.append(f"{side} {state}")
        elif not observable.all():
            state = "unobservable termination"
            reasons.append(f"{side} {state}")
            incomplete = True
        elif (measurement.physical_position is None or measurement.score <= 0
              or measurement.probability is None or measurement.probability < settings.boundary.confidence_threshold
              or measurement.coverage < cfg.min_coverage
              or measurement.residual_cells is None or abs(measurement.residual_cells) > settings.boundary.max_residual_cells):
            state = "insufficient boundary support"
            reasons.append(f"{side} {state}")
        else:
            # Query each segment at the same reconstructed physical coordinate.
            segment_support = []
            for segment in range(first, last):
                # Account for two interpolated samples per central segment pixel.
                pitch = lattice.pitch_y if vertical else lattice.pitch_x
                validation_work += 2 * (math.ceil(.6 * pitch) + 2)
                if reconstruction.diagnostics["work"] + validation_work > settings.rectangular.max_search_work:
                    reasons.append("joint validation work limit exceeded")
                    incomplete = True
                    break
                part = evidence.boundary_interval(side, index, segment, segment + 1,
                                                  physical_coordinate=measurement.physical_position)
                segment_support.append(bool(part.expected and part.observed[0] / part.expected >= cfg.min_coverage
                                            and part.mean[0] >= settings.boundary.confidence_threshold))
            transition = inside - outside
            if (len(segment_support) != last - first
                    or np.mean(segment_support) < cfg.min_strip_fraction
                    or np.mean(transition[observable]) < cfg.min_transition):
                state = "insufficient boundary support"
                reasons.append(f"{side} {state}")
            else:
                state = "confirmed termination"
        boundaries[side] = {
            "state": state,
            "confirmed": state == "confirmed termination",
            "physical_position": measurement.physical_position,
            "probability": measurement.probability,
            "coverage": measurement.coverage,
            "observed": measurement.observed,
            "expected": measurement.expected,
            "transition": measurement.transition,
            "transition_coverage": measurement.transition_coverage,
            "exterior_supported_count": count,
            "observable_segments": int(observable.sum()),
            "segments": len(observable),
            "longest_conflict_run": longest,
        }
    measurements = {
        "observed_cell_fraction": float(observed.mean()),
        "supported_cell_fraction": float(supported.mean()),
        "occupancy_score": hypothesis.occupancy_score,
        "boundary_score": hypothesis.boundary_score,
    }
    measurements["validation_work"] = validation_work
    return finish(geometry, boundaries=boundaries, measurements=measurements, cells=(means, cov))
