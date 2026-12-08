"""Experimental boundary-aware rectangle selection on the fused lattice.

Occupancy uses D7.6's full-cell-normalized signed evidence. A side contributes
one signed probability per observed cell-length segment: coverage * (2p - 1).
The side peak is shared by all segments and chosen within the perpendicular
search band. Candidate score is occupancy plus boundary_weight times the sum
of the four side contributions. Thresholds are provisional, not calibrated.
"""
from dataclasses import replace
from itertools import product
import math
from time import perf_counter

import numpy as np

from .global_geometry import GlobalGeometry, GlobalResult, _integrals, _region
from .rectangular_occupancy import Rectangle, measure_rectangle


def _prefix(values):
    return np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _sum(prefix, box):
    left, top, right, bottom = box
    return float(prefix[bottom, right] - prefix[top, right] - prefix[bottom, left] + prefix[top, left])


def _side_measurement(values, known, side, line, edges, pitch, max_residual, max_work):
    """Find one side peak; each cell contributes its central 60% segment."""
    vertical = side in ("left", "right")
    height, width = values.shape
    along_size, across_size = (height, width) if vertical else (width, height)
    positions = np.arange(max(0, math.ceil(line - max_residual * pitch - .5)),
                          min(across_size, math.floor(line + max_residual * pitch - .5) + 1))
    segments = []
    for start, end in zip(edges[:-1], edges[1:]):
        lo = math.ceil(start + .2 * (end - start) - .5)
        hi = math.ceil(end - .2 * (end - start) - .5)
        expected = max(hi - lo, 0)
        segment = np.arange(max(0, lo), min(along_size, hi))
        segments.append((float(start), float(end), expected, segment))
    effort = len(positions) * sum(len(segment) for _, _, _, segment in segments)
    if effort > max_work:
        raise ValueError("boundary search exceeds work limit")
    if not len(positions):
        return {"confidence": None, "physical_position": None, "lattice_residual_cells": None,
                "coverage": 0., "segments": [], "signed_score": 0., "work": effort}
    scores, data = [], []
    for position in positions:
        parts = []
        for lo, hi, expected, indices in segments:
            mask = known[indices, position] if vertical else known[position, indices]
            observed = int(mask.sum())
            samples = values[indices, position] if vertical else values[position, indices]
            confidence = float(samples[mask].mean()) if observed else None
            coverage = observed / expected if expected else 0.
            parts.append({"range": (lo, hi), "coverage": coverage, "confidence": confidence,
                          "observed_pixels": observed, "expected_pixels": expected})
        total_count = sum(p["observed_pixels"] for p in parts)
        probability_sum = sum((p["confidence"] or 0.) * p["observed_pixels"] for p in parts)
        confidence = probability_sum / total_count if total_count else None
        scores.append(-math.inf if confidence is None else confidence)
        data.append((parts, confidence))
    # Deterministic tie-break: closest to the ideal line, then lower coordinate.
    best = min(range(len(positions)), key=lambda i: (-scores[i], abs(positions[i] + .5 - line), positions[i]))
    parts, confidence = data[best]
    coordinate = float(positions[best] + .5)
    # Quadratic interpolation provides a continuous estimate when neighboring
    # sampled positions are all observed and form a strict local maximum.
    if 0 < best < len(positions) - 1 and all(math.isfinite(scores[j]) for j in (best - 1, best, best + 1)):
        a, b, c = scores[best - 1:best + 2]
        curvature = a - 2 * b + c
        if curvature < -1e-12 and b > a and b > c:
            coordinate += float(np.clip(.5 * (a - c) / curvature, -.5, .5))
            coordinate = float(np.clip(coordinate, line - max_residual * pitch, line + max_residual * pitch))
    # Sample every segment at that same continuous position. Interpolation
    # requires both contributing pixels to be known; missing pixels stay unknown.
    delta = coordinate - (positions[best] + .5)
    if delta:
        neighbor = positions[best] + (1 if delta > 0 else -1)
        fraction = abs(delta)
        refined = []
        for lo, hi, expected, indices in segments:
            if vertical:
                mask = known[indices, positions[best]] & known[indices, neighbor]
                samples = (1 - fraction) * values[indices, positions[best]] + fraction * values[indices, neighbor]
            else:
                mask = known[positions[best], indices] & known[neighbor, indices]
                samples = (1 - fraction) * values[positions[best], indices] + fraction * values[neighbor, indices]
            observed_count = int(mask.sum())
            refined.append({"range": (lo, hi), "coverage": observed_count / expected if expected else 0.,
                            "confidence": float(samples[mask].mean()) if observed_count else None,
                            "observed_pixels": observed_count, "expected_pixels": expected})
        parts = refined
        count = sum(part["observed_pixels"] for part in parts)
        confidence = (sum((part["confidence"] or 0.) * part["observed_pixels"] for part in parts) / count
                      if count else None)
    total_expected = sum(p["expected_pixels"] for p in parts)
    observed = sum(p["observed_pixels"] for p in parts)
    signed = sum(p["coverage"] * (2 * p["confidence"] - 1)
                 for p in parts if p["confidence"] is not None)
    return {"confidence": confidence, "physical_position": coordinate if confidence is not None else None,
            "lattice_residual_cells": (coordinate - line) / pitch if confidence is not None else None,
            "coverage": observed / total_expected if total_expected else 0.,
            "segments": parts, "signed_score": signed, "work": effort}


def recognize_boundary(observations, occupancy_result, probabilities, settings):
    """Search at most two cells around the D7.6 occupancy proposal."""
    started = perf_counter()
    cfg, rectangular = settings.boundary, settings.rectangular
    lattice = occupancy_result.lattice
    diag = {"occupancy_diagnostics": occupancy_result.experimental,
            "occupancy_reasons": occupancy_result.reasons,
            "search_radius_cells": 2, "search_candidates": 0, "search_work": 0}

    def finish(result):
        diag["duration_ms"] = (perf_counter() - started) * 1000
        return replace(result, strategy="boundary_aware", experimental=diag,
                       boundary_probabilities=probabilities)

    def failed(reason, *, incomplete=True):
        return finish(GlobalResult(lattice, occupancy_result.geometry, False, (reason,), occupancy_result.occupancy,
                                   occupancy_result.weights, incomplete=incomplete))

    cells = occupancy_result.experimental.get("cell_evidence")
    measured = occupancy_result.experimental.get("rectangle")
    if lattice is None:
        return failed("no valid local lattice")
    if cells is None or measured is None:
        return failed("occupancy rectangle unavailable", incomplete=occupancy_result.incomplete)
    initial = measured.rectangle
    l0, t0 = initial.left - cells.x_start, initial.top - cells.y_start
    r0, b0 = initial.right - cells.x_start, initial.bottom - cells.y_start
    rows, cols = cells.signed_evidence.shape
    diag["initial_rectangle"] = initial
    occupancy_prefix = _prefix(cells.signed_evidence)
    area_prefix = _prefix(cells.observed_area / cells.full_area)
    known = occupancy_result.weights > 0
    cache = {}
    work = 0

    def side(side_name, line_index, first, last):
        nonlocal work
        key = (side_name, line_index, first, last)
        if key not in cache:
            vertical = side_name in ("left", "right")
            coordinate = cells.x_edges[line_index] if vertical else cells.y_edges[line_index]
            edges = cells.y_edges[first:last + 1] if vertical else cells.x_edges[first:last + 1]
            pitch = lattice.pitch_x if vertical else lattice.pitch_y
            channel = ("left", "right", "top", "bottom").index(side_name)
            value = _side_measurement(probabilities[channel], known, side_name, coordinate, edges,
                                      pitch, cfg.max_residual_cells, rectangular.max_search_work - work)
            work += value["work"]
            cache[key] = value
        return cache[key]

    def score(box):
        left, top, right, bottom = box
        sides = {"left": side("left", left, top, bottom),
                 "right": side("right", right, top, bottom),
                 "top": side("top", top, left, right),
                 "bottom": side("bottom", bottom, left, right)}
        occupancy = _sum(occupancy_prefix, box)
        boundary = sum(value["signed_score"] for value in sides.values())
        return {"box": box, "occupancy_score": occupancy, "boundary_score": boundary,
                "combined_score": occupancy + cfg.boundary_weight * boundary, "sides": sides}

    def valid(box):
        l, t, r, b = box
        return 0 <= l < r <= cols and 0 <= t < b <= rows

    candidates = []
    try:
        for box in product(range(max(0, l0 - 2), min(cols, l0 + 2) + 1),
                           range(max(0, t0 - 2), min(rows, t0 + 2) + 1),
                           range(max(0, r0 - 2), min(cols, r0 + 2) + 1),
                           range(max(0, b0 - 2), min(rows, b0 + 2) + 1)):
            if valid(box):
                candidates.append(score(box))
        if not candidates:
            return failed("no valid rectangle candidates", incomplete=False)
        candidates.sort(key=lambda item: (-item["combined_score"], item["box"]))
        selected = candidates[0]
        left, top, right, bottom = selected["box"]
        neighbors = {"left_inward": (left + 1, top, right, bottom),
                     "left_outward": (left - 1, top, right, bottom),
                     "right_inward": (left, top, right - 1, bottom),
                     "right_outward": (left, top, right + 1, bottom),
                     "top_inward": (left, top + 1, right, bottom),
                     "top_outward": (left, top - 1, right, bottom),
                     "bottom_inward": (left, top, right, bottom - 1),
                     "bottom_outward": (left, top, right, bottom + 1)}
        alternatives = {name: score(box) if valid(box) else None for name, box in neighbors.items()}
    except (ValueError, OverflowError, FloatingPointError) as exc:
        diag.update(search_candidates=len(candidates), search_work=work)
        return failed(f"boundary search failed: {exc}", incomplete=False)

    def margin(other):
        a, b = selected["box"], other["box"]
        intersection = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
        overlap = _sum(area_prefix, intersection) if valid(intersection) else 0.
        changed = _sum(area_prefix, a) + _sum(area_prefix, b) - 2 * overlap
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        area_overlap = ((intersection[2] - intersection[0]) * (intersection[3] - intersection[1])
                        if valid(intersection) else 0)
        expected = area_a + area_b - 2 * area_overlap
        return {"changed_observed_cells": changed,
                "changed_expected_cells": expected,
                "changed_coverage": changed / expected if expected else 0.,
                "normalized_margin": ((selected["combined_score"] - other["combined_score"]) / changed
                                      if changed > 1e-12 else None)}

    compared = [(margin(item), item) for item in candidates[1:]]
    observed_competitors = [(details["normalized_margin"], item)
                            for details, item in compared if details["normalized_margin"] is not None]
    closest = min(observed_competitors, key=lambda pair: (pair[0], pair[1]["box"])) if observed_competitors else None
    competitor = closest[0] if closest else None
    neighbor_margins = {name: margin(item) if item is not None else None for name, item in alternatives.items()}
    unknown_competitors = any(details["normalized_margin"] is None
                              or details["changed_coverage"] < rectangular.min_coverage
                              for details, _ in compared)
    rect = Rectangle(left, top, right, bottom, selected["occupancy_score"], 1)
    selected_measurement = measure_rectangle(cells, rect)
    rr = selected_measurement.rectangle
    geometry = GlobalGeometry(cells.x_edges[left:right + 1].copy(), cells.y_edges[top:bottom + 1].copy(),
                              (rr.left, rr.right), (rr.top, rr.bottom))
    coverage = cells.coverage[top:bottom, left:right]
    means = cells.mean_occupancy[top:bottom, left:right]
    observed = coverage >= rectangular.min_coverage
    supported = observed & (means >= settings.min_cell_occupancy)
    reasons, incomplete = [], False
    if lattice.ambiguous:
        reasons.append("competing lattice hypotheses")
    if any(observations[i].local_valid for i in lattice.rejected):
        reasons.append("incompatible valid tile lattice")
    if lattice.residual_x > settings.max_lattice_residual * lattice.pitch_x or lattice.residual_y > settings.max_lattice_residual * lattice.pitch_y:
        reasons.append("global lattice residual exceeds tolerance")
    if not observed.all():
        reasons.append("incomplete interior coverage"); incomplete = True
    if (supported.mean() < rectangular.min_cell_fraction or np.any(supported.mean(0) < rectangular.min_strip_fraction)
            or np.any(supported.mean(1) < rectangular.min_strip_fraction)
            or selected_measurement.mean_interior_occupancy is None
            or selected_measurement.mean_interior_occupancy < rectangular.min_interior_occupancy):
        reasons.append("insufficient interior board evidence")
    phase_known = np.zeros_like(known)
    for index in lattice.inliers:
        observation = observations[index]
        x0, y0, x1, y1 = observation.box
        phase_known[y0:y1, x0:x1] |= True if observation.known_mask is None else observation.known_mask
    phase_integral = _integrals(phase_known.astype(float), phase_known)
    for y0, y1 in zip(geometry.y_edges[:-1], geometry.y_edges[1:]):
        for x0, x1 in zip(geometry.x_edges[:-1], geometry.x_edges[1:]):
            _, cov = _region(phase_integral, (x0 + .2 * lattice.pitch_x, y0 + .2 * lattice.pitch_y,
                                              x1 - .2 * lattice.pitch_x, y1 - .2 * lattice.pitch_y))
            if cov < rectangular.min_coverage:
                if "incomplete valid phase tile coverage" not in reasons:
                    reasons.append("incomplete valid phase tile coverage")
                incomplete = True
    for name, value in selected["sides"].items():
        segments = value["segments"]
        if (value["confidence"] is None or value["coverage"] < rectangular.min_coverage
                or not segments or any(part["coverage"] < rectangular.min_coverage for part in segments)):
            reasons.append(f"{name} boundary unobservable"); incomplete = True
        elif (value["confidence"] < cfg.confidence_threshold
              or any(part["confidence"] is None or part["confidence"] < cfg.confidence_threshold for part in segments)):
            reasons.append(f"{name} boundary insufficient support")
    if unknown_competitors or any(value is None or value["normalized_margin"] is None
                                  or value["changed_coverage"] < rectangular.min_coverage
                                  for value in neighbor_margins.values()):
        reasons.append("competing boundary alternatives unobservable"); incomplete = True
    if ((competitor is not None and competitor < cfg.min_score_margin)
            or any(value is not None and value["normalized_margin"] is not None
                   and value["normalized_margin"] < cfg.min_score_margin for value in neighbor_margins.values())):
        reasons.append("ambiguous rectangle alternatives")
    diag.update(selected_rectangle=rr, initial_indices=(initial.left, initial.top, initial.right, initial.bottom),
                selected_indices=(rr.left, rr.top, rr.right, rr.bottom),
                side_index_changes={"left": left - l0, "top": top - t0,
                                    "right": right - r0, "bottom": bottom - b0},
                occupancy_score=selected["occupancy_score"], boundary_score=selected["boundary_score"],
                combined_score=selected["combined_score"], competing_margin=competitor,
                competing_indices=((closest[1]["box"][0] + cells.x_start, closest[1]["box"][1] + cells.y_start,
                                    closest[1]["box"][2] + cells.x_start, closest[1]["box"][3] + cells.y_start)
                                   if closest else None),
                neighbor_margins=neighbor_margins, search_candidates=len(candidates),
                search_work=work, cached_side_measurements=len(cache))
    return finish(GlobalResult(lattice, geometry, not reasons, tuple(reasons), occupancy_result.occupancy,
                               occupancy_result.weights, means, coverage, selected["sides"],
                               {"interior_coverage": selected_measurement.interior_coverage,
                                "mean_interior_occupancy": selected_measurement.mean_interior_occupancy},
                               incomplete=incomplete))
