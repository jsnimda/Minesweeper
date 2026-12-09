"""Boundary-first adaptive recognition in screenshot coordinates.

The detector initializes scale selection and tile planning only. Subsequent
boundary searches, consensus and coverage repair use model evidence. Keep
this entry point independent of the legacy crop-relative GlobalResult.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .adaptive_search import SearchResult, SearchSettings, SourceLattice
from .boundary_consensus import reconstruct_boundary_consensus
from .boundary_evidence import (
    BoundaryLatticeEvidence,
    BoundaryOccupancyEvidence,
    estimate_compact_boundary_lattice,
    fuse_boundary_occupancy,
)
from .boundary_planning import (
    BoundaryTilePlan,
    prepare_boundary_observations,
    search_boundary_lattice,
)
from .boundary_search import BoundarySearchResult, extend_boundary_observations, search_boundaries
from .boundary_validation import (
    BoundaryAcceptanceSettings,
    BoundaryValidationResult,
    validate_boundary_rectangle,
)
from .global_geometry import GlobalGeometry
from .observation_planning import known_rectangle
from .phase_evidence import CompactPrediction, compact_from_fields


@dataclass(frozen=True)
class BoundaryAdaptiveResult:
    status: str
    search: SearchResult
    plan: BoundaryTilePlan | None = None
    boundary_search: BoundarySearchResult | None = None
    lattice_evidence: BoundaryLatticeEvidence | None = None
    occupancy_evidence: BoundaryOccupancyEvidence | None = None
    validation: BoundaryValidationResult | None = None
    candidate_geometry: GlobalGeometry | None = None
    reasons: tuple[str, ...] = ()
    final_model_calls: int = 0
    reused_predictions: int = 0
    coverage_model_calls: int = 0
    search_ms: float = 0.0
    final_preparation_ms: float = 0.0
    final_observation_ms: float = 0.0
    global_ms: float = 0.0
    coverage_ms: float = 0.0
    decoding_timings_ms: dict | None = None

    @property
    def accepted(self):
        return self.status == "accepted"

    @property
    def accepted_geometry(self):
        return self.candidate_geometry if self.accepted else None

    @property
    def selected_scale(self):
        return self.search.selected_scale

    @property
    def final_lattice(self):
        lattice = None if self.lattice_evidence is None else self.lattice_evidence.lattice
        if lattice is None or lattice.ambiguous:
            return None
        return SourceLattice(lattice.origin_x, lattice.origin_y, lattice.pitch_x, lattice.pitch_y)

    @property
    def total_model_calls(self):
        return len(self.search.trials) + self.final_model_calls

    @property
    def coverage_observation_count(self):
        if self.boundary_search is None or self.lattice_evidence is None:
            return 0
        return len(self.boundary_search.observations) - len(self.lattice_evidence.observations)

    @property
    def physical_box(self):
        rectangle = None if self.validation is None else self.validation.consensus.rectangle
        return None if rectangle is None else rectangle.physical_box


def _geometry(rectangle, lattice):
    if rectangle is None:
        return None
    return GlobalGeometry(
        x_edges=lattice.origin_x + lattice.pitch_x * np.arange(rectangle.x_indices[0], rectangle.x_indices[1] + 1),
        y_edges=lattice.origin_y + lattice.pitch_y * np.arange(rectangle.y_indices[0], rectangle.y_indices[1] + 1),
        x_indices=rectangle.x_indices,
        y_indices=rectangle.y_indices,
    )


def _intersects_gap(tile, rectangle, evidence):
    """Select tiles whose known area intersects unobserved candidate area.

    Use the fused raster's pixel-edge convention. A partial intersection with
    an unknown pixel is sufficient. Do not count padding as new evidence.
    """
    known = known_rectangle(tile.known_mask)
    if known is None:
        return False
    extent = tile.input_to_screen(known)
    lo = np.maximum(extent[:2], rectangle[:2])
    hi = np.minimum(extent[2:], rectangle[2:])
    if np.any(hi <= lo):
        return False
    source = np.asarray(evidence.source_box)
    if np.any(lo < source[:2] - 1e-9) or np.any(hi > source[2:] + 1e-9):
        return True
    h, w = evidence.weights.shape
    scale = np.array((w, h)) / (source[2:] - source[:2])
    x0, y0 = np.maximum(0, np.floor((lo - source[:2]) * scale + 1e-9)).astype(int)
    x1, y1 = np.minimum((w, h), np.ceil((hi - source[:2]) * scale - 1e-9)).astype(int)
    return bool(np.any(evidence.weights[y0:y1, x0:x1] == 0))


def _validate(consensus, evidence, settings):
    if evidence is None and consensus.rectangle is not None:
        return BoundaryValidationResult(consensus, None, False, ("missing_occupancy",))
    return validate_boundary_rectangle(
        consensus,
        None if evidence is None else evidence.occupancy,
        None if evidence is None else evidence.weights,
        source_box=None if evidence is None else evidence.source_box,
        settings=settings,
    )


def recognize_boundary_adaptive(
    image,
    detection_box,
    initial_padding,
    predict,
    *,
    search_settings=SearchSettings(),
    acceptance_settings=BoundaryAcceptanceSettings(),
    reuse_preliminary=True,
    input_representation=None,
) -> BoundaryAdaptiveResult:
    """Run the complete boundary-first geometry pipeline on one screenshot.

    Predictor contract matches recognize_adaptive: RGB HWC uint8 -> activated
    nine channels, or (fields, actual model input). A predictor may expose
    predict_batch_compact(canvases, known_masks) to project phase and boundaries on device.
    Reuse compact preliminary outputs only for exact RGB and mask matches,
    assuming deterministic inference.
    The new observation always retains its own known mask and transform.

    Candidate and accepted GlobalGeometry edges are in screenshot coordinates.
    The initial plan and each search observation retain their own transforms;
    they are not interchangeable with legacy crop-relative GlobalResult.
    If coverage is insufficient, make one additional plan from the recovered
    physical rectangle and infer only tiles intersecting missing known area.
    Those tiles provide occupancy only, not new lattice or boundary votes.
    No recursive search, alternative rectangles, or preliminary lattice fallback.
    Remaining gaps cause rejection under the default coverage requirement.
    """
    if (not isinstance(search_settings, SearchSettings)
            or not isinstance(acceptance_settings, BoundaryAcceptanceSettings)
            or type(reuse_preliminary) is not bool):
        raise ValueError("invalid boundary recognition settings")
    start = perf_counter()
    search = search_boundary_lattice(
        image,
        detection_box,
        initial_padding,
        predict,
        search_settings,
        input_representation=input_representation,
        compact_phase=True,
    )
    search_ms = (perf_counter() - start) * 1000
    if search.termination != "accepted" or search.lattice is None or search.selected_scale is None:
        return BoundaryAdaptiveResult(
            status="search_unresolved",
            search=search,
            reasons=(search.termination,),
            search_ms=search_ms,
        )

    start = perf_counter()
    plan = prepare_boundary_observations(
        image,
        detection_box,
        scale=search.selected_scale,
        tile_size=search_settings.input_size,
    )
    preparation_ms = (perf_counter() - start) * 1000
    preliminary = search.selected_trial
    model_calls = reused = 0

    batch_predictor = getattr(predict, "predict_batch", None)
    compact_predictor = getattr(predict, "predict_batch_compact", None)
    old = preliminary.observation
    old_canvas = np.asarray(preliminary.prepared.image)

    def predict_final_batch(canvases, known_masks):
        nonlocal model_calls, reused
        outputs = [None] * len(canvases)
        missing = []
        for index, (canvas, mask) in enumerate(zip(canvases, known_masks)):
            if (reuse_preliminary and old.compact_prediction is not None
                    and np.array_equal(canvas, old_canvas)
                    and np.array_equal(mask, preliminary.prepared.known_mask)):
                reused += 1
                outputs[index] = old.compact_prediction
            else:
                missing.append(index)
        if missing:
            inputs = [canvases[index] for index in missing]
            masks = [known_masks[index] for index in missing]
            if callable(compact_predictor):
                predictions = list(compact_predictor(inputs, masks))
            else:
                if callable(batch_predictor) and len(inputs) > 1:
                    dense = list(batch_predictor(inputs))
                else:
                    dense = [predict(canvas) for canvas in inputs]
                if len(dense) != len(inputs):
                    raise ValueError("predictor must return one prediction per canvas")
                predictions = [
                    compact_from_fields(value[0] if isinstance(value, tuple) else value, mask)
                    for value, mask in zip(dense, masks)
                ]
            if len(predictions) != len(missing) or any(not isinstance(value, CompactPrediction) for value in predictions):
                raise ValueError("predictor must return one compact prediction per canvas")
            model_calls += len(missing)
            for index, prediction in zip(missing, predictions):
                outputs[index] = prediction
        return outputs

    start = perf_counter()
    observations = search_boundaries(
        image,
        plan,
        predict,
        scale=search.selected_scale,
        input_representation=input_representation,
        predict_compact_batch=predict_final_batch,
        reference_pitch=(search.lattice.pitch_x, search.lattice.pitch_y),
    )
    observation_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    lattice_evidence = estimate_compact_boundary_lattice(observations)
    lattice = lattice_evidence.lattice
    lattice_done = perf_counter()
    consensus = reconstruct_boundary_consensus(observations, lattice)
    candidate = _geometry(consensus.rectangle, lattice)
    consensus_done = perf_counter()
    occupancy = fuse_boundary_occupancy(observations) if candidate is not None else None
    fusion_done = perf_counter()
    validation = _validate(consensus, occupancy, acceptance_settings)
    validation_done = perf_counter()
    global_ms = (validation_done - start) * 1000
    decoding_timings = {
        "lattice": (lattice_done - start) * 1000,
        "boundary_consensus": (consensus_done - lattice_done) * 1000,
        "occupancy_fusion": (fusion_done - consensus_done) * 1000,
        "rectangle_validation": (validation_done - fusion_done) * 1000,
        **(lattice_evidence.timings_ms or {}),
    }

    coverage_ms = 0.0
    coverage_calls = 0
    if "insufficient_coverage" in validation.reasons and occupancy is not None:
        start = perf_counter()
        before = model_calls
        rectangle = consensus.rectangle.physical_box
        coverage_plan = prepare_boundary_observations(
            image,
            rectangle,
            scale=search.selected_scale,
            tile_size=search_settings.input_size,
        )
        tiles = tuple(
            tile for tile in coverage_plan.prepared.tiles if _intersects_gap(tile, rectangle, occupancy)
        )
        count = len(observations.observations)
        observations = extend_boundary_observations(
            observations,
            tiles,
            predict,
            input_representation=input_representation,
            predict_compact_batch=predict_final_batch,
        )
        coverage_calls = model_calls - before
        if len(observations.observations) > count:
            occupancy = fuse_boundary_occupancy(observations)
            validation = _validate(consensus, occupancy, acceptance_settings)
        coverage_ms = (perf_counter() - start) * 1000

    if validation.accepted:
        status = "accepted"
    elif lattice is None:
        status = "no_final_lattice"
    else:
        status = "rejected"
    return BoundaryAdaptiveResult(
        status=status,
        search=search,
        plan=plan,
        boundary_search=observations,
        lattice_evidence=lattice_evidence,
        occupancy_evidence=occupancy,
        validation=validation,
        candidate_geometry=candidate,
        reasons=validation.reasons,
        final_model_calls=model_calls,
        reused_predictions=reused,
        coverage_model_calls=coverage_calls,
        search_ms=search_ms,
        final_preparation_ms=preparation_ms,
        final_observation_ms=observation_ms,
        global_ms=global_ms,
        coverage_ms=coverage_ms,
        decoding_timings_ms=decoding_timings,
    )
