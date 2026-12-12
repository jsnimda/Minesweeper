"""Boundary-first adaptive recognition in screenshot coordinates.

The detector initializes scale selection and tile planning only. Subsequent
boundary searches and consensus use compact model evidence. Keep
this entry point independent of the legacy crop-relative GlobalResult.
"""
from dataclasses import dataclass
from time import perf_counter
from contextlib import nullcontext

import numpy as np

from .adaptive_search import SearchResult, SearchSettings, SourceLattice
from .boundary_consensus import reconstruct_boundary_consensus
from .boundary_evidence import (
    BoundaryLatticeEvidence,
    estimate_compact_boundary_lattice,
)
from .boundary_planning import (
    BoundaryTilePlan,
    prepare_boundary_observations,
    search_boundary_lattice,
)
from .boundary_search import BoundarySearchResult, search_boundaries
from .boundary_validation import (
    BoundaryGeometrySettings,
    BoundaryValidationResult,
    validate_boundary_geometry,
)
from .geometry_result import GlobalGeometry
from .inference_policy import FULL_TILES, validate_inference_policy
from .phase_evidence import CompactPrediction


@dataclass(frozen=True)
class BoundaryAdaptiveResult:
    status: str
    search: SearchResult
    plan: BoundaryTilePlan | None = None
    boundary_search: BoundarySearchResult | None = None
    lattice_evidence: BoundaryLatticeEvidence | None = None
    validation: BoundaryValidationResult | None = None
    candidate_geometry: GlobalGeometry | None = None
    reasons: tuple[str, ...] = ()
    final_model_calls: int = 0
    reused_predictions: int = 0
    search_ms: float = 0.0
    final_preparation_ms: float = 0.0
    final_observation_ms: float = 0.0
    global_ms: float = 0.0
    decoding_timings_ms: dict | None = None
    inference_policy: str = FULL_TILES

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


def recognize_boundary_adaptive(
    image,
    detection_box,
    initial_padding,
    predict,
    *,
    search_settings=SearchSettings(),
    acceptance_settings=BoundaryGeometrySettings(),
    reuse_preliminary=True,
    inference_policy=FULL_TILES,
    trace=None,
) -> BoundaryAdaptiveResult:
    """Run the complete boundary-first geometry pipeline on one screenshot.

    Predictor contract: ordered RGB HWC uint8 canvases and boolean known
    masks -> one CompactPrediction per canvas in the same order.
    Reuse compact preliminary outputs only for exact RGB and mask matches,
    assuming deterministic inference.
    The new observation always retains its own known mask and transform.

    Candidate and accepted GlobalGeometry edges are in screenshot coordinates.
    The initial plan and each search observation retain their own transforms;
    they are not interchangeable with legacy crop-relative GlobalResult.
    Acceptance requires reliable lattice and boundary consensus, not full
    spatial coverage. No dense occupancy fusion or coverage repair is run.
    No recursive search, alternative rectangles, or preliminary lattice fallback.
    Optional trace(name, **metadata) returns a context manager for host spans.
    It does not change synchronization or inference decisions.
    """
    trace = trace if trace is not None else lambda *args, **kwargs: nullcontext()
    validate_inference_policy(inference_policy)
    if (not isinstance(search_settings, SearchSettings)
            or not isinstance(acceptance_settings, BoundaryGeometrySettings)
            or type(reuse_preliminary) is not bool):
        raise ValueError("invalid boundary recognition settings")
    start = perf_counter()
    with trace('Preliminary search'):
        search = search_boundary_lattice(
            image,
            detection_box,
            initial_padding,
            predict,
            search_settings,
        )
    search_ms = (perf_counter() - start) * 1000
    if search.termination != "accepted" or search.lattice is None or search.selected_scale is None:
        return BoundaryAdaptiveResult(
            status="search_unresolved",
            inference_policy=inference_policy,
            search=search,
            reasons=(search.termination,),
            search_ms=search_ms,
        )

    start = perf_counter()
    with trace('Initial preparation'):
        plan = prepare_boundary_observations(
            image,
            detection_box,
            scale=search.selected_scale,
            tile_size=search_settings.input_size,
            inference_policy=inference_policy,
        )
    preparation_ms = (perf_counter() - start) * 1000
    preliminary = search.selected_trial
    model_calls = reused = 0

    old = preliminary.observation
    old_canvas = np.asarray(preliminary.prepared.image)

    def predict_final_batch(canvases, known_masks):
        nonlocal model_calls, reused
        outputs = [None] * len(canvases)
        missing = []
        for index, (canvas, mask) in enumerate(zip(canvases, known_masks)):
            if (reuse_preliminary
                    and np.array_equal(canvas, old_canvas)
                    and np.array_equal(mask, preliminary.prepared.known_mask)):
                reused += 1
                outputs[index] = old.compact_prediction
            else:
                missing.append(index)
        if missing:
            inputs = [canvases[index] for index in missing]
            masks = [known_masks[index] for index in missing]
            predictions = list(predict(inputs, masks))
            if len(predictions) != len(missing) or any(not isinstance(value, CompactPrediction) for value in predictions):
                raise ValueError("predictor must return one compact prediction per canvas")
            model_calls += len(missing)
            for index, prediction in zip(missing, predictions):
                outputs[index] = prediction
        return outputs

    start = perf_counter()
    with trace('Final inference and boundary search'):
        observations = search_boundaries(
            image,
            plan,
            predict_final_batch,
            scale=search.selected_scale,
            reference_pitch=(search.lattice.pitch_x, search.lattice.pitch_y),
        )
    observation_ms = (perf_counter() - start) * 1000
    with trace("Global decoding"):
        start = perf_counter()
        with trace('Global lattice'):
            lattice_evidence = estimate_compact_boundary_lattice(observations)
            lattice = lattice_evidence.lattice
        lattice_done = perf_counter()
        with trace('Boundary consensus and candidate geometry'):
            consensus = reconstruct_boundary_consensus(observations, lattice)
            candidate = _geometry(consensus.rectangle, lattice)
        consensus_done = perf_counter()
        with trace('Rectangle validation'):
            validation = validate_boundary_geometry(consensus, settings=acceptance_settings)
        validation_done = perf_counter()
        global_ms = (validation_done - start) * 1000
    decoding_timings = {
        "lattice": (lattice_done - start) * 1000,
        "boundary_consensus": (consensus_done - lattice_done) * 1000,
        "rectangle_validation": (validation_done - consensus_done) * 1000,
        **(lattice_evidence.timings_ms or {}),
    }

    if validation.accepted:
        status = "accepted"
    elif lattice is None:
        status = "no_final_lattice"
    else:
        status = "rejected"
    return BoundaryAdaptiveResult(
        status=status,
        inference_policy=inference_policy,
        search=search,
        plan=plan,
        boundary_search=observations,
        lattice_evidence=lattice_evidence,
        validation=validation,
        candidate_geometry=candidate,
        reasons=validation.reasons,
        final_model_calls=model_calls,
        reused_predictions=reused,
        search_ms=search_ms,
        final_preparation_ms=preparation_ms,
        final_observation_ms=observation_ms,
        global_ms=global_ms,
        decoding_timings_ms=decoding_timings,
    )
