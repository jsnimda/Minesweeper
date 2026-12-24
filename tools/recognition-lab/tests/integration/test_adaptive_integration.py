"""Recognition Lab uses the shared compact predictor and source-space results."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from grid_geometry.recognition import boundary_recognition
from grid_geometry.recognition.adaptive_search import (PreliminaryPhaseObservation, SearchResult, SearchTrial)
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
from grid_geometry.recognition.predictor import ModelPredictor
from recognition_lab.capture.frame import Frame
from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.recognition.state import ResultSnapshot
from recognition_lab.inspection.inspector import inspector_sections


class Model(torch.nn.Module):
    def forward(self, tensor):
        assert not torch.is_grad_enabled()
        assert not self.training
        assert tensor.shape == (1, 3, 384, 384)
        assert tensor[0, 0, 0, 0].item() == pytest.approx(32 / 255)
        return tensor.new_zeros((1, 9, 384, 384))


@pytest.mark.parametrize("policy", ["full_tiles", "sparse_tiles"])
@pytest.mark.parametrize("run_all", [False, True])
def test_pipeline_calls_shared_recognizer_for_grid_detections(monkeypatch, policy, run_all):
    calls = []

    def recognize(image, box, padding, predict, *, inference_policy, trace=None):
        assert inference_policy == policy
        assert isinstance(predict, ModelPredictor)
        assert predict.batch_size == 4
        assert padding == 0
        assert image.mode == "RGB"
        canvas = np.full((384, 384, 3), (32, 128, 255), dtype=np.uint8)
        mask = np.ones((384, 384), dtype=bool)
        (compact,) = predict((canvas,), (mask,))
        assert compact.phase.x.shape == (384,)
        assert compact.occupancy_statistics.shape == (5,)
        assert predict.calls == predict.forward_passes == 1
        assert predict.prediction_payload_bytes < 50 * 1024
        tile, = prepare_observations(image, (0, 0, 100, 100)).tiles
        trial = SearchTrial(0, 1., (0, 0, 100, 100), True, tile,
                            PreliminaryPhaseObservation(None, (0, 0, 100, 100), compact), 0., 0.)
        result = BoundaryAdaptiveResult(
            status="search_unresolved",
            search=SearchResult((0, 0, 100, 100), (trial,), "trial_limit"),
            reasons=("trial_limit",),
            inference_policy=inference_policy,
        )
        calls.append((box, result))
        return result

    monkeypatch.setattr(boundary_recognition, "recognize_boundary_adaptive", recognize)
    pipeline = Pipeline()
    pipeline.phase = Model()
    image = Image.new("RGBA", (200, 200), (32, 128, 255, 255))
    detections = [
        Detection("grid", .9, (1.5, 2., 90., 90.)),
        Detection("timer", .5, (0, 0, 3, 3)),
        Detection("grid", .8, (4., 5., 95., 95.)),
    ]
    previous = RecognitionResult(detections)
    settings = Settings(device="cpu", batch_size=4, inference_policy=policy)
    if run_all:
        pipeline.phase_id = 2
        pipeline.detect = lambda source, options: previous
        result = pipeline.run_all(image, settings, pipeline.model_ids()).result
    else:
        result = pipeline.geometry(image, previous, settings)
    forward = [span for span in result.execution_trace.spans if span.passes == 1]
    assert len(forward) == 2 and all(span.inputs == 1 for span in forward)
    assert result.execution_trace.root.name == ('Run All' if run_all else 'Geometry API')
    assert not previous.grids
    assert [grid.detection_index for grid in result.grids] == [0, 2]
    assert [box for box, _ in calls] == [detections[0].box, detections[2].box]
    assert result.geometry_provenance.batch_size == 4
    assert result.geometry_provenance.inference_policy == policy
    frame = Frame(np.array(image.convert('RGB')), None, {})
    evidence = result.publish_geometry(frame)
    assert evidence.grids is result.grids
    for grid, (_, compact) in zip(result.grids, calls):
        assert grid.diagnostics["inference policy"] == policy
        assert grid.compact_result is compact
        assert grid.accepted_geometry is None
        assert grid.candidate_edges is None
        assert grid.diagnostics["inference inputs"] == 1
        assert grid.compact_result.status == "search_unresolved"
        trial, = grid.compact_result.search.trials
        assert not trial.prepared.known_mask.flags.writeable
        assert trial.prepared.image.readonly
        prediction = trial.observation.compact_prediction
        assert not prediction.phase.x.flags.writeable
        assert all(not boundary.flags.writeable and boundary.size < 384 * 384 for boundary in prediction.boundaries)
        assert not prediction.occupancy_statistics.flags.writeable


@pytest.mark.parametrize("accepted", [False, True])
def test_candidate_edges_and_acceptance_are_not_transformed(monkeypatch, accepted):
    # The returned geometry is already in screenshot coordinates, including
    # fractional coordinates and a plan extending beyond the image.
    geometry = SimpleNamespace(
        x_edges=np.array([101.25, 113.5, 125.75]),
        y_edges=np.array([22.5, 35.75]),
        rows=1,
        columns=2,
    )
    consensus = SimpleNamespace(rectangle=None, total_disagreement=0 if accepted else 1, sides={})
    adaptive = BoundaryAdaptiveResult(
        status="accepted" if accepted else "rejected",
        search=SearchResult((-10, 20, 180, 100), (), "accepted", .5),
        candidate_geometry=geometry,
        validation=SimpleNamespace(consensus=consensus),
        reasons=() if accepted else ("boundary_disagreement",),
    )
    monkeypatch.setattr(boundary_recognition, "recognize_boundary_adaptive", lambda *a, **k: adaptive)
    pipeline = Pipeline()
    pipeline.phase = Model()
    result = pipeline.geometry(
        Image.new("RGB", (200, 200)),
        RecognitionResult([Detection("grid", .9, (100, 20, 130, 80))]),
        Settings(device="cpu"),
    )
    grid = result.grids[0]
    assert grid.compact_result is adaptive and grid.crop.clipped
    assert grid.candidate_edges[0] is geometry.x_edges
    assert grid.candidate_edges[1] is geometry.y_edges
    assert (grid.accepted_geometry is not None) == accepted
    if accepted:
        assert grid.accepted_geometry[0] is geometry.x_edges
        assert grid.accepted_geometry[1] is geometry.y_edges
    snapshot = ResultSnapshot(result)
    sections = inspector_sections(snapshot, snapshot.roots[0].children[0].id)
    props = {p.name: p.value for p in sections[0].properties}
    assert props["Coordinate space"] == "Screenshot pixels"
    assert props["Accepted"] == ("Yes" if accepted else "No")
    assert props["Rows"] == "1" and props["Columns"] == "2"


def test_shared_recognition_errors_propagate(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("model failure")

    monkeypatch.setattr(boundary_recognition, "recognize_boundary_adaptive", fail)
    pipeline = Pipeline()
    pipeline.phase = Model()
    previous = RecognitionResult([Detection("grid", 1., (0, 0, 10, 10))])
    with pytest.raises(RuntimeError, match="model failure"):
        pipeline.geometry(Image.new("RGB", (20, 20)), previous, Settings(device="cpu"))
    assert not previous.grids
