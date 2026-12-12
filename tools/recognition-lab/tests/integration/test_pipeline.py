from pathlib import Path
import pytest
from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.results import RecognitionResult, GeometryResult, Crop


def test_missing_models():
    pipeline = Pipeline()
    with pytest.raises(FileNotFoundError): pipeline.load_yolo(Path('/missing/yolo.pt'))
    with pytest.raises(FileNotFoundError): pipeline.load_phase(Path('/missing/phase.pt'))


def test_geometry_requires_phase_checkpoint():
    pipeline = Pipeline()
    with pytest.raises(RuntimeError, match='PhaseGridUNet'):
        pipeline.geometry(None, RecognitionResult(), Settings())


def test_empty_detection_result():
    result = RecognitionResult()
    assert not result.detections and not result.grids


def test_only_validated_geometry_is_exposed():
    from types import SimpleNamespace
    import numpy as np
    edges = (np.array([1., 2., 3.]), np.array([4., 5.]))
    grid = GeometryResult(0, Crop((0, 0, 8, 8), False),
                          SimpleNamespace(accepted=False, candidate_geometry=SimpleNamespace(x_edges=edges[0], y_edges=edges[1])))
    assert grid.accepted_geometry is None
    grid.compact_result.accepted = True
    assert grid.accepted_geometry[0] is edges[0]
    assert grid.accepted_geometry[1] is edges[1]
    grid.compact_result.candidate_geometry = None
    assert grid.candidate_edges is None and grid.accepted_geometry is None


def test_compact_overlay_accepts_validated_edges():
    from types import SimpleNamespace
    import numpy as np
    import skia
    from recognition_lab.viewer.rendering import draw
    edges = np.array([12., 20., 28.])
    compact = SimpleNamespace(status='accepted', accepted=True, boundary_search=None,
                              candidate_geometry=SimpleNamespace(x_edges=edges, y_edges=edges))
    grid = GeometryResult(0, Crop((0, 0, 40, 40), False), compact)
    surface = skia.Surface(40, 40)
    draw(surface.getCanvas(), RecognitionResult(grids=[grid]),
         {'boundaries': True, 'centers': True})


def test_compact_overlay_uses_each_observation_source_transform():
    from types import SimpleNamespace
    from PIL import Image
    from grid_geometry.recognition.observation_planning import prepare_observations
    from recognition_lab.viewer.rendering import draw

    image = Image.new('RGB', (200, 200))
    first = prepare_observations(image, (-10, 20, 70, 100), scale=.5, tile_size=(40, 40)).tiles[0]
    second = prepare_observations(image, (60, 80, 140, 160), scale=.5, tile_size=(40, 40)).tiles[0]
    compact = SimpleNamespace(status='rejected', accepted=False, candidate_geometry=None,
                              boundary_search=SimpleNamespace(initial_indices=(0,), observations=[
                                  SimpleNamespace(prepared=first), SimpleNamespace(prepared=second)]))
    grid = GeometryResult(0, Crop((-10, 20, 70, 100), True), compact)

    class Canvas:
        def __init__(self): self.rectangles = []; self.colors = []
        def drawRect(self, rect, paint):
            self.rectangles.append((rect.left(), rect.top(), rect.right(), rect.bottom()))
            self.colors.append(paint.getColor())

    from recognition_lab.inspection.observation_view import INITIAL_COLOR, RETRY_COLOR
    result = RecognitionResult(grids=[grid])
    canvas = Canvas()
    draw(canvas, result, {'tiles': True})
    assert canvas.rectangles == [(-10, 20, 70, 100), (60, 80, 140, 160)]
    assert canvas.colors == [INITIAL_COLOR, RETRY_COLOR]
    canvas = Canvas()
    draw(canvas, result, {'tiles': True, 'initial_tiles': False})
    assert canvas.rectangles == [(60, 80, 140, 160)]
    canvas = Canvas()
    draw(canvas, result, {'tiles': True, 'retry_tiles': False})
    assert canvas.rectangles == [(-10, 20, 70, 100)]
