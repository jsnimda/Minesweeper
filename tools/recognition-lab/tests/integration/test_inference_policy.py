"""Exercise both plans through the offscreen Run All worker and retained views."""
import numpy as np
from PIL import Image
import pytest
import skia
import torch

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.diagnostics.performance_report import grid_workload
from recognition_lab.inspection.explorer import explorer_items
from recognition_lab.inspection.inspector import inspector_sections, property_report
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.viewer.rendering import draw
from tests.support.operations import deliver


BOX = (126, 126, 1098, 1098)


class TargetModel(torch.nn.Module):
    """Supply controlled logits to the real compact predictor."""

    def forward(self, inputs):
        fields = []
        for canvas in inputs:
            # The three starts on each axis (68, 420, 772) are multiples of four.
            x, y = (canvas[:2, 0, 0] * 255).round().int().tolist()
            local = PhaseGeometry(126, 126, 18, 18, BOX).transformed(1, 1, -4*x, -4*y)
            fields.append(phase_targets((384, 384), local)[0])
        values = torch.from_numpy(np.stack(fields))
        return torch.cat((values[:, :4].clamp(-.999, .999).atanh(),
                          values[:, 4:].logit(eps=1e-5)), dim=1)


@pytest.mark.parametrize('policy, label, count', [
    ('full_tiles', 'Full tiles', 9), ('sparse_tiles', 'Sparse tiles (5-point)', 5),
])
def test_run_all_captures_policy_and_draws_only_planned_tiles(app, isolate_window_project_root, policy, label, count):
    window = MainWindow()
    controls = window.model_controls
    controls.device.setCurrentText('cpu')
    controls.batch_size.setValue(3)
    selector = controls.inference_policy
    selector.setCurrentIndex(selector.findData(policy))
    assert window.app_settings.value('models/inference_policy') == policy
    pixels = np.zeros((1200, 1200, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(1200) // 4
    pixels[:, :, 1] = np.arange(1200)[:, None] // 4
    window.set_frame(Frame(np.array(Image.fromarray(pixels)), None, 'controlled'))
    pipeline = window.pipeline
    pipeline.yolo, pipeline.yolo_id = object(), 1
    pipeline.phase, pipeline.phase_id = TargetModel(), 2
    pipeline.detect = lambda image, settings: RecognitionResult(
        [Detection('grid', .9, BOX)], detection_provenance=DetectionProvenance('cpu', 'cpu', '/d', 1, 1280, .25))
    window.update_action_states()
    window.actions['all'].trigger()
    try:
        assert window.operations.active and not selector.isEnabled()
        # Programmatically change pending settings after the worker has its snapshot.
        selector.setCurrentIndex(1 - selector.currentIndex())
    finally:
        deliver(app, window.operations)
    assert selector.isEnabled()
    result = window.session.result
    assert result.job_scope == 'all' and result.geometry_provenance.inference_policy == policy
    grid, = result.grids
    assert grid.compact_result.accepted and grid.compact_result.inference_policy == policy
    assert grid.diagnostics['initial tiles'] == count
    work = grid_workload(grid)
    assert work.preliminary_inputs == work.preliminary_reuse == 1
    assert work.initial_unique == work.inputs == count and work.retry_unique == 0
    assert work.passes == (4 if count == 9 else 3) and work.payload > 0
    report = window.diagnostics_panel.performance.toPlainText()
    assert f'Geometry inference method: {label}' in report
    assert f'Actual model inputs: {count}' in report
    assert f'Compact host output (accounted): {work.payload:,} B' in report
    assert 'Geometry wall' in report and 'Exact preliminary prediction reuses: 1' in report
    snapshot = window.session.selection.snapshot
    groups = {item.identity.kind: item for item in explorer_items(snapshot)[0].children[0].children[0].children}
    assert len(groups['preliminary'].children) == 1
    assert len(groups['observations'].children) == count
    plan = groups['plan']
    info = property_report(inspector_sections(snapshot, plan.identity))
    assert label in info
    if count == 5:
        assert '5 initial · full layout 3 × 3' in plan.summary
        assert 'Reference full layout (columns, rows): 3, 3' in info
        assert 'Tile 2 expected sides: None' in info and 'Tile 0 expected sides: left, top' in info
        assert 'Tile 2 bounds (screenshot px): 420.0, 420.0, 804.0, 804.0' in info
    else:
        assert plan.summary == '3 × 3 tiles' and 'Layout (columns, rows): 3, 3' in info

    surface = skia.Surface(1200, 1200)
    canvas = surface.getCanvas()
    canvas.clear(0)
    draw(canvas, result, {'tiles': True}, dpr=1.)
    alpha = surface.makeImageSnapshot().toarray()[:, :, 3]
    assert alpha[200, 68] and alpha[600, 420]  # Corner and center.
    assert bool(alpha[200, 420]) == (count == 9)  # Top-middle only in full coverage.
