from types import SimpleNamespace

from recognition_lab.recognition_state import RecognitionSelection
from recognition_lab.results import Crop, Detection, GeometryResult, RecognitionResult


def test_result_tree_updates_the_authoritative_selection():
    from recognition_lab.ui import MainWindow
    from recognition_lab.results import CompactGeometryValidation

    compact = SimpleNamespace(
        status="rejected",
        accepted=False,
        candidate_geometry=None,
        final_lattice=None,
        reasons=("boundary_disagreement",),
    )
    grid = GeometryResult(
        detection_index=0,
        crop=Crop((0, 0, 30, 30), False),
        heatmaps=None,
        heatmap_transform=None,
        decoding=None,
        validation=CompactGeometryValidation(compact),
        hypotheses=[],
        compact_result=compact,
    )
    result = RecognitionResult([Detection("grid", 1.0, (0, 0, 30, 30))], [grid])
    state = RecognitionSelection()
    state.replace(result)
    geometry = state.snapshot.roots[0].children[0]
    validation = geometry.children[0]
    assert validation.id.kind == "validation"
    calls = []
    window = SimpleNamespace(
        recognition=state,
        show_diagnostics=lambda: calls.append("diagnostics"),
        redraw=lambda: calls.append("redraw"),
        update_empty_states=lambda: calls.append("empty"),
        update_action_states=lambda: calls.append("actions"),
    )
    item = SimpleNamespace(data=lambda column, role: validation.id)
    MainWindow.selection_changed(window, item, None)
    assert state.selected == validation.id
    assert state.resolve() is grid.validation
    assert state.grid() is grid
    assert calls == ["diagnostics", "redraw", "empty", "actions"]

    MainWindow.selection_changed(window, None, item)
    assert state.selected is None and state.grid() is None
    assert calls == ["diagnostics", "redraw", "empty", "actions"] * 2

    state.replace(result)
    MainWindow.selection_changed(window, item, None)
    assert state.selected is None
    assert calls == ["diagnostics", "redraw", "empty", "actions"] * 3
