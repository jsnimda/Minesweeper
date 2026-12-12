from types import SimpleNamespace

from PIL import Image

from recognition_lab.capture.screen import Frame
from recognition_lab.recognition.results import DesktopMapping, Detection, RecognitionResult
from recognition_lab.recognition.session import RecognitionSession


def revisions(state):
    return state.cell_revision, state.dense_revision, state.numeric_revision, state.selection_revision


def test_empty_session_and_repeated_frame_replacement():
    session = RecognitionSession()
    state = session.selection
    assert session.frame is session.result is state.snapshot is state.selected is None
    assert session.generation == 0 and revisions(state) == (0, 0, 0, 0)
    image = Image.new('RGB', (32, 24))
    mapping = DesktopMapping(-12.5, 7.25, 16, 12, 32, 24)
    frame = Frame(image, mapping, 'capture diagnostics')
    for generation in (1, 2):
        session.replace_frame(frame)
        assert session.generation == generation
        assert session.frame is frame and session.frame.image is image
        assert session.frame.mapping is mapping and session.frame.diagnostics == 'capture diagnostics'
        assert session.selection is state
        assert revisions(state) == (generation, generation, generation, 0)


def test_replacement_invalidates_pending_jobs_before_hiding_and_clears_derived_state():
    session = RecognitionSession()
    previous = Frame(Image.new('RGB', (12, 12)), None, 'first')
    session.replace_frame(previous)
    state = session.selection
    result = RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))])
    state.replace(result)
    state.select(state.snapshot.detection_id(0))
    assert session.result is result
    state.cell_result = SimpleNamespace(board=SimpleNamespace(rows=1, columns=1))
    assert state.select_cell(0, 0)
    state.cell_status = 'ready'
    state.dense_prediction = object()
    state.numeric_results[1] = object()
    state.numeric_status = 'completed'
    cells, dense, numeric, selected = revisions(state)
    seen = []
    frame = Frame(Image.new('RGB', (20, 20)), None, 'second')
    session.replace_frame(frame, before_replace=lambda: seen.append((session.generation, session.frame, session.result)))
    assert seen == [(2, previous, result)]
    assert session.frame is frame and session.generation == 2
    assert session.result is state.snapshot is state.selected is None
    assert state.cell_result is state.selected_cell is state.dense_prediction is None
    assert state.cell_status == 'No cell recognition result.'
    assert not state.numeric_results and state.numeric_status == 'not_attempted'
    assert revisions(state) == (cells + 1, dense + 1, numeric + 1, selected)
