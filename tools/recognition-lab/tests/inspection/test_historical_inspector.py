"""Compare the property paths for Live selections and their recorded values."""
from dataclasses import replace
from types import SimpleNamespace

from PIL import Image
import numpy as np

from recognition_lab.capture.frame import Frame
from recognition_lab.history.result_snapshots import numeric_result_snapshot
from recognition_lab.history.visualization import HistoricalVisualization, RecordedGeometry
from recognition_lab.inspection.cell_inspection import cell_details
from recognition_lab.inspection.historical_recognition import HistoricalRecognition
from recognition_lab.inspection.inspector import inspector_sections
from recognition_lab.inspection.inspector_controller import inspection_content
from recognition_lab.inspection.numeric_inspection import numeric_section
from recognition_lab.recognition.results import Detection
from recognition_lab.recognition.state import RecognitionSelection
from tests.integration.test_numeric_inspection import result_for
from tests.support.cells import board, grids_result, recognition


def properties(section):
    return {prop.name: prop.value for prop in section.properties}


def test_recorded_numeric_and_group_sections_use_the_original_detections():
    source = grids_result(board())
    source.detections[1] = replace(source.detections[1], box=(0., 12., 8., 16.))
    source.detections.append(Detection('mine_counter', .625, (8., 12., 16., 16.)))
    results = tuple(result_for(Image.new('RGB', (2, 1)), source, index, text, Image.new('RGB', (4, 2)))
                    for index, text in ((1, '-007'), (2, '')))
    for result in results:
        result.inference.frame_path = (0,)
    expected = tuple(numeric_section(result) for result in results)
    recorded = HistoricalVisualization(
        detections=tuple(source.detections), detection_artifact='detections',
        numeric_results=tuple((f'numeric-{r.detection_index}', numeric_result_snapshot(r)) for r in results),
    )
    historical = HistoricalRecognition(recorded, 'image', None, lambda: None)
    state = RecognitionSelection()
    state.replace(source)
    group = historical.items[0].children[0].identity
    historical.select(group)
    sections, _ = inspection_content(SimpleNamespace(selection=state, frame=None),
                                     SimpleNamespace(numeric=None), group)
    assert historical.sections('record')[1:] == sections
    live_detections = {r.detection_index: inspector_sections(
        state.snapshot, state.snapshot.detection_id(r.detection_index))[0] for r in results}
    source.detections[1] = replace(source.detections[1], confidence=.123)
    state.replace(grids_result(board(offset=20)))
    for result, live in zip(results, expected, strict=True):
        index = result.detection_index
        detection = historical.detection_id(index)
        numeric, = historical.node(detection).children
        for identity, artifact_label in ((detection, 'Numeric artifact'), (numeric.id, 'Result artifact')):
            historical.select(identity)
            provenance, info, number, recorded_number = historical.sections('record')
            assert properties(recorded_number) == {'Value': '-7' if index == 1 else 'Unavailable'}
            assert info == live_detections[index]
            assert properties(provenance)[artifact_label] == f'numeric-{index}'
            assert properties(provenance)['Image artifact'] == 'image'
            assert number.title == live.title
            assert [p.name for p in number.properties] == [p.name for p in live.properties]
            missing = {'Numeric checkpoint', 'Checkpoint SHA-256', 'Checkpoint epoch',
                       'Execution device', 'Recognition duration (ms)'}
            assert properties(number) == {
                p.name: 'Unavailable' if p.name in missing else p.value for p in live.properties
            }


def test_geometry_and_cell_sections_use_recorded_grid_values():
    first, second = board(), board(offset=10)
    source = grids_result(first, second)
    for grid in source.grids:
        candidate = grid.compact_result.candidate_geometry
        offset = grid.detection_index * 10
        candidate.x_indices, candidate.y_indices = (1, 4), (-1, 1)
        candidate.x_edges = np.array([offset + 4., offset + 6., offset + 8., offset + 10.])
        candidate.y_edges = np.array([1., 4., 7.])
        grid.compact_result.final_lattice = SimpleNamespace(
            origin_x=offset + 2., origin_y=4., pitch_x=2., pitch_y=3.)
    source.grids[1].crop = replace(source.grids[1].crop, clipped=True)
    source.grids[0].compact_result.status = 'rejected'
    source.grids[0].compact_result.accepted = False
    source.grids[0].compact_result.reasons = ('test rejection',)
    frame = Frame(np.zeros((20, 30, 3), dtype=np.uint8), None, 'test')
    first, second = (recognition(frame.image, source, grid, prediction)
                     for grid, prediction in zip(source.grids, (first, second), strict=True))
    second.board.visible_probabilities[0, 0, 0] = .75
    second.board.visible_probabilities[0, 1, 0] = .99  # Invalid extraction.
    result = HistoricalVisualization(
        detections=tuple(source.detections), detection_artifact='detections', geometry_artifact='geometry',
        grids=tuple(RecordedGeometry(grid, grid.detection_index) for grid in source.grids),
        cell_results=(('cells-2', second.publish(frame)),),
    )
    historical = HistoricalRecognition(result, 'image', None, lambda: None)
    live = RecognitionSelection()
    live.replace(source)
    for index, grid in enumerate(source.grids):
        geometry = historical.geometry_id(index)
        lattice = historical.node(geometry).children[0].id
        expected = inspector_sections(live.snapshot, live.snapshot.id_for_grid(grid))[0]
        for identity in (geometry, lattice):
            historical.select(identity)
            provenance, compact, consensus, left, right, top, bottom, recorded_geometry = (
                historical.sections('record'))
            crop = grid.crop
            assert properties(recorded_geometry) == {
                'Crop box (px)': ', '.join(map(str, crop.box)),
                'Crop clipped': 'Yes' if index == 1 else 'No',
                'X boundaries (px)': repr(tuple(map(float, grid.candidate_edges[0]))),
                'Y boundaries (px)': repr(tuple(map(float, grid.candidate_edges[1]))),
            }
            assert properties(provenance)['Stored detection index (zero-based)'] == str(index)
            assert compact.title == expected.title
            assert [p.name for p in compact.properties] == [p.name for p in expected.properties]
            missing = {'Physical box (px)', 'Selected scale', 'Search termination'}
            assert properties(compact) == {
                p.name: 'Unavailable' if p.name in missing else p.value for p in expected.properties
            }
            assert properties(consensus)['Total disagreement (cells)'] == 'Unavailable'
            assert [properties(side)['Index'] for side in (left, right, top, bottom)] == ['1', '4', '-1', '1']
            assert properties(left)['Position (px)'] == 'Unavailable'

    cell = historical.node(historical.geometry_id(1)).children[1].id
    historical.select(cell)
    provenance, summary, compact, *_ = historical.sections('record')
    assert properties(provenance)['Result artifact'] == 'cells-2'
    assert properties(provenance)['Geometry artifact'] == 'geometry'
    assert properties(provenance)['Model load ID'] == '3'
    assert properties(summary) == {
        'Rows': '2', 'Columns': '3', 'Valid extractions': '5',
        'Result': 'Recognized 2 × 3: 5 valid, 1 invalid',
    }
    assert properties(compact)['Origin X (px)'] == '12.0'
    assert properties(historical.sections('record')[-1]) == {
        'Detection index (zero-based)': '1',
        'Minimum confidence': '0.5', 'Maximum confidence': '0.75',
    }

    invalid_board = board(offset=10)
    invalid_board.extraction_valid[:] = False
    invalid = recognition(frame.image, source, source.grids[1], invalid_board).publish(frame)
    historical = HistoricalRecognition(replace(result, cell_results=(('cells-2', invalid),)),
                                       'image', cell, lambda: None)
    _, summary, *_, supplemental = historical.sections('record')
    assert properties(summary)['Result'] == 'Recognized 2 × 3: 0 valid, 6 invalid'
    assert properties(supplemental)['Minimum confidence'] == 'Unavailable'
    assert properties(supplemental)['Maximum confidence'] == 'Unavailable'


def test_cell_predictions_match_live_and_invalid_slots_have_no_predictions():
    prediction = board()
    source = grids_result(prediction)
    frame = Frame(np.zeros((20, 20, 3), dtype=np.uint8), None, 'test')
    original = recognition(frame.image, source, source.grids[0], prediction).publish(frame)
    for selected in ((0, 0), (0, 1)):
        recorded = cell_details(original.board, selected)
        live = cell_details(prediction, selected)
        assert recorded.prediction == live.prediction
        np.testing.assert_array_equal(recorded.patch, live.patch)
        assert not recorded.patch.flags.writeable
        assert np.shares_memory(recorded.patch, prediction.cell_images)
    assert recorded.prediction is recorded.visible is recorded.confidence is None
