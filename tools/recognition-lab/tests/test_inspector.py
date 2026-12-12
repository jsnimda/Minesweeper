from recognition_lab.inspection.inspector import inspector_sections, property_report
from recognition_lab.recognition.state import RecognitionSelection, ResultId
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


def values(sections):
    return {section.title: {prop.name: prop.value for prop in section.properties} for section in sections}


def sample():
    grid = GeometryResult(0, Crop((1, 2, 31, 42), False), None)
    return RecognitionResult([Detection('grid', .9876543210987654, (1.125, 2.25, 30.5, 40.75))], [grid])


def test_detection_properties_and_precision():
    state = RecognitionSelection(); state.replace(sample())
    section = values(inspector_sections(state.snapshot, state.snapshot.roots[0].id))['Detection']
    assert section['Class'] == 'grid' and section['Class ID'] == 'Unavailable'
    assert section['Detection index (zero-based)'] == '0'
    assert section['Confidence'] == repr(state.snapshot.result.detections[0].confidence)
    assert section['Left (px)'] == '1.125' and section['Width (px)'] == '29.375'
    assert section['Coordinate space'] == 'Screenshot pixels'


def test_invalid_and_obsolete_identity_and_unassociated_geometry():
    state = RecognitionSelection(); assert inspector_sections(None, None) == ()
    result = sample(); result.grids[0].detection_index = 5
    state.replace(result)
    old = state.snapshot.roots[1].id
    section = values(inspector_sections(state.snapshot, old))['Geometry result']
    assert section['Originating detection index (zero-based)'] == 'Unavailable'
    assert section['Stored detection index (zero-based)'] == '5'
    assert inspector_sections(state.snapshot, ResultId(object(), 'geometry', 0)) == ()
    state.replace(sample())
    assert inspector_sections(state.snapshot, old) == ()
    assert property_report(()) == ''
