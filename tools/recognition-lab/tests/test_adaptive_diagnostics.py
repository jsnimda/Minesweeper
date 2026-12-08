from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from grid_geometry.recognition.adaptive_recognition import AdaptiveResult
from grid_geometry.recognition.adaptive_search import SearchResult, SearchTrial, SourceLattice
from grid_geometry.recognition.observation_planning import prepare_observations, observation_from_prepared
from recognition_lab.explorer import explorer_items
from recognition_lab.inspector import inspector_sections
from recognition_lab.provenance import geometry_setting_labels, stage_mismatches, GeometryProvenance
from recognition_lab.pipeline import Settings
from recognition_lab.recognition_state import RecognitionSelection
from recognition_lab.rendering import adaptive_overlay_rectangles
from recognition_lab.results import Crop, Detection, GeometryResult, RecognitionResult


def make_snapshot(*, unresolved=False):
    image = Image.new('RGB', (300, 200))
    preliminary = prepare_observations(image, (-10, -5, 200, 150), scale=.5).tiles[0]
    observation = observation_from_prepared(preliminary, np.zeros((9, 384, 384)))
    trials = (SearchTrial(0, .5, preliminary.requested_box, True, preliminary, observation, 1.23456789, 2.3456789),)
    lattice = None if unresolved else SourceLattice(2.123456789, 3.25, 12.123456789, 14.5)
    search = SearchResult(preliminary.requested_box, trials, 'trial_limit' if unresolved else 'accepted',
                          None if unresolved else .5, lattice)
    plan = None if unresolved else prepare_observations(image, (-10, -5, 200, 150), scale=.5)
    final_observations = () if unresolved else (observation_from_prepared(plan.tiles[0], np.zeros((9, 384, 384))),)
    validation = None if unresolved else SimpleNamespace(accepted=False, status='rejected', lattice=None,
                                                          geometry=None, reasons=('exterior unobservable',))
    adaptive = AdaptiveResult('search_unresolved' if unresolved else 'no_final_lattice', search,
                              None if unresolved else .5, None if unresolved else (-10, -5, 200, 150),
                              None if unresolved else (13, 15), plan, final_observations,
                              global_result=validation, reasons=('exterior unobservable',), search_ms=12.3456789)
    grid = GeometryResult(0, Crop((-10, -5, 200, 150), True), None,
                          preliminary.crop_transform if unresolved else plan.transform, None, validation, [],
                          {'phase forward ms': 3.12345678}, {'mode': 'adaptive'},
                          {'adaptive': adaptive, 'observations': final_observations, 'global': validation})
    selection = RecognitionSelection()
    selection.replace(RecognitionResult([Detection('grid', .9, (1, 2, 120, 140))], [grid]))
    return selection, adaptive


def properties(sections):
    return {s.title: {p.name: p.value for p in s.properties} for s in sections}


def test_summary_separates_preliminary_and_final_and_formats_trials():
    selection, adaptive = make_snapshot()
    node = selection.snapshot.roots[0].children[0]
    values = properties(inspector_sections(selection.snapshot, node.id))
    assert values['Recognition summary']['Preliminary local search'] == 'Succeeded'
    assert values['Recognition summary']['Final recognition status'] == 'Final lattice unavailable'
    assert values['Recognition summary']['Final rejection reasons'] == 'exterior unobservable'
    assert values['Trial 0 — selected']['Nominal scale'] == '0.5'
    assert values['Trial 0 — selected']['Source observation rectangle (screenshot px)'] == '-10, -5, 200, 150'
    assert values['Trial 0 — selected']['Inference time (ms)'] == '1.23457'
    assert values['Preliminary scale search']['Preliminary pitch X / Y (source px)'] == '12.1235, 14.5'
    assert adaptive.search.lattice.pitch_x == 12.123456789
    assert values['Final observation planning']['Horizontal strides (model px)'] == 'Not applicable'
    assert values['Final observation planning']['Vertical overlaps (model px)'] == 'Not applicable'
    assert values['Final tile positions']['Tile 1 rectangle (scaled crop px)'] == '0, 0, 105, 78'


def test_unresolved_and_selected_trial_overlay():
    selection, adaptive = make_snapshot(unresolved=True)
    geometry = selection.snapshot.roots[0].children[0]
    values = properties(inspector_sections(selection.snapshot, geometry.id))
    assert values['Recognition summary']['Preliminary local search'] == 'Unresolved'
    assert values['Recognition summary']['Complete-board acceptance'] == 'Not performed'
    assert values['Final observation planning']['Requested crop (screenshot px)'] == 'Unavailable'
    group = geometry.children[0]
    items = explorer_items(selection.snapshot)[0].children[0].children[0]
    assert 'Trial 0 — 0.5x' in items.children[0].label
    assert adaptive_overlay_rectangles(adaptive, adaptive.search.trials[0].observation) == ('preliminary', ((-10, -5, 200, 150),))
    assert adaptive_overlay_rectangles(adaptive) == ('final', ())
    assert selection.snapshot.observation(group.children[0].id) is adaptive.search.trials[0].observation


def test_final_layout_and_local_labels():
    selection, adaptive = make_snapshot()
    trial = adaptive.search.trials[0].observation
    kind, boxes = adaptive_overlay_rectangles(adaptive, trial)
    assert kind == 'preliminary' and boxes == (adaptive.search.trials[0].source_box,)
    kind, boxes = adaptive_overlay_rectangles(adaptive, adaptive.observations[0])
    assert kind == 'final' and len(boxes) == 1
    assert boxes[0] == pytest.approx((-10, -5, 200, 150), rel=0, abs=1e-9)
    tree = explorer_items(selection.snapshot)[0].children[0]
    # Zero fields do not provide a decoder hypothesis; local status is unavailable.
    assert tree.children[0].children[0].label.startswith('Trial 0 — 0.5x')
    assert tree.children[1].children[0].label.startswith('Tile 1')


def test_setting_labels_do_not_change_recorded_provenance():
    assert geometry_setting_labels('adaptive') == ('Initial search padding (px)', 'Minimum tile overlap (px)')
    assert geometry_setting_labels('whole') == geometry_setting_labels('tiled') == ('Crop padding (px)', 'Tile overlap')
    recorded = GeometryProvenance('cpu', 'cpu', '/tmp/model', 1, 20, 'adaptive', tile=384, overlap=96)
    assert 'tile overlap' in stage_mismatches(Settings(device='cpu', mode='adaptive', overlap=80), recorded,
                                               '/tmp/model', 1, '/tmp/model')
    assert recorded.overlap == 96


def test_explorer_displays_local_status_without_changing_identity():
    from dataclasses import replace
    selection, adaptive = make_snapshot()
    old_trial = adaptive.search.trials[0]
    rejected = replace(old_trial.observation, local_validation=SimpleNamespace(local_accepted=False))
    accepted = replace(adaptive.observations[0], local_validation=SimpleNamespace(local_accepted=True))
    search = replace(adaptive.search, trials=(replace(old_trial, observation=rejected),))
    adaptive = replace(adaptive, search=search, observations=(accepted,))
    result = selection.snapshot.result
    result.grids[0].phase_data = {'adaptive': adaptive, 'observations': (accepted,), 'global': adaptive.global_result}
    selection.replace(result)
    geometry = selection.snapshot.roots[0].children[0]
    trial_id = geometry.children[0].children[0].id
    tile_id = geometry.children[1].children[0].id
    tree = explorer_items(selection.snapshot)[0].children[0]
    assert tree.children[0].children[0].label.endswith('Locally rejected')
    assert tree.children[1].children[0].label.endswith('Locally accepted')
    assert trial_id != tile_id
    assert selection.snapshot.observation(trial_id) is rejected
    assert selection.snapshot.observation(tile_id) is accepted


def test_multitile_stride_and_overlay_use_recorded_resize_factors():
    from dataclasses import replace
    selection, adaptive = make_snapshot()
    plan = prepare_observations(Image.new('RGB', (1200, 800)), (-11, 10, 891, 613), scale=.5, overlap=96)
    adaptive = replace(adaptive, final_crop=plan.requested_box, plan=plan)
    grid = selection.snapshot.result.grids[0]
    grid.phase_data['adaptive'] = adaptive
    grid.crop = Crop(plan.requested_box, True)
    selection.replace(selection.snapshot.result)
    geometry = selection.snapshot.roots[0].children[0]
    values = properties(inspector_sections(selection.snapshot, geometry.id))
    assert values['Final observation planning']['Tile arrangement (columns, rows)'] == '2, 1'
    assert values['Final observation planning']['Horizontal strides (model px)'] == '67'
    assert values['Final observation planning']['Horizontal overlaps (model px)'] == '317'
    kind, boxes = adaptive_overlay_rectangles(adaptive)
    assert kind == 'final' and len(boxes) == 2
    assert boxes[0][:2] == pytest.approx((-11, 10), rel=0, abs=1e-9)
    assert boxes[1][2] == pytest.approx(891, rel=0, abs=1e-9)
