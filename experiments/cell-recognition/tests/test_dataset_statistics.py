"""Coverage accounting on stored annotations, without rendering dependencies."""
from copy import deepcopy
import json

import pytest

from cell_recognition.dataset.generation_report import _metadata
from cell_recognition.dataset.statistics import DatasetStatistics, PITCH_BIN_LABELS, pitch_bin
from cell_recognition.labels import VISIBLE_CLASSES


@pytest.mark.parametrize(('pitch', 'expected'), [
    (7.999, '<8'), (8, '[8,10)'), (9.999, '[8,10)'), (10, '[10,12)'),
    (12, '[12,16)'), (16, '[16,24)'), (24, '[24,32)'), (32, '[32,48)'),
    (48, '[48,64)'), (64, '>=64'), (65, '>=64'),
])
def test_pitch_bins(pitch, expected):
    assert pitch_bin(pitch) == expected
    assert expected in PITCH_BIN_LABELS


def test_coverage_uses_actual_pitch_and_separate_board_cell_denominators(completed_dataset):
    root, _, first, _ = completed_dataset
    second = json.loads((root / 'train/000001/annotation.json').read_text())
    # Change only diagnostic metadata to exercise both paths and different palette policies.
    # Actual geometry of the second board remains fractional and unequal along x/y.
    first = deepcopy(first)
    first['provenance']['pitch_sampling']['requested_pitch'] = 49.
    first['provenance']['sampling']['games'][0]['appearance'].update(color_mode='dark', colorfulness='neutral')
    second['provenance']['sampling']['games'][0]['appearance'].update(color_mode='light', colorfulness='vibrant')
    second['provenance']['generation_mode'] = 'normal'
    second['provenance']['pitch_sampling']['path'] = 'native'
    second['provenance']['capture_transform']['actual_scale'] = [1., 1.]
    stats = DatasetStatistics()
    for record in (first, second):
        stats.observe(_metadata(record))
    result = stats.summary(extraction_requested=False)
    boards, cells = result['board_distributions'], result['cell_distributions']
    assert boards['pitch_path'] == {'scaled': 1, 'native': 1}
    assert cells['pitch_path'] == {'scaled': 81, 'native': 30}
    assert cells['requested_pitch_bin'] == {'[48,64)': 81, '[16,24)': 30}
    assert cells['pitch_bin'] == cells['fitted_pitch_bin'] == {'[16,24)': 111}
    assert cells['generation_mode'] == {'balanced': 81, 'normal': 30}
    assert cells['palette_relationship'] == {'covered_lighter': 81, 'revealed_lighter': 30}
    assert cells['capture_resampling'] == {'LANCZOS': 81, 'not applied': 30}
    coverage = result['strata']['pitch_bin']['[16,24)']
    assert coverage['visible_counts']['hidden'] == 107
    assert coverage['visible_board_coverage']['hidden'] == 2
    assert coverage['visible_counts']['flag_on_mine'] == 0
    assert set(coverage['visible_counts']) == set(VISIBLE_CLASSES)
    for groups in result['strata'].values():
        assert sum(group['boards'] for group in groups.values()) == 2
        assert sum(group['cells'] for group in groups.values()) == 111
    json.dumps(result, allow_nan=False)


def test_default_palette_and_completely_hidden_board(records):
    _, annotation = records
    metadata = _metadata(annotation)
    metadata.visible.fill(VISIBLE_CLASSES.index('hidden'))
    annotation['source']['status'] = 'new'
    annotation['provenance']['sampling']['games'][0]['appearance'] = {'appearance_mode': 'default'}
    stats = DatasetStatistics()
    stats.observe(metadata)
    result = stats.summary(extraction_requested=False)
    assert result['board_distributions']['all_hidden'] == {'yes': 1}
    assert result['cell_distributions']['gameplay_state'] == {'new': 81}
    assert result['strata']['palette_relationship']['not applicable']['boards'] == 1


def test_empty_statistics_are_json_ready():
    result = DatasetStatistics().summary(extraction_requested=False)
    assert result['board_distributions'] == result['cell_distributions'] == {}
    assert result['realized_pitch_xy_px_rounded_6dp_cell_counts'] == {}
    assert all(not groups for groups in result['strata'].values())
    json.dumps(result, allow_nan=False)


def test_optional_palette_categories_do_not_break_metadata_accounting(records):
    _, annotation = records
    appearance = annotation['provenance']['sampling']['games'][0]['appearance']
    appearance.update(color_mode=[], colorfulness={})
    stats = DatasetStatistics()
    stats.observe(_metadata(annotation))
    result = stats.summary(extraction_requested=False)
    for field in ('color_mode', 'colorfulness', 'palette_relationship'):
        assert result['board_distributions'][field] == {'unavailable': 1}


def test_scaled_noop_preserves_old_report_projection(records):
    _, annotation = records
    annotation = deepcopy(annotation)
    annotation['provenance']['pitch_sampling']['path'] = 'scaled'
    annotation['provenance']['capture_transform']['actual_scale'] = [1., 1.]
    stats = DatasetStatistics()
    stats.observe(_metadata(annotation))
    assert stats.summary(extraction_requested=False)['board_distributions']['capture_resampling'] == {'not applied': 1}
    legacy = stats.summary(extraction_requested=False, legacy_capture=True)
    assert legacy['board_distributions']['capture_resampling'] == {'LANCZOS': 1}
    assert legacy['cell_distributions']['capture_resampling'] == {'LANCZOS': 81}


def test_shared_classic_surface_statistics_and_historical_colors(records):
    _, annotation = records
    appearance = annotation['provenance']['sampling']['games'][0]['appearance']
    appearance.update(appearance_mode='mixed', color_mode='light')
    fitted = annotation['provenance']['fitted_scene']['windows'][0]['content']['appearance']
    for colors, expected in [({'covered': '#778899', 'revealed': '#778899'}, 'same'),
                             ({'covered': '#778899', 'revealed': '#eeeeee'}, 'revealed_lighter')]:
        fitted['palette_override'] = colors
        stats = DatasetStatistics()
        stats.observe(_metadata(annotation))
        result = stats.summary(extraction_requested=False)
        assert result['board_distributions']['palette_relationship'] == {expected: 1}
        assert result['cell_distributions']['palette_relationship'] == {expected: 81}
