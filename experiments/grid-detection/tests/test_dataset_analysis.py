import pytest
from grid_detection.dataset.analysis import color_observations, completion_series
from grid_detection.dataset.config_identity import GENERATOR_REVISION


def test_color_pairing_is_per_board_and_role():
    records = [{'image': 'x.png', 'scene_mode': 'game', 'boards': [
        {'board_id': 'a', 'style': 'classic', 'appearance': {'region_background': '#808080', 'digit_palette': ['#ff0000']},
         'resolved_appearance': {'effective_palette': {'surfaces': {'covered_face': '#ffffff', 'revealed_face': '#000000', 'covered_edge': '#ff0000'}}}},
        {'board_id': 'b', 'style': 'classic', 'appearance': {}, 'resolved_appearance': {}}]}]
    result = color_observations(records)
    assert result[0] == {'identity': ('x.png', 0, 'a'), 'covered': '#ffffff', 'revealed': '#000000', 'background': '#808080'}
    assert result[1]['covered'] is None and result[1]['revealed'] is None


def test_completion_order_is_not_delivery_order():
    observations = [{'elapsed_seconds': 5., 'processing_seconds': 4.},
                    {'elapsed_seconds': 2., 'processing_seconds': 1.},
                    {'elapsed_seconds': None, 'processing_seconds': 1.}]
    assert completion_series(observations) == [(2., 1.), (5., 4.)]


def test_regression_and_completion_edge_cases():
    from grid_detection.dataset.analysis import linear_fit
    assert linear_fit([]) is None
    assert linear_fit([(1, 2), (1, 3)]) is None
    slope, intercept, r2, low, high = linear_fit([(0, 1), (1, 3), (float('nan'), 1)])
    assert (slope, intercept, r2, low, high) == pytest.approx((2, 1, 1, 0, 1))
    assert linear_fit([(0, 2), (1, 2)])[2] is None
    observations = [{'completed_unix_ns': 20, 'elapsed_seconds': 1., 'processing_seconds': 4.},
                    {'completed_unix_ns': 10, 'elapsed_seconds': 2., 'processing_seconds': 1.}]
    assert completion_series(observations) == [(2., 1.), (1., 4.)]


def test_processing_breakdown_uses_total_worker_time():
    from grid_detection.dataset.analysis import processing_breakdown
    rows = [{'processing_seconds': 10., 'phases_seconds': {'sampling': 2., 'rendering': 5., 'capture': 1., 'export': 1.}}]
    assert processing_breakdown(rows) == [('sampling', 2., .2), ('rendering', 5., .5),
                                          ('capture', 1., .1), ('export', 1., .1), ('other overhead', 1., .1)]
    assert all(fraction is None for _, _, fraction in processing_breakdown([]))


def test_rejected_seeds_reconstructed_and_validated():
    from grid_detection.dataset.analysis import rejected_seed_examples
    metadata = {'seed': 42, 'generator_revision': GENERATOR_REVISION}
    records = [{'split': 'val', 'index': 3, 'attempt': 2, 'scene_seed': '42:val:3:2:scene'},
               {'split': 'test', 'index': 0, 'attempt': 1, 'scene_seed': '42:test:0:1:scene'}]
    total, examples = rejected_seed_examples(metadata, records, 2)
    assert total == 3 and examples == [('val', 3, 0, '42:val:3:0:scene'), ('val', 3, 1, '42:val:3:1:scene')]
    assert rejected_seed_examples(metadata, records, 0) == (3, [])
    for revision in (*range(7, GENERATOR_REVISION), GENERATOR_REVISION + 1):
        assert rejected_seed_examples({'seed': 42, 'generator_revision': revision}, records) == (None, [])
    assert rejected_seed_examples({'seed': 42, 'generator_revision': float(GENERATOR_REVISION)}, records) == (None, [])
    assert rejected_seed_examples({'seed': True, 'generator_revision': GENERATOR_REVISION}, records) == (None, [])
    assert rejected_seed_examples(metadata | {'train': 0, 'val': 0, 'test': 0}, records) == (None, [])
    assert rejected_seed_examples(metadata, [records[0], records[0]]) == (None, [])
    assert rejected_seed_examples(metadata, [{'split': 'val', 'index': 0}]) == (None, [])
    assert rejected_seed_examples(metadata, [{**records[0], 'scene_seed': 'wrong'}]) == (None, [])
    assert rejected_seed_examples(metadata, [{'split': 'val', 'index': 3, 'attempt': 0, 'scene_seed': '42:val:3:0:scene'}]) == (0, [])


def test_fixed_bins_keep_boundaries_and_long_tails():
    from grid_detection.dataset.analysis import fixed_bins
    assert fixed_bins([0, 4.9, 5, 1000], 5) == [(0, 5, 2), (5, 10, 1), (1000, 1005, 1)]
    assert fixed_bins([], 5) == []


def test_exported_cell_and_pitch_use_per_axis_capture_scale():
    from grid_detection.dataset.analysis import effective_geometry
    record = {'augmentation_enabled': True, 'augmentation': {'actual_scale': [.5, .8]}}
    board = {'cell_width': 20, 'cell_height': 16, 'pitch_x': 24, 'pitch_y': 20}
    assert effective_geometry(record, board, 'cell_width', 'cell_height') == 10
    assert effective_geometry(record, board, 'pitch_x', 'pitch_y') == 12
    assert effective_geometry({'augmentation_enabled': False}, board, 'cell_width', 'cell_height') == 16
    assert effective_geometry({}, board, 'cell_width', 'cell_height') is None


def test_capture_applied_methods_and_disabled_capture():
    from grid_detection.dataset.analysis import capture_distributions
    records = [{'augmentation_enabled': False}, {'augmentation_enabled': True, 'augmentation': {'actual_scale': [1, 1], 'resampling': 'sampled'}}, {'augmentation_enabled': True, 'augmentation': {'actual_scale': [.5, .5], 'resampling': 'applied'}}]
    status, applied, jpeg, scales = capture_distributions(records)
    assert status == {'native': 2, 'resized': 1}
    assert applied == {'applied': 1} and jpeg == {'no JPEG': 1}
    assert len(scales) == 6


def test_six_classes_preserve_identical_boxes_and_empty_labels(tmp_path):
    from grid_detection.dataset.analysis import collect_box_areas
    (tmp_path / 'labels.txt').write_text('0 .5 .5 .2 .3\n5 .5 .5 .2 .3\n')
    (tmp_path / 'empty.txt').write_text('')
    areas = collect_box_areas([{'label': 'labels.txt'}, {'label': 'empty.txt'}], tmp_path)
    assert len(areas) == 6 and areas['game_region'] == areas['game_content'] == pytest.approx([.06])
    assert areas['grid'] == []


def test_missing_appearance_and_percentage_denominator():
    import matplotlib.pyplot as plt
    from grid_detection.dataset.analysis import _categorical
    fig, ax = plt.subplots()
    _categorical(ax, 'Test', [0, 1, None], 'desktop scenes')
    assert [p.get_height() for p in ax.patches] == [50, 50]
    assert 'n=2' in ax.get_title()
    plt.close(fig)
    assert color_observations([{'boards': [{'style': 'classic'}]}])[0]['covered'] is None


def test_zero_board_desktops_and_missing_applications(monkeypatch):
    import grid_detection.dataset.analysis as analysis
    charts = []
    monkeypatch.setattr(analysis, '_categorical', lambda ax, title, values, population: charts.append((title, list(values), population)))
    monkeypatch.setattr(analysis, '_finish', lambda fig: None)
    records = [
        {'scene_mode': 'desktop', 'board_count': 0, 'negative': True, 'desktop': {'applications': []}},
        {'scene_mode': 'desktop', 'board_count': 1, 'negative': False, 'desktop': {}},
        {'scene_mode': 'game', 'board_count': 1, 'negative': False},
    ]
    analysis.plot_scene_composition({}, {}, records)
    assert charts[2] == ('Board count', [0, 1], 'desktop scenes')
    assert charts[3] == ('Background application count', [0, None], 'desktop scenes')


def test_histograms_empty_partial_missing_and_long_tail():
    import matplotlib.pyplot as plt
    from grid_detection.dataset.analysis import _distribution, _categorical
    fig, axes = plt.subplots(1, 3)
    _distribution(axes[0], 'Size', [0, 5, 5, 1000, None], 5, 'boards', 'Pixels')
    assert [p.get_height() for p in axes[0].patches] == [25, 50, 25]
    assert [p.get_x() for p in axes[0].patches] == [0, 5, 1000]
    assert all(p.get_width() == 5 for p in axes[0].patches)
    assert [t.get_text() for t in axes[0].get_xticklabels()] == ['0–<5', '5–<10', '1000–<1005']
    assert 'n=4 boards; missing=1' in axes[0].get_title()
    _distribution(axes[1], 'Size', [None], 5, 'boards', 'Pixels')
    _categorical(axes[2], 'Category', [None], 'images')
    assert not axes[1].patches and not axes[2].patches
    assert axes[1].texts[0].get_text() == axes[2].texts[0].get_text() == 'Unavailable'
    plt.close(fig)


def test_capture_unavailable_is_not_native_or_no_jpeg():
    from grid_detection.dataset.analysis import capture_distributions
    status, applied, jpeg, scales = capture_distributions([
        {'augmentation_enabled': True, 'augmentation': {'resampling': 'sampled'}},
        {'augmentation_enabled': False},
        {'augmentation_enabled': True, 'augmentation': {'actual_scale': [.5, .6], 'jpeg_quality': None}},
    ])
    assert status == {None: 1, 'native': 1, 'resized': 1}
    assert not applied and jpeg == {'no JPEG': 2}
    assert scales == [1., 1., .5, .6]


def test_summary_ignores_missing_without_turning_it_into_zero():
    from grid_detection.dataset.analysis import _summary
    assert _summary('size', [None, 2, 4])[1:] == pytest.approx((2, 2, 2.1, 3, 3.9, 4))
    assert _summary('size', [None]) == ('size', 0, None, None, None, None, None)


def test_progress_exact_endpoint_and_missing(monkeypatch):
    import matplotlib.pyplot as plt
    import grid_detection.dataset.analysis as analysis
    figures = []
    monkeypatch.setattr(analysis, '_finish', figures.append)
    analysis.plot_gameplay([{'boards': [{'progress': .9}, {'progress': .999},
                                         {'progress': 1.}, {'progress': None}]}])
    ax = figures[0].axes[1]
    assert [p.get_height() for p in ax.patches] == pytest.approx([200/3, 100/3])
    assert [label.get_text() for label in ax.get_xticklabels()] == [f'{i}–<{i+10}' for i in range(0, 100, 10)] + ['100%']
    assert 'missing=1' in ax.get_title()
    plt.close(figures[0])


def test_pitch_heatmap_normalizes_per_style_and_retains_missing():
    import math
    from grid_detection.dataset.analysis import style_pitch_data
    boards = [({}, {'style': 'a'}), ({}, {'style': 'a'}), ({}, {'style': 'b'}),
              ({}, {'style': 'empty'}), ({}, {})]
    styles, bins, rows, totals = style_pitch_data(boards, [5, 10, 5, None, 5])
    assert styles == ['a', 'b', 'empty'] and bins == [1, 2]
    assert rows[0] == [50, 50] and rows[1] == [100, 0]
    assert all(math.isnan(value) for value in rows[2])
    assert totals['a'] == 2 and totals['b'] == 1 and totals['empty'] == 0
    assert style_pitch_data([({}, {'style': 'empty'})], [None])[1:3] == ([], [[]])


def test_font_frequency_ranking_includes_all_observed_families():
    from grid_detection.dataset.analysis import font_frequencies
    families = ['z', 'a', 'z', 'b', None, ''] + [f'family{i}' for i in range(300)]
    ranked = font_frequencies(families)
    assert ranked[0] == ('z', 2)
    assert len(ranked) == 303 and sum(count for _, count in ranked) == 304
    assert ranked[1:] == sorted(ranked[1:])
    assert font_frequencies([None, '']) == []


def test_detection_plots_keep_six_classes_and_shared_log_limits(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    import grid_detection.dataset.analysis as analysis
    (tmp_path / 'labels.txt').write_text('0 .5 .5 .001 .001\n5 .5 .5 .9 .9\n')
    figures=[]
    monkeypatch.setattr(analysis, '_finish', figures.append)
    analysis.plot_detection_objects([{'label': 'labels.txt'}], tmp_path)
    histograms=figures[1].axes
    assert len(histograms) == 6
    assert all(ax.get_xlim() == pytest.approx(histograms[0].get_xlim()) for ax in histograms)
    assert not histograms[0].texts and not histograms[5].texts
    assert all(ax.texts[0].get_text() == 'No observed boxes' for ax in histograms[1:5])
    assert figures[2].axes[0].get_title() == 'Normalized box areas by class'
    assert [label.get_text() for label in figures[2].axes[0].get_yticklabels()] == [
        'game_region (n=1)', 'grid (n=0)', 'mine_counter (n=0)',
        'reset_button (n=0)', 'timer (n=0)', 'game_content (n=1)']
    for fig in figures: plt.close(fig)


def test_representative_grid_category_only_for_legacy_records(capsys, tmp_path):
    from grid_detection.dataset.visualize import visualize_samples
    visualize_samples([], tmp_path, random_count=0, representative_count=1)
    output=capsys.readouterr().out
    assert 'Unavailable: grid' not in output
    assert 'Unavailable: desktop' in output and 'Unavailable: game' in output


def test_worker_time_utilization_uses_saved_wall_and_workers():
    from grid_detection.dataset.analysis import worker_time_utilization
    timing = [{'processing_seconds': 2.}, {'processing_seconds': 3.}, {'processing_seconds': None}]
    assert worker_time_utilization(timing, 2, 10.) == pytest.approx(.25)
    for workers in (None, 0, True):
        assert worker_time_utilization(timing, workers, 10.) is None
    assert worker_time_utilization([], 2, 10.) is None
    assert worker_time_utilization(timing, 2, 0.) is None


def test_completion_progress_buckets_order_boundaries_and_empty():
    from grid_detection.dataset.analysis import completion_progress
    timing = [{'image': 'c', 'elapsed_seconds': 8.}, {'image': 'a', 'elapsed_seconds': 1.},
              {'image': 'b', 'elapsed_seconds': 4.}, {'image': 'd', 'elapsed_seconds': None}]
    records = [{'image': 'a', 'split': 'train'}, {'image': 'b', 'split': 'train'},
               {'image': 'c', 'split': 'val'}]
    rolling, cumulative, boundaries, rows = completion_progress(timing, records, 10.)
    assert len(rolling) == 30 and sum(rate for _, rate in rolling)/3 == pytest.approx(3)
    assert cumulative == [(0., 0), (1., 1), (4., 2), (8., 3), (10., 3)]
    assert boundaries == [(8., 'val')] and len(rows) == 3
    assert completion_progress([], records) == ([], [], [], [])
    assert completion_progress(timing, records + [{'image': 'd', 'split': 'test'}], 0.)[1][-1] == (8., 3)
    interleaved = [dict(timing[0], image='a'), dict(timing[1], image='a'), dict(timing[2], image='c')]
    assert completion_progress(interleaved, records)[2] == []


def test_duration_histogram_markers_and_long_tail():
    import matplotlib.pyplot as plt
    from grid_detection.dataset.analysis import duration_summary, plot_duration_histogram
    timing = [{'processing_seconds': x} for x in (0.1, .2, .3, 100.)]
    summary = duration_summary(timing)
    assert summary['median'] == pytest.approx(.25) and summary['max'] == 100.
    fig, (ax, empty) = plt.subplots(1, 2)
    plot_duration_histogram(ax, timing)
    assert sum(p.get_height() for p in ax.patches) == pytest.approx(100)
    assert [line.get_label() for line in ax.lines] == ['Median', 'P95', 'P99']
    assert [line.get_xdata()[0] for line in ax.lines] == pytest.approx(
        [summary[key]*1000 for key in ('median', 'p95', 'p99')])
    assert max(p.get_x()+p.get_width() for p in ax.patches) >= 100000
    plot_duration_histogram(empty, [])
    assert empty.texts[0].get_text() == 'Unavailable'
    plt.close(fig)


def test_resolution_and_scene_data_use_matching_saved_images():
    from grid_detection.dataset.analysis import resolution_duration_data, scene_duration_groups
    timing = [{'image': 'a', 'processing_seconds': 1.}, {'image': 'b', 'processing_seconds': 50.},
              {'image': 'missing', 'processing_seconds': 2.}, {'image': 'bad', 'processing_seconds': None}]
    records = [{'image': 'a', 'native_size': [1000, 2000], 'final_size': [500, 1000],
                'scene_mode': 'desktop', 'board_count': 0},
               {'image': 'b', 'native_size': [2000, 2000], 'final_size': [1000, 1000],
                'scene_mode': 'game', 'board_count': 1}]
    assert resolution_duration_data(timing, records, 'native_size') == [(2., 1.), (4., 50.)]
    assert resolution_duration_data(timing, records, 'final_size') == [(.5, 1.), (1., 50.)]
    assert scene_duration_groups(timing, records) == {'Desktop (0 boards)': [1.], 'Scene unavailable': [2.], 'Standalone game': [50.]}
    assert resolution_duration_data([], records, 'native_size') == []


def test_report_handles_missing_timing_and_keeps_rejection_diagnostics(tmp_path, monkeypatch, capsys):
    import grid_detection.dataset.analysis as analysis
    tables = []
    monkeypatch.setattr(analysis, 'show_table', lambda title, columns, rows: tables.append((title, rows)))
    assert analysis.load_timing(tmp_path) == []
    analysis.show_generation_performance({}, {'attempts': {'overall': {'attempted': 2, 'accepted': 1, 'rejected': 1,
                                                                         'rejection_reasons': {'size': 1}}}}, [], tmp_path)
    output = capsys.readouterr().out
    assert 'unavailable' in output.lower() and 'not CPU utilization' in output
    assert 'Rejected scene seeds unavailable' in output
    assert [title for title, _ in tables] == ['Generation performance', 'Complete scene attempts', 'Rejection reasons']
    assert tables[-1][1] == [('size', 1)]
