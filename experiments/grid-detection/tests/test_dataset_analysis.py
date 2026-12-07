import pytest
from grid_detection.dataset.analysis import color_components, color_observations, completion_series
from grid_detection.dataset.config_identity import GENERATOR_REVISION


def test_color_hue_luminance_and_achromatic():
    hue, red = color_components('#ff0000')
    assert hue == pytest.approx(0)
    assert red == pytest.approx(.2126)
    hue, gray = color_components([128, 128, 128])
    assert hue is None and 0 < gray < 1
    assert color_components('not a color') is None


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


def test_desktop_counts_use_conditional_denominator_and_preserve_zeros():
    from grid_detection.dataset.analysis import desktop_board_counts
    metadata = {'sampling_scope': {'game_count': {'0': 10, '1': 75, '2': 12, '3': 1.5, '4': 1.5}}}
    records = [{'scene_mode': 'desktop', 'board_count': 1}, {'scene_mode': 'desktop', 'board_count': 0},
               {'scene_mode': 'game', 'board_count': 1}]
    configured, observed = desktop_board_counts(metadata, records)
    assert list(configured) == ['0', '1', '2', '3', '4']
    assert observed == {'0': 1, '1': 1, '2': 0, '3': 0, '4': 0}
    assert desktop_board_counts(metadata, [records[-1]])[1] == {}


def test_bars_labels_configured_without_fake_count_and_shows_zero_categories():
    import matplotlib.pyplot as plt
    from grid_detection.dataset.analysis import _bars
    fig, ax = plt.subplots()
    _bars(ax, 'Test', [('Configured', {'0': 10, '1': 90, '2': 0}), ('Accepted', {'0': 1, '1': 0})])
    assert [t.get_text() for t in ax.get_xticklabels()] == ['0', '1', '2']
    assert ax.get_legend_handles_labels()[1] == ['Configured', 'Accepted (n=1)']
    plt.close(fig)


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


def test_effective_pitch_uses_both_exported_dimensions():
    from grid_detection.dataset.analysis import effective_pitch
    assert effective_pitch({'rows': 10, 'columns': 5, 'final_grid_box': [0, 0, 100, 80]}) == 8
    assert effective_pitch({'rows': 10, 'columns': 5, 'final_grid_box': [0, 0, 0, 80]}) is None
    assert effective_pitch({'rows': 0, 'columns': 5}) is None


def test_conditional_categorical_populations():
    from grid_detection.dataset.analysis import categorical_policy_data
    meta = {'sampling_scope': {'appearance': {'flag_design_weights': {'classic': 1, 'waving': 1},
               'windows7_mine_variant_weights': {'classic': 1, 'flower': 1}, 'font_bold_probability': .5}},
            'provenance': {'fonts': {'supported_bold': {'Family': [False, True], 'Regular': [False]}}}}
    boards = [{'style': 'windows7', 'appearance': {'style': 'windows7', 'flag_design': 'waving', 'mine_variant': 'flower', 'font_family': 'Family', 'bold': True},
               'resolved_appearance': {'flag_design': 'waving', 'mine_variant': 'flower', 'bold': True}},
              {'style': 'windows7', 'appearance': {'style': 'windows7', 'font_family': 'Regular', 'bold': False},
               'resolved_appearance': {'flag_design': 'classic', 'mine_variant': 'classic', 'bold': False}}]
    data = categorical_policy_data(meta, {}, [{'boards': boards}])
    flag = next(row for row in data if row[0] == 'Custom flag design')
    assert flag[1] == {'classic': 1, 'waving': 1} and flag[3] == {'waving': 1} and flag[5] == {'waving': 1, 'classic': 1}
    variant = next(row for row in data if row[0] == 'Windows 7 mine variant')
    assert not variant[2] and variant[3] == {'flower': 1}
    bold = next(row for row in data if row[0].startswith('Font weight'))
    assert bold[3] == {'true': 1} and bold[5] == {'true': 1, 'false': 1}


def test_shared_bins_percentages_and_saved_bucket_boundaries():
    from grid_detection.dataset.analysis import attempted_bucket_rows, histogram_comparison
    exact = {'Accepted': [.15, .55], 'Resolved': [.2]}
    edges, data = histogram_comparison(exact, {'[0.0,0.5)': 2, '[0.5,1.0)': 1}, support=[0, 1])
    assert len(edges) == 16 and edges[0] == 0 and edges[-1] == 1
    assert all((edges[i+1]-edges[i]) == pytest.approx(1/15) for i in range(15))
    assert sum(data['Accepted'][0]) == pytest.approx(100) and data['Accepted'][1] == 2
    assert sum(data['Resolved'][0]) == pytest.approx(100) and data['Resolved'][1] == 1
    assert 'Attempted (saved bins)' not in data
    assert histogram_comparison(exact, {'[-inf,0.5)': 100}, support=[0, 1])[0] == edges
    constant_edges, constant_data = histogram_comparison({'Accepted': [2., 2.]})
    assert len(constant_edges) == 16 and sum(constant_data['Accepted'][0]) == pytest.approx(100)
    assert histogram_comparison({}, {}) == ([], {})
    rows = attempted_bucket_rows('font_scale', {'[0.5,1.0)': 2, '[-inf,0.5)': 1, '[1.0,inf)': 0})
    assert [row[1] for row in rows] == ['[-inf,0.5)', '[0.5,1.0)', '[1.0,inf)']
    assert [row[2] for row in rows] == [1, 2, 0]
    assert [row[3] for row in rows] == pytest.approx([100/3, 200/3, 0])


def test_role_colors_achromatic_luminance_and_pair_selection():
    from grid_detection.dataset.analysis import luminance_category, select_color_pairs
    assert [luminance_category(x) for x in (.149, .15, .449, .45)] == ['dark', 'medium', 'medium', 'light']
    assert color_components('#808080')[0] is None and color_components('#808080')[1] > 0
    records = [{'image': 'a', 'scene_mode': 'game', 'boards': [
        {'style': 'flat', 'resolved_appearance': {'effective_palette': {'surfaces': {'covered': '#000000', 'revealed': '#ffffff'}}}},
        {'style': 'flat', 'resolved_appearance': {'effective_palette': {'surfaces': {'covered': '#ffffff', 'revealed': '#000000'}}}},
        {'style': 'flat', 'resolved_appearance': {'effective_palette': {'surfaces': {'covered': '#ffffff', 'revealed': '#000000'}}}}]}]
    observations = color_observations(records)
    total, selected = select_color_pairs(observations)
    assert total == 2 and selected == [('#000000', '#ffffff'), ('#ffffff', '#000000')]
    assert color_observations([{'boards': [{'style': 'classic'}]}])[0]['covered'] is None


def test_capture_discrete_choices_and_ranges_use_saved_policy():
    from grid_detection.dataset.analysis import capture_distributions
    metadata = {'augment': True, 'sampling_scope': {'capture': {'blur_choices': [0., 0., .5],
                'jpeg_quality_choices': [None, 95], 'resampling': ['LANCZOS'],
                'resize_range': [.5, 1.2], 'brightness_range': [1., 1.], 'contrast_range': [.9, 1.1]}}}
    records = [{'augmentation_enabled': True, 'augmentation': {'blur': 0, 'jpeg_quality': None, 'resampling': 'LANCZOS'}},
               {'augmentation_enabled': False, 'augmentation': {'blur': .5}}]
    _, distributions, ranges = capture_distributions(metadata, records)
    assert distributions['blur'][0] == {'0.0': 2, '0.5': 1}
    assert distributions['blur'][1] == {'0.0': 1}
    assert ranges['resize_factor'] == [.5, 1.2]
    _, disabled, ranges = capture_distributions({'augment': False, 'sampling_scope': metadata['sampling_scope']}, [])
    assert disabled['blur'] == ({}, {}) and ranges['resize_factor'] is None


def test_color_roles_preserve_board_identity_and_avoid_unrecorded_regions():
    records = [{'image': 'a', 'scene_mode': 'grid', 'boards': [
        {'board_id': 'first', 'style': 'windows7', 'appearance': {'region_background': '#112233'},
         'resolved_appearance': {'effective_palette': {'surfaces': {'dark': '#000000', 'light': '#ffffff',
                                  'opened_dark': '#ffffff', 'opened_light': '#ffffff'}}}},
        {'board_id': 'second', 'style': 'microsoft', 'appearance': {'region_background': '#123456'},
         'resolved_appearance': {'effective_palette': {'surfaces': {'covered_center': '#000000', 'revealed_center': '#ffffff'}}}}]}]
    result = color_observations(records)
    assert result[0]['identity'] == ('a', 0, 'first') and result[0]['covered'] == '#808080'
    assert result[0]['background'] is None and result[1]['background'] is None
    assert result[1]['identity'] == ('a', 1, 'second')


def test_category_order_is_shared_and_preserves_configured_zero_categories():
    import matplotlib.pyplot as plt
    from grid_detection.dataset.analysis import _bars, categorical_order
    order = categorical_order({'waving': 1, 'classic': 0}, {'triangle': 2}, {'classic': 3, 'circle': 1})
    assert order == ['waving', 'classic', 'circle', 'triangle']
    fig, axes = plt.subplots(1, 2)
    _bars(axes[0], 'Conditional', [('Configured', {'waving': 1, 'classic': 0}), ('Accepted', {'triangle': 2})], category_order=order)
    _bars(axes[1], 'Overall', [('Resolved', {'classic': 3, 'circle': 1})], category_order=order)
    assert [[t.get_text() for t in ax.get_xticklabels()] for ax in axes] == [order, order]
    plt.close(fig)


def test_overall_resolved_titles_do_not_describe_conditional_populations():
    from grid_detection.dataset.analysis import RESOLVED_TITLES
    assert RESOLVED_TITLES == ('Resolved board style', 'Resolved flag design', 'Resolved mine design',
                               'Resolved Windows 7 mine variant', 'Resolved font weight')


def test_pair_selection_is_deterministic_distinct_and_uses_local_random_state():
    import random
    from grid_detection.dataset.analysis import select_color_pairs
    rows = [{'covered': f'#{i:02x}0000', 'revealed': '#808080'} for i in range(40)]
    rows += [{'covered': '#ffffff', 'revealed': '#000000'}, {'covered': '#808080', 'revealed': '#808080'}]
    before = random.getstate()
    total, selected = select_color_pairs(rows)
    assert random.getstate() == before
    assert total == 42 and len(selected) == len(set(selected)) == 24
    assert select_color_pairs(list(reversed(rows)))[1] == selected
    assert ('#ffffff', '#000000') in selected and ('#808080', '#808080') in selected
    assert select_color_pairs(rows, 100)[0] == 42 and len(select_color_pairs(rows, 100)[1]) == 24


def test_new_policy_sampling_categories_and_capture_weights():
    from grid_detection.dataset.analysis import sampling_category_data, capture_distributions, desktop_board_counts
    metadata = {'augment': True, 'sampling_scope': {'policy': {
        'board': {'board_count_weights': [[0, 3], [2, 1]], 'board_size_weights': {'variable': 2}},
        'appearance': {'style': {'appearance_mode_weights': {'mixed': 1}},
                       'color': {'color_mode_weights': {'light': 1}, 'surface_colorfulness_distribution': {'muted': {'weight': 1}}}},
        'gameplay': {'progress_category_weights': {'hidden': 1}},
        'capture': {'blur_weights': [[0, 3], [0.5, 1]], 'jpeg_quality_weights': [[None, 1]],
                    'resampling_weights': {'LANCZOS': 1}, 'resize_range': [1, 1]}}}}
    records = [{'scene_mode': 'desktop', 'board_count': 2, 'boards': [
        {'sampling': {'board': {'branch': 'variable'}, 'appearance': {'appearance_mode': 'mixed',
                        'color_mode': 'light', 'colorfulness': 'muted'}, 'gameplay_category': 'hidden'}}]}]
    stats = {'attempts': {'overall': {'boards_by_containing_attempt_outcome': {
        'board_branch': {'variable': {'attempted': 2, 'accepted': 1, 'rejected': 1}}}}}}
    rows = sampling_category_data(metadata, stats, records)
    branch = next(row for row in rows if row[0].startswith('Board branch'))
    assert branch[1:] == ({'variable': 2}, {'variable': 2}, {'variable': 1})
    assert desktop_board_counts(metadata, records)[0] == {'0': 3, '2': 1}
    assert capture_distributions(metadata, [])[1]['blur'][0] == {'0.0': 3, '0.5': 1}
    assert sampling_category_data({'sampling_scope': {'appearance': {}}}, {}, records) == []


def test_capture_sampling_and_applied_resampling_are_distinct():
    from grid_detection.dataset.analysis import capture_distributions
    metadata = {'augment': True, 'sampling_scope': {'policy': {'capture': {
        'resize_probability': .5, 'resampling_weights': {'LANCZOS': 1, 'BICUBIC': 1},
        'resize_range': [.5, .8]}}}}
    records = [
        {'augmentation_enabled': True, 'augmentation': {'resampling': 'LANCZOS', 'actual_scale': [1., 1.]}},
        {'augmentation_enabled': True, 'augmentation': {'resampling': 'BICUBIC', 'actual_scale': [.8, .81]}},
        {'augmentation_enabled': True, 'augmentation': {'resampling': 'LANCZOS'}},
    ]
    _, distributions, ranges = capture_distributions(metadata, records)
    assert ranges['resize_probability'] == .5
    assert distributions['resampling'][1] == {'LANCZOS': 2, 'BICUBIC': 1}
    assert distributions['resize_status'][1] == {'native': 1, 'resized': 1, 'unavailable': 1}
    assert distributions['resampling_applied'][1] == {'BICUBIC': 1}
    del metadata['sampling_scope']['policy']['capture']['resize_probability']
    assert capture_distributions(metadata, records)[2]['resize_probability'] is None


def test_elevation_eligibility_uses_recorded_flags():
    from grid_detection.dataset.analysis import elevation_eligible
    board = {'style': 'microsoft', 'appearance': {'microsoft_elevation_ratio': .2}}
    assert elevation_eligible(board)
    assert not elevation_eligible({**board, 'resolved_appearance': {'microsoft_elevation': False}})
    assert not elevation_eligible({**board, 'appearance': {'microsoft_elevation': False}})
    assert elevation_eligible({**board, 'appearance': {'microsoft_elevation': True}})
    assert not elevation_eligible({**board, 'style': 'classic'})


def test_padding_mixed_denominator_and_historical_unknowns():
    from grid_detection.dataset.analysis import padding_summary
    policy = {'padding_variation_probability': .5, 'region_padding_scale_range': [.5, 2]}
    metadata = {'sampling_scope': {'policy': {'appearance': {'padding': policy}}}}
    def board(mode, appearance):
        return {'style': 'google', 'sampling': {'appearance': {'appearance_mode': mode}}, 'appearance': appearance}
    records = [{'boards': [board('mixed', {}), board('mixed', {'region_padding_scale': None}),
                            board('mixed', {'region_padding_scale': 1.}), board('default', {})]}]
    rows, scales, probability, bounds = padding_summary(metadata, records)
    assert rows['google'] == {'native': 2, 'custom': 1}
    assert scales == [1.] and probability == .5 and bounds == [.5, 2]
    assert padding_summary({}, records)[0]['google'] == {'unavailable': 2, 'custom': 1}


def test_primary_palettes_pair_per_board_and_use_saved_thresholds():
    from grid_detection.dataset.analysis import primary_color_observations, primary_contrast_data
    records = [{'image': 'x', 'boards': [
        {'style': 'microsoft', 'sampling': {'appearance': {'color_mode': 'light', 'colorfulness': 'subtle'}},
         'appearance': {'region_background': '#000000', 'palette_override': {'covered': '#777777', 'revealed': '#ffffff', 'flag_fill': '#000000'}, 'digit_palette': ['#000000', '#777777']}},
        {'appearance': {'region_background': '#ffffff', 'palette_override': {'revealed': '#000000'}}}]}]
    observations = primary_color_observations(records)
    assert observations[0]['background'] == '#000000' and observations[1]['covered'] is None
    meta = {'sampling_scope': {'policy': {'appearance': {'color': {'min_surface_contrast': 3., 'min_background_revealed_contrast': None, 'min_foreground_contrast': 2.}}}}}
    rows = {r[0]: r for r in primary_contrast_data(meta, records)}
    assert len(rows['Covered / revealed'][1]) == 1 and rows['Covered / revealed'][2] == 3.
    assert rows['Covered / revealed'][4:] == (1, 0)
    assert rows['Background / revealed'][2:4] == (None, None)
    assert len(rows['Digits / revealed'][1]) == 1
    assert rows['Flag ink / covered'][1] == []
    assert primary_contrast_data({}, records)[0][2:4] == (None, None)
