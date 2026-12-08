import pytest
from grid_detection.diagnostics import box_iou, class_summary, grid_recall_groups, match_image, rank_failures, representative


def item(name, gt, predictions, threshold=.5, **record):
    return {'record': {'image': name, **record}, 'gt': gt, 'predictions': predictions,
            'matching': match_image(gt, predictions, threshold)}


def test_class_aware_one_to_one_matching_and_ties():
    box = (0, 0, 1, 1)
    m = match_image([(1, box), (1, box)], [(1, box, .7), (1, box, .9)])
    assert m['matches'] == [(0, 1, 1.0), (1, 0, 1.0)]
    assert not m['missed'] and not m['false_positives']
    assert box_iou((0, 0, 0, 0), box) == 0


def test_duplicates_and_nested_classes_do_not_confuse():
    whole, nested = (0, 0, 1, 1), (.2, .2, .4, .4)
    gt = [(0, whole), (1, nested)]
    pred = [(0, whole, .9), (0, whole, .8), (1, nested, .7)]
    m = match_image(gt, pred)
    assert m['duplicates'] == [(0, 1, 1.0)]
    assert m['false_positives'] == [1] and not m['confusion']


def test_confusion_requires_unmatched_ground_truth_and_prediction():
    box = (0, 0, 1, 1)
    m = match_image([(1, box)], [(2, box, .8)])
    assert m['confusion'] == [(0, 0, 1.0)]
    assert m['missed'] == [0] and m['false_positives'] == [0]
    m = match_image([(0, box), (1, box)], [(0, box, .9)])
    assert not m['confusion']


def test_low_iou_is_not_a_match_and_failure_ranking():
    box = (0, 0, 1, 1)
    low = item('b', [(1, box)], [(1, (.5, 0, 1.5, 1), .8)])
    miss = item('a', [(1, box), (2, box)], [])
    assert low['matching']['low_iou'][0][2] == pytest.approx(1/3)
    assert not low['matching']['matches']
    assert [x['record']['image'] for x in rank_failures([low, miss], 'missed', 10)] == ['a', 'b']
    assert rank_failures([low, miss], 'localization', 1) == [low]
    assert rank_failures([low, miss], 'false_positives', 1) == [low]


def test_empty_cases_and_summary():
    assert not representative([], 5)
    assert not rank_failures([], 'missed', 10)
    assert not grid_recall_groups([])
    assert class_summary([])[0] == ('game_region', 0, 0, 0, None, None)
    assert match_image([], [])['matches'] == []


def test_grid_groups_join_geometry_and_handle_missing_metadata():
    grid = (0, 0, .5, .5)
    board = {'final_grid_box': [0, 0, 50, 50], 'style': 'classic', 'rows': 5, 'columns': 5,
             'progress': .3, 'cell_width': 20, 'cell_height': 16, 'pitch_x': 24, 'pitch_y': 18}
    one = item('a', [(1, grid)], [(1, grid, .8)], boards=[board], final_size=[100, 100],
               scene_mode='game', board_count=1, augmentation_enabled=True,
               augmentation={'actual_scale': [.5, .8]})
    old = item('b', [(1, grid)], [], board_ids=['old'])
    groups = grid_recall_groups([one, old])
    assert ('classic', 1, 1, 0, 1.0, 1.0) in groups['Rendering style']
    assert ('unavailable', 1, 0, 1, 0.0, None) in groups['Rendering style']
    assert ('10–<15', 1, 1, 0, 1.0, 1.0) in groups['Effective cell size (px)']
    assert ('10–<15', 1, 1, 0, 1.0, 1.0) in groups['Effective grid pitch (px)']
    assert ('30–<40', 1, 1, 0, 1.0, 1.0) in groups['Sampled progress (%)']


def test_loads_filtered_predictions_without_inference(tmp_path):
    from grid_detection.diagnostics import collect_diagnostics
    (tmp_path / 'one.txt').write_text('1 0.5 0.5 1 1\n')
    records = [{'image': 'one.png', 'label': 'one.txt', 'split': 'test'}]
    predictions = {'one.png': [(1, (0, 0, 1, 1), .8)]}
    result = collect_diagnostics(records, tmp_path, predictions, 'test')
    assert len(result[0]['matching']['matches']) == 1
    with pytest.raises(ValueError, match='coverage'):
        collect_diagnostics(records, tmp_path, {}, 'test')


def test_class_specific_failure_ranking():
    box = (0, 0, 1, 1)
    a = item('a', [(1, box), (1, box)], [])
    b = item('b', [(1, box), (2, box), (2, box), (2, box)], [])
    assert rank_failures([b, a], 'missed', 1, class_id=1) == [a]
    assert rank_failures([a, b], 'missed', 1, class_id=2) == [b]
    confusion = item('c', [(1, box)], [(2, box, .9)])
    assert rank_failures([confusion], 'confusion', 1, class_id=1) == [confusion]
    assert not rank_failures([confusion], 'confusion', 1, class_id=2)


def test_operating_point_summary_and_distributions():
    from grid_detection.diagnostics import diagnostic_distributions, operating_point_summary

    box = (0, 0, 1, 1)
    example = item('a', [(1, box), (1, box), (2, box)],
                   [(1, box, .9), (1, box, .7), (0, box, .3)])
    rows = operating_point_summary([example])
    grid = rows[1]
    assert grid[:6] == ('grid', 2, 2, 2, 0, 0)
    assert grid[6:] == (1, 1, 1, 1, 1)
    assert rows[-1][:6] == ('Overall (micro)', 3, 3, 2, 1, 1)
    assert rows[-1][6:9] == pytest.approx((2/3, 2/3, 2/3))
    assert rows[2][6:] == (None, 0, 0, None, None)
    overlaps, confidence = diagnostic_distributions([example])
    assert overlaps['grid'] == [1, 1]
    assert confidence == {'TP': [.9, .7], 'FP': [.3]}
    assert operating_point_summary([])[-1][6:] == (None, None, None, None, None)


def test_diagnostic_distribution_plots_handle_empty_and_populated(monkeypatch):
    from grid_detection import visualize

    shown = []
    monkeypatch.setattr(visualize.plt, 'show', lambda: shown.append(True))
    visualize.show_diagnostic_distributions([])
    box = (0, 0, 1, 1)
    visualize.show_diagnostic_distributions([item('a', [(1, box)], [(1, box, .8), (0, box, .2)])])
    assert len(shown) == 2
    visualize.plt.close('all')


def test_localization_threshold_counts_and_ranking():
    from grid_detection.diagnostics import failure_events

    box = (0, 0, 1, 1)
    def example(name, overlap, *, low=False, cls=1):
        result = item(name, [(cls, box)], [(cls, box, .8)])
        result['matching']['matches'] = [] if low else [(0, 0, overlap)]
        result['matching']['low_iou'] = [(0, 0, overlap)] if low else []
        return result
    low = example('low', .3, low=True)
    below = example('below', .899)
    boundary = example('boundary', .9)
    perfect = example('perfect', 1)
    others = example('other', .6, cls=2)
    examples = [perfect, boundary, below, low, others]
    assert failure_events(below, 'localization', 1, localization_iou=.9) == [(0, 0, .899)]
    assert not failure_events(boundary, 'localization', 1, localization_iou=.9)
    assert failure_events(low, 'localization', 1, localization_iou=.9) == [(0, 0, .3)]
    assert rank_failures(examples, 'localization', 10, localization_iou=.9) == [low, others, below]
    assert rank_failures(examples, 'localization', 10, class_id=1, localization_iou=.9) == [low, below]
    assert rank_failures(examples, 'localization', 0, localization_iou=.9) == []
    assert rank_failures([boundary, perfect], 'localization', 3, localization_iou=.9) == []


def test_gallery_failure_counts_ignore_display_limit(capsys, tmp_path):
    from grid_detection.visualize import show_gallery

    box = (0, 0, 1, 1)
    failed = item('a', [(1, box)], [(1, (.2, 0, 1.2, 1), .8)])
    show_gallery([failed], tmp_path, category='localization', class_id=1, limit=0, localization_iou=.9)
    assert '1 associated objects across 1 images; displaying 0 images.' in capsys.readouterr().out


def test_grid_association_order_ambiguity_and_counts():
    left, right = (0, 0, .4, .4), (.6, .6, 1, 1)
    boards = [{'final_grid_box': [60, 60, 100, 100], 'style': 'right', 'rows': 10, 'columns': 20},
              {'final_grid_box': [0, 0, 40, 40], 'style': 'left', 'rows': 5, 'columns': 5}]
    scene = item('a', [(1, left), (1, right)], [(1, left, .9)], boards=boards, final_size=[100, 100])
    groups = grid_recall_groups([scene])
    assert ('left', 1, 1, 0, 1., 1.) in groups['Rendering style']
    assert ('right', 1, 0, 1, 0., None) in groups['Rendering style']
    assert sum(row[1] for row in groups['Rows']) == 2
    ambiguous = item('b', [(1, left)], [(1, left, .8)], boards=[boards[1], boards[1]], final_size=[100, 100])
    assert grid_recall_groups([ambiguous])['Rendering style'] == [('unavailable', 1, 1, 0, 1., 1.)]


def test_group_bins_capture_metadata_and_mean_iou():
    from grid_detection.diagnostics import _fixed, _log_bin

    assert _fixed(5, 5)[2] == '5–<10'
    assert _fixed(100, 10, endpoint=100)[2] == '100%'
    assert sorted([_fixed(15, 5), _fixed(5, 5), _fixed(10, 5)])[0][2] == '5–<10'
    assert _log_bin(1, base=2)[2] == '1–<2'
    box = (0, 0, 1, 1)
    board = {'final_grid_box': [0, 0, 100, 100], 'sampling': {'appearance': {'appearance_mode': 'mixed', 'color_mode': 'dark'}}}
    native = item('a', [(1, box)], [(1, box, .8)], boards=[board], final_size=[100, 100], augmentation_enabled=False)
    resized = item('b', [(1, box)], [], boards=[board], final_size=[100, 100], augmentation_enabled=True,
                   augmentation={'actual_scale': [.5, .8], 'resampling': 'lanczos', 'jpeg_quality': 80})
    missing = item('c', [(1, box)], [], boards=[board], final_size=[100, 100])
    groups = grid_recall_groups([native, resized, missing])
    assert [r[0] for r in groups['Native / resized']] == ['native', 'resized', 'unavailable']
    assert [r[0] for r in groups['JPEG quality']] == ['80', 'no JPEG', 'unavailable']
    assert groups['Applied resampling'] == [('lanczos', 1, 0, 1, 0., None)]
    assert groups['Sampled color mode'] == [('dark', 3, 1, 2, 1/3, 1.)]


def test_negative_scenes_and_object_size_groups():
    from grid_detection.diagnostics import negative_scene_summary, object_size_groups
    from grid_detection.dataset.yolo import YOLO_CLASSES

    box = (0, 0, .1, .1)
    negative = item('negative', [], [(1, box, .8), (1, box, .7), (2, box, .6)])
    quiet = item('quiet', [], [])
    positive = item('positive', [(i, box) for i in range(6)], [(0, box, .9)])
    summary = negative_scene_summary([negative, quiet, positive])
    assert (summary['images'], summary['false_alarm_images'], summary['false_alarm_rate'],
            summary['mean_false_positives']) == (2, 1, .5, 1.5)
    assert summary['per_class']['grid'] == 2
    groups = object_size_groups([positive])
    assert tuple(groups) == YOLO_CLASSES
    assert all(sum(row[1] for row in groups[name]) == 1 for name in YOLO_CLASSES)
    assert groups['game_region'][0][2:] == (1, 0, 1., 1.)
    assert groups['grid'][0][2:] == (0, 1, 0., None)
    assert negative_scene_summary([])['false_alarm_rate'] is None
    assert all(not rows for rows in object_size_groups([]).values())
