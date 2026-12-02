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
    board = {'final_grid_box': [0, 0, 50, 50], 'style': 'classic', 'columns': 5,
             'progress': .3, 'appearance': {'classic_bevel_ratio': .1}}
    one = item('a', [(1, grid)], [(1, grid, .8)], boards=[board], final_size=[100, 100],
               scene_mode='game', board_count=1, augmentation_enabled=True)
    old = item('b', [(1, grid)], [], board_ids=['old'])
    groups = grid_recall_groups([one, old])
    assert ('classic', 1, 1, 1.0) in groups['Board style']
    assert ('unavailable', 0, 1, 0.0) in groups['Board style']
    assert ('<12', 1, 1, 1.0) in groups['Effective cell pitch (pixels)']
    assert ('25–<50%', 1, 1, 1.0) in groups['Game progress']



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
