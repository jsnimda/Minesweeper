from recognition_lab.recognition.game_association import associate_games
from recognition_lab.recognition.results import Detection


def d(name, box):
    return Detection(name, .9, box)


def board(x, width=160, height=160):
    return [d('game_region', (x, 0, x + width, height + 50)),
            d('game_content', (x + 5, 5, x + width - 5, height + 45)),
            d('grid', (x + 10, 45, x + width - 10, height + 40)),
            d('mine_counter', (x + 10, 10, x + 35, 30)),
            d('timer', (x + width - 35, 10, x + width - 10, 30)),
            d('reset_button', (x + width / 2 - 8, 10, x + width / 2 + 8, 30))]


def check_partition(ds, result):
    indices = [i for game in result.games for i in game.detection_indices] + list(result.unassociated_indices)
    assert sorted(indices) == list(range(len(ds)))
    assert len(indices) == len(set(indices))


def test_single_complete():
    ds = board(0)
    result = associate_games(ds)
    assert result.games[0].detection_indices == tuple(range(6))
    assert not result.unassociated_indices
    check_partition(ds, result)


def test_interleaved_intermediate_and_expert():
    # Approximate 16x16 and 30x16 boards with their controls above the grids.
    left, right = board(0, 256, 256), board(300, 480, 256)
    ds = [item for pair in zip(right, left) for item in pair]
    result = associate_games(ds)
    assert [g.anchor_index for g in result.games] == [1, 0]
    assert result.games[0].detection_indices == (1, 3, 5, 7, 9, 11)
    assert result.games[1].detection_indices == (0, 2, 4, 6, 8, 10)
    assert all(ds[i] is original for i, original in zip(result.games[0].detection_indices, left))
    assert all(ds[i] is original for i, original in zip(result.games[1].detection_indices, right))
    assert result == associate_games(ds)
    check_partition(ds, result)


def test_missing_region_uses_content_and_missing_content_uses_region():
    ds = board(0)[1:] + [x for x in board(300) if x.name != 'game_content']
    result = associate_games(ds)
    assert [ds[g.anchor_index].name for g in result.games] == ['game_region', 'game_content']
    assert not result.unassociated_indices
    check_partition(ds, result)


def test_grid_fallback_and_missing_components():
    ds = [board(0)[2], board(0)[3]] + [x for x in board(300) if x.name not in ('grid', 'timer', 'reset_button')]
    result = associate_games(ds)
    assert len(result.games) == 2
    assert result.unassociated_indices == (1,)
    check_partition(ds, result)


def test_adjacent_outside_and_partial_overlap():
    ds = [d('game_region', (0, 0, 100, 100)), d('game_region', (100, 0, 200, 100)),
          d('timer', (85, 10, 105, 20)), d('grid', (2, 40, 101, 90)),
          d('reset_button', (220, 0, 230, 10)), d('timer', (90, 20, 100, 30))]
    result = associate_games(ds)
    assert result.unassociated_indices == (2, 4)
    assert result.games[0].detection_indices == (0, 3, 5)
    check_partition(ds, result)


def test_overlapping_regions_and_duplicate_predictions():
    ds = [d('game_region', (0, 0, 100, 100)), d('game_region', (0, 0, 100, 100)),
          d('grid', (10, 30, 90, 90)), d('timer', (70, 10, 90, 20)),
          d('timer', (70, 10, 90, 20))]
    result = associate_games(ds)
    assert len(result.games) == 2
    assert result.unassociated_indices == (2, 3, 4)
    check_partition(ds, result)


def test_duplicate_components_preserved():
    ds = board(0) + [board(0)[3]]
    result = associate_games(ds)
    assert result.games[0].detection_indices == tuple(range(7))
    check_partition(ds, result)


def test_empty_invalid_and_unknown():
    assert associate_games([]).games == ()
    ds = [d('grid', (0, 0, 0, 10)), d('other', (0, 0, 10, 10))]
    assert associate_games(ds).unassociated_indices == (0, 1)
    check_partition(ds, associate_games(ds))


def test_overlapping_games_clear_and_ambiguous_components():
    ds = [d('game_region', (0, 0, 110, 100)), d('game_region', (100, 0, 210, 100)),
          d('game_content', (5, 5, 105, 95)), d('game_content', (105, 5, 205, 95)),
          d('grid', (10, 40, 108, 90)), d('grid', (102, 40, 200, 90)),
          d('timer', (95, 10, 108, 20)), d('reset_button', (102, 10, 115, 20)),
          d('timer', (102, 20, 108, 30)), d('timer', (94, 20, 116, 30)),
          d('timer', (80, 90, 140, 110))]
    result = associate_games(ds)
    assert result.games[0].detection_indices == (0, 2, 4, 6)
    assert result.games[1].detection_indices == (1, 3, 5, 7)
    assert result.unassociated_indices == (8, 9, 10)
    check_partition(ds, result)


def test_threshold_boundaries_and_scores():
    # A contains 80% of the timer and B contains 60%: both inclusive limits.
    ds = [d('game_region', (0, 0, 80, 10)), d('game_region', (40, 0, 100, 10)),
          d('timer', (0, 0, 100, 10))]
    assert associate_games(ds).games[0].detection_indices == (0, 2)
    ds[0] = d('game_region', (0, 0, 79, 10))
    assert associate_games(ds).unassociated_indices == (2,)
    ds[0] = d('game_region', (0, 0, 80, 10))
    ds[1] = d('game_region', (39, 0, 100, 10))
    assert associate_games(ds).unassociated_indices == (2,)


def test_center_rejection_does_not_choose_runner_up(monkeypatch):
    # Exercise the independent center guard with synthetic scores; for ordinary
    # axis-aligned boxes 80% containment already implies center containment.
    import recognition_lab.recognition.game_association as module
    ds = [d('game_region', (0, 0, 10, 10)), d('timer', (20, 0, 30, 10))]
    monkeypatch.setattr(module, '_containment', lambda inner, outer: 1.0)
    assert module.associate_games(ds).unassociated_indices == (1,)


def test_fallback_with_incidental_overlap_and_ambiguous_suppression():
    ds = [d('grid', (205, 30, 305, 90)), d('game_content', (95, 0, 205, 100)),
          d('game_region', (0, 0, 100, 100)), d('game_region', (0, 0, 100, 100)),
          d('game_content', (10, 10, 90, 90)), d('grid', (20, 20, 80, 80))]
    result = associate_games(ds)
    assert {g.anchor_index for g in result.games} == {0, 1, 2, 3}
    assert result.unassociated_indices == (4, 5)
    check_partition(ds, result)


def test_three_games_missing_middle_reset_interleaved():
    boards = [board(0), board(300), board(600)]
    boards[1] = boards[1][:-1]
    ds = [boards[b][i] for i in range(6) for b in (2, 1, 0) if i < len(boards[b])]
    result = associate_games(ds)
    resets = [[ds[i] for i in game.detection_indices if ds[i].name == 'reset_button']
              for game in result.games]
    assert resets == [[boards[0][-1]], [], [boards[2][-1]]]
    assert resets[2][0] is boards[2][-1]
    check_partition(ds, result)


def test_nonfinite_boxes_are_unassociated():
    ds = [d('game_region', (0, 0, 100, 100)), d('grid', (0, 0, float('nan'), 5)),
          d('timer', (0, 0, float('inf'), 10)), d('timer', (0, 0, 0, 10))]
    assert associate_games(ds).unassociated_indices == (1, 2, 3)
    check_partition(ds, associate_games(ds))
