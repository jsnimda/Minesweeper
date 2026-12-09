"""Directed boundary retries on controlled fields and real tile transforms."""
import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.phase_evidence import compact_from_fields, compact_oracle

from grid_geometry.recognition.boundary_planning import BoundaryTilePlan
from grid_geometry.recognition.boundary_search import search_boundaries
from grid_geometry.recognition.observation_planning import prepare_observations


SIDES = ("left", "right", "top", "bottom")


def _plan(image, sides, *, box=(60, 60, 100, 100), scale=1.0):
    prepared = prepare_observations(
        image,
        box,
        scale=scale,
        tile_size=(40, 40),
        overlap=0,
    )
    return BoundaryTilePlan(prepared, sides)


def _fields(occupancy=0.0, peaks=()):
    values = np.zeros((9, 40, 40), dtype=np.float32)
    values[4] = occupancy
    for side, index in peaks:
        channel = values[5 + SIDES.index(side)]
        if side in ("left", "right"):
            channel[5:35, index] = 0.9
        else:
            channel[index, 5:35] = 0.9
    return values


def _predictor(*predictions):
    calls = []

    def predict(canvas):
        assert canvas.shape == (40, 40, 3)
        index = len(calls)
        calls.append(canvas.copy())
        return predictions[index]

    return predict, calls


@pytest.mark.parametrize(
    "side, first, second, direction, box, source_position",
    [
        ("left", 1, 29, "left", (32, 60, 72, 100), 61.5),
        ("right", 38, 10, "right", (88, 60, 128, 100), 98.5),
        ("top", 1, 29, "top", (60, 32, 100, 72), 61.5),
        ("bottom", 38, 10, "bottom", (60, 88, 100, 128), 98.5),
        # Movement follows the detected peak, not the expected side label.
        ("left", 38, 10, "right", (88, 60, 128, 100), 98.5),
    ],
)
def test_near_edge_peak_moves_seventy_percent_of_canvas(side, first, second, direction, box, source_position):
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, ((side,),))
    predict, calls = _predictor(
        _fields(peaks=((side, first),)),
        _fields(peaks=((side, second),)),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    chain = result.chains[0]
    assert chain.recovered
    assert chain.source_position == pytest.approx(source_position)
    assert [a.movement for a in chain.attempts] == [direction, None]
    assert [a.observation_index for a in chain.attempts] == [0, 1]
    assert result.observations[1].prepared.requested_box == box
    assert result.model_calls == len(calls) == 2
    assert result.additional_model_calls == 1
    assert result.initial_indices == (0,)


def test_expected_sides_only_and_central_peak_stops():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left",),))
    predict, calls = _predictor(_fields(peaks=(("left", 15), ("right", 39))))
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert len(result.chains) == 1
    assert result.chains[0].side == "left"
    assert result.chains[0].source_position == pytest.approx(75.5)
    assert len(result.chains[0].attempts) == len(calls) == 1
    assert result.additional_model_calls == 0


@pytest.mark.parametrize(
    "side, occupancy, direction, box",
    [
        ("left", 1.0, "left", (32, 60, 72, 100)),
        ("left", 0.0, "right", (88, 60, 128, 100)),
        ("right", 1.0, "right", (88, 60, 128, 100)),
        ("right", 0.0, "left", (32, 60, 72, 100)),
        ("top", 1.0, "top", (60, 32, 100, 72)),
        ("bottom", 0.0, "top", (60, 32, 100, 72)),
    ],
)
def test_missing_peak_uses_occupancy(side, occupancy, direction, box):
    image = Image.new("RGB", (200, 200))
    predict, calls = _predictor(_fields(occupancy), _fields(peaks=((side, 20),)))
    result = search_boundaries(image, _plan(image, ((side,),)), compact_oracle(predict), scale=1.0)
    chain = result.chains[0]
    assert chain.recovered
    assert chain.attempts[0].peak is None
    assert chain.attempts[0].movement == direction
    assert result.observations[1].prepared.requested_box == box
    assert len(calls) == 2


def test_ambiguous_occupancy_does_not_force_movement_or_vote():
    image = Image.new("RGB", (200, 200))
    fields = _fields(1.0)
    fields[4, :, :10] = 0.0
    predict, calls = _predictor(fields)
    result = search_boundaries(image, _plan(image, (("left",),)), compact_oracle(predict), scale=1.0)
    chain = result.chains[0]
    assert chain.status == "ambiguous_occupancy"
    assert chain.source_position is None
    assert chain.attempts[0].peak is None
    assert len(calls) == 1


def test_three_movements_maximum_no_recursive_search():
    image = Image.new("RGB", (300, 300))
    plan = _plan(image, (("left",),), box=(100, 100, 140, 140))
    predict, calls = _predictor(*[_fields(1.0) for _ in range(4)])
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert result.chains[0].status == "movement_limit"
    assert result.chains[0].source_position is None
    assert len(result.chains) == 1
    assert len(result.chains[0].attempts) == 4
    assert result.model_calls == len(calls) == 4
    assert result.additional_model_calls == 3
    assert result.observations[-1].prepared.requested_box == (16, 100, 56, 140)


def test_cycle_terminates_without_repeated_inference():
    image = Image.new("RGB", (200, 200))
    predict, calls = _predictor(_fields(1.0), _fields(0.0))
    result = search_boundaries(image, _plan(image, (("left",),)), compact_oracle(predict), scale=1.0)
    assert result.chains[0].status == "repeated_observation"
    assert result.chains[0].source_position is None
    assert result.model_calls == len(calls) == 2


def test_shared_retry_is_inferred_only_once():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left", "right"),))
    predict, calls = _predictor(
        _fields(peaks=(("left", 1), ("right", 2))),
        _fields(peaks=(("left", 29), ("right", 30))),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert result.model_calls == len(calls) == 2
    assert result.additional_model_calls == 1
    assert result.reused_observations == 1
    assert all(chain.recovered for chain in result.chains)
    assert [chain.attempts[-1].observation_index for chain in result.chains] == [1, 1]
    assert [chain.source_position for chain in result.chains] == pytest.approx([61.5, 62.5])


def test_retry_can_reuse_initial_tile():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left",), ()), box=(60, 60, 128, 100))
    predict, calls = _predictor(_fields(0.0), _fields(peaks=(("left", 20),)))
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert result.chains[0].recovered
    assert result.chains[0].attempts[-1].observation_index == 1
    assert result.model_calls == len(calls) == 2
    assert result.additional_model_calls == 0
    assert result.reused_observations == 1


def test_outside_shift_reframes_known_pixels_without_clamping():
    image = Image.new("RGB", (200, 200), "white")
    plan = _plan(image, (("left",),), box=(-2, 60, 38, 100))
    predict, calls = _predictor(
        _fields(peaks=(("left", 3),)),
        _fields(peaks=(("left", 31),)),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert result.chains[0].recovered
    assert result.chains[0].source_position == pytest.approx(1.5)
    tile = result.observations[1].prepared
    assert tile.requested_box == (-30, 60, 10, 100)
    assert not tile.known_mask[:, :30].any()
    assert tile.known_mask[:, 30:].all()
    assert np.all(calls[1][:, :30] == 0)
    assert np.all(calls[1][:, 30:] == 255)


def test_outward_search_stops_only_when_known_pixels_are_exhausted():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left",),), box=(-10, 60, 30, 100))
    # False peaks in padding never contribute, even after the regular shift.
    predict, calls = _predictor(
        _fields(1.0, peaks=(("left", 5),)),
        _fields(1.0, peaks=(("left", 25),)),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    chain = result.chains[0]
    assert chain.status == "no_known_pixels"
    assert all(attempt.peak is None for attempt in chain.attempts)
    assert chain.source_position is None
    assert len(calls) == 2
    assert result.observations[1].prepared.requested_box == (-38, 60, 2, 100)


def test_initial_predictions_are_batched_in_tile_order():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left",), ("right",)), box=(60, 60, 140, 100))
    predictions = (_fields(peaks=(("left", 12),)), _fields(peaks=(("right", 26),)))
    batches = []

    def batch(canvases, masks):
        batches.append(canvases)
        return [compact_from_fields(fields, mask) for fields, mask in zip(predictions, masks)]

    result = search_boundaries(
        image, plan, batch,
        scale=1.0,
    )
    assert len(batches) == 1 and len(batches[0]) == 2
    assert result.initial_indices == (0, 1)
    assert result.model_calls == 2
    assert result.additional_model_calls == 0
    assert [chain.source_position for chain in result.chains] == pytest.approx([72.5, 126.5])


def test_empty_initial_tile_is_not_inferred():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("left",),), box=(-80, 60, -40, 100))
    predict, calls = _predictor()
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert result.chains[0].status == "no_known_pixels"
    assert result.observations[0].compact_prediction is None
    assert result.model_calls == len(calls) == 0


def test_downscaled_retry_preserves_source_coordinates_and_prepared_image():
    image = Image.new("RGB", (300, 300))
    plan = _plan(image, (("left",),), box=(100, 100, 180, 180), scale=0.5)
    predict, calls = _predictor(
        _fields(peaks=(("left", 1),)),
        _fields(peaks=(("left", 29),)),
    )
    result = search_boundaries(
        image,
        plan,
        compact_oracle(predict),
        scale=0.5,
    )
    retry = result.observations[1]
    assert retry.prepared.requested_box == (44, 100, 124, 180)
    assert retry.prepared.crop_transform.scale_x == 0.5
    assert result.chains[0].source_position == pytest.approx(103.0)
    assert retry.compact_prediction is not None
    np.testing.assert_array_equal(np.asarray(retry.prepared.image), calls[1])
    assert len(calls) == 2


@pytest.mark.parametrize("sides", [(), (("unknown",),), (("left", "left"),)])
def test_invalid_expected_sides(sides):
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, sides)
    predict, _ = _predictor()
    with pytest.raises(ValueError, match="expected sides"):
        search_boundaries(image, plan, compact_oracle(predict), scale=1.0)


@pytest.mark.parametrize("columns, expected", [((3, 4), 64.0), ((35, 36), 96.0)])
def test_close_edge_threshold_is_inclusive(columns, expected):
    image = Image.new("RGB", (200, 200))
    fields = _fields()
    fields[5, 5:35, list(columns)] = 0.9
    predict, calls = _predictor(fields)
    result = search_boundaries(image, _plan(image, (("left",),)), compact_oracle(predict), scale=1.0)
    assert result.chains[0].recovered
    assert result.chains[0].source_position == pytest.approx(expected)
    assert len(calls) == 1


@pytest.mark.parametrize("side", ["left", "top"])
def test_collective_shift_moves_whole_group_including_recovered_tile(side):
    image = Image.new("RGB", (200, 200))
    box = (60, 60, 100, 180) if side == "left" else (60, 60, 180, 100)
    plan = _plan(image, ((side,),) * 3, box=box)
    predict, calls = _predictor(
        _fields(peaks=((side, 10),)),
        _fields(1.0),
        _fields(1.0),
        _fields(peaks=((side, 30),)),
        _fields(peaks=((side, 32),)),
        _fields(peaks=((side, 32),)),
    )
    batches = []

    def batch(canvases, masks):
        batches.append(len(canvases))
        return [compact_from_fields(predict(canvas), mask) for canvas, mask in zip(canvases, masks)]

    result = search_boundaries(
        image, plan, batch,
        scale=1.0,
    )
    assert batches == [3, 3]
    assert len(calls) == result.model_calls == 6
    assert result.additional_model_calls == 3
    for initial, retry in zip(result.observations[:3], result.observations[3:]):
        before = initial.prepared.input_to_screen((0, 0))
        after = retry.prepared.input_to_screen((0, 0))
        assert after - before == pytest.approx((-28, 0) if side == "left" else (0, -28))
    assert all(chain.recovered for chain in result.chains)
    # The recovered member's first genuine measurement remains its only vote.
    assert len(result.chains[0].attempts) == 1
    assert result.chains[0].source_position == pytest.approx(70.5)
    assert [chain.source_position for chain in result.chains[1:]] == pytest.approx([64.5, 64.5])
    assert all(chain.attempts[0].group_movement == side for chain in result.chains[1:])


def test_agreeing_central_majority_stops_group_without_inventing_missing_vote():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("top",),) * 3, box=(60, 60, 180, 100))
    predict, calls = _predictor(
        _fields(peaks=(("top", 15),)),
        _fields(peaks=(("top", 16),)),
        _fields(1.0),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0, reference_pitch=(12, 12))
    assert len(calls) == 3
    assert result.additional_model_calls == 0
    assert [chain.status for chain in result.chains] == ["recovered", "recovered", "group_resolved"]
    assert result.chains[-1].source_position is None
    assert result.chains[-1].attempts[0].movement == "top"
    assert result.chains[-1].attempts[0].group_movement is None


def test_conflicting_central_peaks_do_not_trigger_early_stop():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("top",),) * 3, box=(60, 60, 180, 100))
    predict, calls = _predictor(
        _fields(peaks=(("top", 10),)),
        _fields(peaks=(("top", 20),)),
        _fields(1.0),
        _fields(),
        _fields(),
        _fields(peaks=(("top", 30),)),
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0, reference_pitch=(12, 12))
    assert len(calls) == 6
    assert all(chain.recovered for chain in result.chains)
    assert [chain.source_position for chain in result.chains] == pytest.approx([70.5, 80.5, 62.5])


def test_opposing_group_movements_stop_without_forcing_direction():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("top",),) * 2, box=(60, 60, 140, 100))
    predict, calls = _predictor(_fields(1.0), _fields(0.0))
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert len(calls) == 2
    assert all(chain.status == "conflicting_movement" for chain in result.chains)
    assert all(chain.source_position is None for chain in result.chains)


def test_collective_retries_batch_across_sides_and_iterations():
    image = Image.new("RGB", (300, 300))
    plan = _plan(image, (("left", "top"),), box=(100, 100, 140, 140))
    predict, calls = _predictor(
        _fields(1.0),
        _fields(peaks=(("left", 30),)),
        _fields(1.0),
        _fields(peaks=(("top", 30),)),
    )
    batches = []

    def batch(canvases, masks):
        batches.append(len(canvases))
        return [compact_from_fields(predict(canvas), mask) for canvas, mask in zip(canvases, masks)]

    result = search_boundaries(
        image, plan, batch,
        scale=1.0,
    )
    assert batches == [1, 2, 1]
    assert result.model_calls == len(calls) == 4
    assert result.additional_model_calls == 3
    assert [chain.source_position for chain in result.chains] == pytest.approx([102.5, 74.5])
    assert [len(chain.attempts) for chain in result.chains] == [2, 3]
    assert [observation.prepared.requested_box for observation in result.observations[1:]] == [
        (72, 100, 112, 140),
        (100, 72, 140, 112),
        (100, 44, 140, 84),
    ]


def test_majority_movement_overrides_one_opposing_request():
    image = Image.new("RGB", (200, 200))
    plan = _plan(image, (("top",),) * 3, box=(60, 60, 180, 100))
    predict, calls = _predictor(
        _fields(1.0),
        _fields(0.0),
        _fields(1.0),
        *[_fields(peaks=(("top", 30),)) for _ in range(3)],
    )
    result = search_boundaries(image, plan, compact_oracle(predict), scale=1.0)
    assert len(calls) == 6
    assert all(chain.recovered for chain in result.chains)
    assert [chain.attempts[0].movement for chain in result.chains] == ["top", "bottom", "top"]
    assert all(chain.attempts[0].group_movement == "top" for chain in result.chains)
    assert all(chain.source_position == pytest.approx(62.5) for chain in result.chains)


@pytest.mark.parametrize("outputs, message", [
    ([], "one compact prediction per canvas"),
    ([None], "expected CompactPrediction"),
    ([_fields()], "expected CompactPrediction"),
])
def test_boundary_search_rejects_invalid_compact_batch(outputs, message):
    image = Image.new("RGB", (200, 200))
    with pytest.raises(ValueError, match=message):
        search_boundaries(
            image, _plan(image, (("left",),)),
            lambda canvases, masks: outputs, scale=1.0,
        )
