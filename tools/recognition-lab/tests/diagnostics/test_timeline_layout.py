"""Timeline arithmetic preserves actual measured offsets and independent jobs."""
import pytest

from recognition_lab.diagnostics.timeline_layout import TimelineRange, event_at, layout_trace, ruler_ticks
from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan


def measured_trace():
    origin = 90_000_000_000_000

    def span(identity, parent, name, start, end, thread=10, status='completed'):
        return TraceSpan(identity, parent, name, origin + start * 1_000_000,
                         origin + end * 1_000_000, thread, 'worker', status)

    return ExecutionTrace('job-a', (
        span(0, None, 'Run All', 0, 100),
        span(1, 0, 'Detection', 2, 20),
        span(2, 0, 'Geometry', 22, 70),
        span(3, 2, 'Preliminary search', 23, 33),
        span(4, 2, 'Forward', 40, 65),
        span(5, 0, 'Numeric', 28, 35, thread=11),
        span(6, 0, 'Overlapping sibling', 50, 80),
        span(7, 6, 'Failure', 60, 64, status='failed'),
        span(8, 0, 'Instant', 90, 90),
        span(9, 0, 'Other instant', 90, 90),
    ))


def test_layout_uses_measured_gaps_overlaps_and_hierarchy():
    trace = measured_trace()
    lanes = layout_trace(trace)
    by_id = {event.span.id: (lane, event) for lane in lanes for event in lane.events}
    assert set(by_id) == set(range(10))
    assert by_id[0][1].start_ms == 0 and by_id[0][1].end_ms == 100
    assert by_id[1][1].start_ms == 2 and by_id[1][1].end_ms == 20
    assert by_id[2][1].start_ms == 22 and by_id[2][1].end_ms == 70
    assert by_id[3][1].depth == by_id[4][1].depth == 2
    assert by_id[3][1].group_id == by_id[4][1].group_id == 2
    assert by_id[5][0].thread_id == 11 and by_id[5][0].label != by_id[2][0].label
    assert by_id[2][1].start_ms < by_id[5][1].start_ms < by_id[5][1].end_ms < by_id[2][1].end_ms
    assert by_id[2][0].track != by_id[6][0].track
    assert by_id[8][0].track != by_id[9][0].track
    assert by_id[7][1].span.status == 'failed'
    for lane in lanes:
        assert all(a.end_ms <= b.start_ms for a, b in zip(lane.events, lane.events[1:]))
    assert layout_trace(trace) == lanes


def test_hit_testing_distinguishes_gaps_intervals_and_instant_markers():
    lanes = layout_trace(measured_trace())
    lane = next(lane for lane in lanes if any(e.span.id == 1 for e in lane.events))
    assert event_at(lane, 12).span.id == 1
    assert event_at(lane, 21) is None
    assert event_at(lane, 21.8, .3).span.id == 2
    assert event_at(lane, 70.1, .2).span.id == 2
    instant_lane = next(lane for lane in lanes if any(e.span.id == 8 for e in lane.events))
    assert event_at(instant_lane, 90).span.id == 8
    assert event_at(instant_lane, 90.1, .2).span.id == 8
    assert event_at(instant_lane, 91, .2) is None


def test_zoom_pan_and_reveal_use_one_job_time_origin():
    fit = TimelineRange.fit(100)
    assert (fit.start_ms, fit.end_ms, fit.zoom_factor) == (0, 100, 1)
    view = fit.zoom(2, .25)
    assert (view.start_ms, view.end_ms, view.zoom_factor) == (12.5, 62.5, 2)
    assert view.pan_to(-10).start_ms == 0
    assert view.pan_to(1000).end_ms == 100
    assert view.reveal(30, 40) is view
    assert view.reveal(90, 95).end_ms == 100
    assert view.reveal(5, 15).start_ms == 5
    assert view.reveal(0, 100) is view
    assert view.zoom(.001) == fit
    assert fit.zoom(1e12).width_ms == pytest.approx(.001)
    with pytest.raises(ValueError):
        view.zoom(0)


def test_ruler_and_zero_duration_remain_finite_without_fabricated_bar():
    assert ruler_ticks(TimelineRange.fit(100), 5) == tuple((n, str(n)) for n in range(0, 101, 20))
    small = TimelineRange.fit(.001).zoom(2)
    ticks = ruler_ticks(small)
    assert ticks and all(small.start_ms <= value <= small.end_ms + 1e-12 for value, _ in ticks)
    assert len({label for _, label in ticks}) == len(ticks)
    span = TraceSpan(0, None, 'instant', 123, 123, 10, 'worker', 'completed')
    lanes = layout_trace(ExecutionTrace('zero', (span,)))
    event = lanes[0].events[0]
    assert event.start_ms == event.end_ms == span.duration_ms == 0
    view = TimelineRange.fit(span.duration_ms)
    assert view.width_ms == 1e-6 and view.zoom(10) == view
    assert ruler_ticks(view) == ((0., '0.000000'), (1e-6, '0.000001'))


def test_continuous_navigation_and_interval_edges():
    full = TimelineRange.fit(100)
    view = full
    for _ in range(200):
        view = view.zoom(1.01, .32)
    assert view.time_at(.32) == pytest.approx(32, abs=1e-12)
    assert view.zoom_factor == pytest.approx(1.01 ** 200)
    assert view.resize_left(100).end_ms == pytest.approx(view.end_ms)
    assert view.resize_right(0).start_ms == view.start_ms
    assert view.resize_right(0).width_ms == view.minimum_ms
    assert full.fit_interval(20, 60) == TimelineRange(100, 16, 48)
    tiny = full.fit_interval(90, 90)
    assert tiny.width_ms == tiny.minimum_ms
    assert tiny.pan_pixels(.1, 1000).start_ms > tiny.start_ms
    assert tiny.pan_pixels(1e9, 100).end_ms == 100
    assert TimelineRange.fit(float('nan')) == TimelineRange.fit(-1)


def test_measurement_bounds_and_instant():
    from recognition_lab.diagnostics.timeline_layout import Measurement, format_offset

    assert Measurement.between(120, -1, 100) == Measurement(0, 100)
    assert Measurement(5, 10).translate(-20, 100) == Measurement(0, 5)
    instant = Measurement.between(3, 3, 100)
    assert instant.duration_ms == 0
    assert instant.translate(200, 100) == Measurement(100, 100)
    assert format_offset(.000001) == '1 ns'
