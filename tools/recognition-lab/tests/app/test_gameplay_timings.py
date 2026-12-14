import pytest

from recognition_lab.app import gameplay_controller as gameplay


def test_timing_aggregates_intervals_and_inflight_work(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(gameplay, 'perf_counter', lambda: now[0])
    timings = gameplay.GameplayTimings()
    with timings.measure('capture'):
        now[0] += .1
    with timings.measure('capture'):
        now[0] += .2
    pending = timings.begin('waiting')
    now[0] += .4
    counts, durations, total = timings.snapshot()
    assert counts['capture'] == 2 and counts['waiting'] == 1
    assert durations['capture'] == pytest.approx(.3)
    assert durations['waiting'] == pytest.approx(.4)
    assert total == pytest.approx(.7)
    now[0] += .1
    timings.end(pending)
    timings.end(pending)
    assert timings.snapshot()[1]['waiting'] == pytest.approx(.5)
    fresh = gameplay.GameplayTimings()
    assert fresh.snapshot()[0]['capture'] == 0


def test_failed_timed_call_is_recorded(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(gameplay, 'perf_counter', lambda: now[0])
    timings = gameplay.GameplayTimings()
    def fail():
        now[0] = .25
        raise ValueError('failure')
    with pytest.raises(ValueError, match='failure'):
        gameplay._timed_call(timings, 'final_analysis', fail)
    counts, durations, _ = timings.snapshot()
    assert counts['final_analysis'] == 1 and durations['final_analysis'] == pytest.approx(.25)
