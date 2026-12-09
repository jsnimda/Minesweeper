"""Numerical frequency and activated-field contracts."""
import numpy as np
import pytest


@pytest.mark.parametrize("channel", range(9))
def test_all_prediction_channels_are_validated(channel):
    from grid_geometry.recognition.frequency import _fields

    fields = np.zeros((9, 8, 10), dtype=np.float32)
    assert _fields(fields).shape == (9, 8, 10)
    fields[channel, 2, 3] = np.nan
    with pytest.raises(ValueError):
        _fields(fields)
    fields[channel, 2, 3] = 1.1
    with pytest.raises(ValueError):
        _fields(fields)
    fields[channel, 2, 3] = -1.1 if channel < 4 else -.01
    with pytest.raises(ValueError):
        _fields(fields)


def test_historical_prediction_shape_is_rejected():
    from grid_geometry.recognition.frequency import _fields

    with pytest.raises(ValueError, match="9"):
        _fields(np.zeros((5, 8, 10), dtype=np.float32))
    with pytest.raises(ValueError):
        _fields(np.zeros((9, 1, 10), dtype=np.float32))


@pytest.mark.parametrize("pitch", [6.3, 12.3, 25.0, 31.7, 63.2])
def test_interpolated_fft_peak_on_noninteger_periods(pitch):
    from grid_geometry.recognition.frequency import _proposals, _refine

    positions = np.arange(384) + 0.5
    origin = 2.75
    signal = np.exp(2j * np.pi * (positions - origin) / pitch)
    support = np.ones_like(positions)
    # Partial occupancy support should still allow the same frequency fit.
    support[:35] = support[-21:] = 0
    centers, step, refined = _proposals(signal, support, 6.0, 64.0, 4, interpolate=True)
    candidates = _refine(signal, support, centers, step, 6.0, 64.0, interpolated=refined)
    best = max(candidates, key=lambda candidate: candidate.coherence)
    assert best.pitch == pytest.approx(pitch, rel=0.001)
    assert best.coherence > 0.999
    assert abs((best.origin_mod_pitch - origin + pitch / 2) % pitch - pitch / 2) < 0.2
