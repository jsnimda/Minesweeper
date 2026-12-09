"""Preliminary search contracts without a checkpoint or device."""

import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.phase_evidence import compact_oracle

from grid_geometry.recognition import adaptive_search as search
from grid_geometry.recognition.observation_planning import known_rectangle
from grid_geometry.dataset.targets import PhaseGeometry, phase_targets


def fake_handoff(monkeypatch, accepted_at=None):
    calls = []

    def handoff(tile, fields, **kwargs):
        index = len(calls)
        calls.append(tile)
        box = known_rectangle(tile.known_mask)
        lattice = None
        if index == accepted_at:
            origin = tile.input_to_screen((box[0] + 3.25, box[1] + 4.75))
            pitch = tile.pitch_to_screen((12.5, 14.5))
            lattice = search.SourceLattice(*origin, *pitch)
        return search.PreliminaryPhaseObservation(
            lattice, box, fields, () if lattice else ('rejected',),
        )

    monkeypatch.setattr(search, '_phase_observation', handoff)
    return calls


def predictor(calls):
    def predict(image):
        calls.append(image)
        return np.zeros((9, image.shape[0], image.shape[1]), dtype=np.float32)
    return compact_oracle(predict)


@pytest.mark.parametrize('success', [0, 1, 3])
def test_first_locally_accepted_scale(monkeypatch, success):
    fake_handoff(monkeypatch, success)
    calls = []
    result = search.search_lattice(Image.new('RGB', (4000, 4000)), (0, 0, 4000, 4000), 0, predictor(calls))
    assert result.termination == 'accepted' and result.selected_scale == .5**success
    assert len(calls) == success+1 and result.lattice is not None
    assert result.trials[-1].local_accepted


def test_exhaustion_and_errors(monkeypatch):
    fake_handoff(monkeypatch)
    calls = []
    result = search.search_lattice(Image.new('RGB', (2000, 2000)), (0, 0, 2000, 2000), 0, predictor(calls), search.SearchSettings(max_trials=2))
    assert result.termination == 'trial_limit' and len(calls) == 2
    assert result.lattice is None and result.selected_scale is None
    def bad(_):
        raise RuntimeError('inference failure')
    with pytest.raises(RuntimeError, match='inference failure'):
        search.search_lattice(Image.new('RGB', (10, 10)), (0, 0, 10, 10), 0, compact_oracle(bad))


@pytest.mark.parametrize('box,expected', [((0, 0, 100, 80), 2), ((0, 0, 400, 300), 3),
                                          ((0, 0, 1500, 600), 4)])
def test_coverage_and_retry(monkeypatch, box, expected):
    fake_handoff(monkeypatch)
    calls = []
    result = search.search_lattice(Image.new('RGB', (1600, 1600)), box, 0, predictor(calls))
    assert len(calls) == expected and result.termination == 'domain_coverage_limit'
    assert result.trials[-2].covers_domain and result.trials[-1].covers_domain
    for trial in result.trials:
        a, b, c, d = trial.source_box
        x, y, z, w = result.domain
        assert x <= a < c <= z and y <= b < d <= w
        assert trial.prepared.image.size == (384, 384)


def test_fractional_domain_offsets_and_actual_scale(monkeypatch):
    fake_handoff(monkeypatch, 1)
    calls = []
    result = search.search_lattice(Image.new('RGB', (300, 300)), (-10.2, -8.4, 390.1, 293.4), 0, predictor(calls))
    assert result.domain == (-11, -9, 391, 294)
    trial = result.trials[-1]
    assert trial.source_box == result.domain and trial.scaled_size == (201, 152)
    assert trial.actual_scale == pytest.approx((.5, 152/303))
    kx, ky = trial.known_box[:2]
    expected = trial.prepared.input_to_screen((kx+3.25, ky+4.75))
    assert (result.lattice.origin_x, result.lattice.origin_y) == pytest.approx(expected)
    assert (result.lattice.pitch_x, result.lattice.pitch_y) == pytest.approx(trial.source_pitch)
    assert not trial.prepared.known_mask[0, 0]
    assert not trial.prepared.known_mask[-1, -1]


def test_actual_compact_lattice_on_partial_board():
    # The left edge is cropped through the board: local acceptance is enough.
    geometry = PhaseGeometry(40.25, 38.75, 12, 12, (40.25, 38.75, 148.25, 146.75))
    fields = phase_targets((189, 188), geometry)[0][:, :, 50:]
    image = Image.new('RGB', (139, 188))
    def predict(canvas):
        result = np.zeros((9, 384, 384), dtype=np.float32)
        result[:, :188, :139] = fields
        return result
    result = search.search_lattice(image, (0, 0, 139, 188), 0, compact_oracle(predict))
    assert result.termination == 'accepted'
    assert result.trials[0].local_accepted
    assert result.trials[0].observation.compact_prediction is not None
    assert result.lattice.pitch_x == pytest.approx(12, rel=.02)


@pytest.mark.parametrize('kwargs', [dict(initial_scale=0), dict(initial_scale=1.1),
    dict(scale_multiplier=1), dict(max_trials=0), dict(post_coverage_trials=-1), dict(input_size=(0, 384))])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        search.SearchSettings(**kwargs)


def test_invalid_box_and_padding():
    image = Image.new('RGB', (10, 10))
    for box, pad in [((0, 0, 0, 1), 0), ((0, 0, 1, float('nan')), 0), ((0, 0, 1, 1), -1)]:
        with pytest.raises(ValueError):
            search.search_lattice(image, box, pad, lambda canvases, masks: [])


def test_empty_known_area_and_padding():
    calls = []
    image = Image.new('RGB', (20, 20), 'white')
    result = search.search_lattice(image, (30, 30, 40, 40), 0, predictor(calls))
    assert result.lattice is None and len(result.trials) == 2
    assert all(t.known_box is None and not t.local_accepted for t in result.trials)
    assert not result.trials[0].prepared.known_mask.any()
    small = search.search_lattice(image, (0, 0, 20, 20), 0, predictor([]), search.SearchSettings(max_trials=1))
    assert small.termination == 'trial_limit'
    mask = small.trials[0].prepared.known_mask
    assert mask[:20, :20].all() and not mask[20:, :].any() and not mask[:, 20:].any()


def test_success_when_first_trial_covers_domain(monkeypatch):
    fake_handoff(monkeypatch, 0)
    calls = []
    result = search.search_lattice(Image.new('RGB', (100, 100)), (0, 0, 100, 100), 0, predictor(calls))
    assert result.trials[0].covers_domain and len(calls) == 1


@pytest.mark.parametrize("outputs, message", [
    ([], "one compact prediction per canvas"),
    ([np.zeros((9, 32, 32), dtype=np.float32)], "expected CompactPrediction"),
])
def test_preliminary_rejects_invalid_compact_batch(outputs, message):
    with pytest.raises(ValueError, match=message):
        search.search_lattice(
            Image.new("RGB", (32, 32)), (0, 0, 32, 32), 0,
            lambda canvases, masks: outputs,
            search.SearchSettings(input_size=(32, 32), max_trials=1),
        )
