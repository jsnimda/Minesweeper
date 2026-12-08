"""Adaptive composition tests with deterministic model outputs."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition import adaptive_recognition as adaptive
from grid_geometry.recognition.adaptive_search import SearchResult, SourceLattice
from grid_geometry.recognition.global_geometry import GlobalGeometry, GlobalResult, GlobalSettings
from grid_geometry.recognition.observation_planning import prepare_observations, observation_from_prepared
from grid_geometry.dataset.targets import PhaseGeometry, phase_targets


def stub_search(monkeypatch, image, box, *, pitch=(12.2, 7.1), scale=1.):
    tile = prepare_observations(image, box, scale=scale).tiles[0]
    fields = np.zeros((9, 384, 384), dtype=np.float32)
    observation = observation_from_prepared(tile, fields)
    trial = SimpleNamespace(prepared=tile, observation=observation)
    result = SearchResult(box, (trial,), 'accepted', scale, SourceLattice(0., 0., *pitch))
    monkeypatch.setattr(adaptive, 'search_lattice', lambda *args: result)
    return result


def fake_global(monkeypatch, *, accepted=False, geometry=True, lattice=True):
    calls = []
    def recognize(observations, shape, settings):
        calls.append((observations, shape, settings))
        geom = GlobalGeometry(np.array([2.5, 12.5, 22.5]), np.array([3.25, 13.25]), (0, 2), (0, 1)) if geometry else None
        lat = SimpleNamespace(origin_x=2.5, origin_y=3.25, pitch_x=10., pitch_y=10.) if lattice else None
        return GlobalResult(lat, geom, accepted, () if accepted else ('rejected',), np.zeros(shape), np.zeros(shape), strategy=settings.strategy)
    monkeypatch.setattr(adaptive, 'recognize_global', recognize)
    return calls


def predictor(calls):
    def predict(image):
        calls.append(image.copy())
        return np.zeros((9, *image.shape[:2]), dtype=np.float32)
    return predict


def test_unresolved_stops_before_final(monkeypatch):
    search = SearchResult((0, 0, 20, 20), (), 'trial_limit')
    monkeypatch.setattr(adaptive, 'search_lattice', lambda *args: search)
    calls = fake_global(monkeypatch)
    model_calls = []
    result = adaptive.recognize_adaptive(Image.new('RGB', (20, 20)), (0, 0, 20, 20), 3, predictor(model_calls))
    assert result.status == 'search_unresolved' and result.search is search
    assert result.plan is None and result.accepted_geometry is None and not calls and not model_calls


@pytest.mark.parametrize('strategy', ['d7.5', 'd7.6'])
def test_final_crop_and_rejected_candidate(monkeypatch, strategy):
    image = Image.new('RGB', (300, 200), 'white')
    stub_search(monkeypatch, image, (0, 0, 100, 100))
    calls = fake_global(monkeypatch)
    predicted = []
    result = adaptive.recognize_adaptive(image, (4.3, 5.5, 100.1, 100.1), 100, predictor(predicted),
                                        global_settings=GlobalSettings(strategy=strategy))
    assert result.final_crop == (-9, -3, 114, 109) and result.pitch_padding == (13, 8)
    assert result.status == 'rejected' and result.accepted_geometry is None
    assert result.candidate_geometry.columns == 2 and result.candidate_geometry.rows == 1
    np.testing.assert_allclose(result.candidate_geometry.x_edges, [-6.5, 3.5, 13.5])
    assert calls[0][2].strategy == strategy and result.global_result is not None
    assert not result.plan.tiles[0].known_mask[0, 0]
    assert result.final_model_calls == 1 and result.reused_predictions == 0


def test_exact_reuse_rebuilds_final_observation(monkeypatch):
    image = Image.new('RGB', (128, 128), 'white')
    # Final crop (0, 0, 100, 100) matches the preliminary input exactly.
    old = stub_search(monkeypatch, image, (0, 0, 100, 100), pitch=(10, 10))
    old.trials[0].observation.full_fields[5:9] = np.array([.1, .2, .3, .4])[:, None, None]
    fake_global(monkeypatch, accepted=True)
    calls = []
    result = adaptive.recognize_adaptive(image, (10, 10, 90, 90), 0, predictor(calls))
    assert result.reused_predictions == 1 and result.final_model_calls == 0 and not calls
    assert result.prediction_sources == ('preliminary',)
    assert result.observations[0] is not old.trials[0].observation
    assert result.observations[0].full_fields is old.trials[0].observation.full_fields
    np.testing.assert_allclose(result.observations[0].fields[5:9, 0, 0], [.1, .2, .3, .4])
    assert result.accepted_geometry is result.candidate_geometry


def test_same_pixels_different_mask_rebuilds_coverage(monkeypatch):
    image = Image.new('RGB', (128, 128), 'black')
    stub_search(monkeypatch, image, (0, 0, 100, 100), pitch=(10, 10))
    fake_global(monkeypatch)
    result = adaptive.recognize_adaptive(image, (-10, -10, 70, 70), 0, predictor([]))
    assert result.reused_predictions == 1
    assert result.observations[0].box == (20, 20, 100, 100)
    assert result.observations[0].known_box == (20, 20, 100, 100)


def test_downscale_multitile_and_coordinate_conversion(monkeypatch):
    image = Image.new('RGB', (1800, 1400), 'white')
    stub_search(monkeypatch, image, (0, 0, 400, 400), pitch=(16, 21), scale=.5)
    calls = fake_global(monkeypatch, accepted=True)
    result = adaptive.recognize_adaptive(image, (100.1, 100.1, 1002.1, 802.1), 0, predictor([]))
    assert result.plan.layout == (2, 1)
    assert result.final_crop == (84, 79, 1019, 824)
    sx, sy = result.actual_scale
    assert sx != sy
    assert result.candidate_geometry.x_edges[0] == pytest.approx(84 + 2.5/sx)
    assert result.candidate_geometry.y_edges[0] == pytest.approx(79 + 3.25/sy)
    assert result.final_lattice.pitch_x == pytest.approx(10/sx)
    assert len(calls[0][0]) == 2 and result.final_model_calls == 2


def test_actual_local_and_global_path(monkeypatch):
    image = Image.new('RGB', (200, 200), 'white')
    stub_search(monkeypatch, image, (0, 0, 100, 100), pitch=(12, 12))
    geometry = PhaseGeometry(28, 28, 12, 12, (28, 28, 136, 136))
    fields = phase_targets((164, 164), geometry)[0]
    def predict(canvas):
        output = np.zeros((9, 384, 384), dtype=np.float32)
        output[:, :164, :164] = fields
        return output
    result = adaptive.recognize_adaptive(image, (12, 12, 152, 152), 0, predict)
    assert result.final_crop == (0, 0, 164, 164)
    assert result.observations[0].local_valid
    assert result.global_result.lattice is not None
    assert result.global_result.geometry is not None


def test_invalid_settings_and_errors(monkeypatch):
    with pytest.raises(ValueError):
        adaptive.AdaptiveSettings(tile_size=(100, 100), overlap=100)
    image = Image.new('RGB', (200, 200), 'white')
    stub_search(monkeypatch, image, (0, 0, 100, 100))
    def bad(_):
        raise RuntimeError('predict failed')
    with pytest.raises(RuntimeError, match='predict failed'):
        adaptive.recognize_adaptive(image, (10, 10, 150, 150), 0, bad)


def test_no_final_lattice_and_unknown_exterior(monkeypatch):
    image = Image.new('RGB', (100, 100), 'white')
    stub_search(monkeypatch, image, (0, 0, 100, 100), pitch=(10, 10))
    result = adaptive.recognize_adaptive(image, (0, 0, 90, 90), 0, predictor([]))
    assert result.status == 'no_final_lattice' and result.accepted_geometry is None
    assert result.global_result.lattice is None
    assert np.isnan(result.global_result.occupancy[:10, :]).all()
    assert not result.global_result.weights[:, :10].any()
    assert not result.observations[0].local_valid


def test_reuse_can_be_disabled(monkeypatch):
    image = Image.new('RGB', (128, 128), 'white')
    stub_search(monkeypatch, image, (0, 0, 100, 100), pitch=(10, 10))
    fake_global(monkeypatch)
    calls = []
    result = adaptive.recognize_adaptive(image, (10, 10, 90, 90), 0, predictor(calls),
                                        settings=adaptive.AdaptiveSettings(reuse_preliminary=False))
    assert len(calls) == result.final_model_calls == 1 and result.reused_predictions == 0
