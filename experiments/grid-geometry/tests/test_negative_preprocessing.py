"""Negative observation geometry and supervision contracts."""
import random

from PIL import Image
import pytest

from grid_geometry.dataset import negative_preprocessing as negative
from grid_geometry.dataset.targets import known_mask_from_metadata, phase_targets


@pytest.mark.parametrize('scale', [1., .5])
def test_ordinary_negative_one_tile_and_targets(monkeypatch, scale):
    monkeypatch.setattr(negative, 'choose', lambda rng, weights: scale)
    image = Image.new('RGB', (900, 700), 'white')
    tile, geometry, meta = negative.preprocess_negative(image, {'boards': []}, {'objective': 'negative'}, random.Random(2))
    assert tile.size == (384, 384) and geometry is None
    assert meta['nominal_scale'] == scale
    assert meta['requested_crop'][2] - meta['requested_crop'][0] == min(900, round(384 / scale))
    assert meta['selected_tile_box'] == (0, 0, 384, min(384, round(700 * scale)))
    targets, phase_mask, occupancy_mask = phase_targets(tile.size, geometry, known_mask=known_mask_from_metadata(tile.size, meta))
    assert not targets.any() and not phase_mask.any()
    assert occupancy_mask.mean() == pytest.approx(meta["known_pixel_fraction"])
    assert meta['known_box'][0:2] == (0, 0)


def test_hard_negative_focuses_visible_application_and_preserves_provenance(monkeypatch):
    monkeypatch.setattr(negative, 'choose', lambda rng, weights: .5)
    app = {'type': 'sudoku', 'seed': 42, 'window_index': 1, 'native_bounds': (20, 30, 1020, 830),
           'captured_bounds': (10, 15, 510, 415), 'captured_visible_bounds': (10, 15, 450, 400)}
    provenance = {'objective': 'hard_negative', 'designated_application': app}
    image = Image.new('RGB', (900, 700))
    tile, geometry, meta = negative.preprocess_negative(image, {'boards': []}, provenance, random.Random(4))
    assert tile.size == (384, 384) and geometry is None
    assert meta['designated_application'] == app
    assert meta['visible_application_coverage'] >= .25
    assert meta['application_fraction_of_crop'] > 0
    assert meta['actual_scale'] == (384 / 768, 350 / 700)
    assert negative.preprocess_negative(image, {'boards': []}, provenance, random.Random(4))[2] == meta


@pytest.mark.parametrize('provenance,boards', [
    ({'objective': 'negative'}, [{}]),
    ({'objective': 'positive'}, []),
    ({'objective': 'hard_negative'}, []),
    ({'objective': 'hard_negative', 'designated_application': {'captured_visible_bounds': (800, 0, 900, 50)}}, []),
    ({'objective': 'hard_negative', 'designated_application': {'captured_visible_bounds': (2, 2, 8, 8)}}, []),
])
def test_unusable_sources_are_rejected(provenance, boards):
    with pytest.raises(ValueError):
        negative.preprocess_negative(Image.new('RGB', (100, 100)), {'boards': boards}, provenance, random.Random(1))


def test_small_screenshot_padding_is_excluded_from_supervision(monkeypatch):
    monkeypatch.setattr(negative, 'choose', lambda rng, weights: 1.)
    tile, geometry, meta = negative.preprocess_negative(
        Image.new('RGB', (100, 80), 'white'), {'boards': []}, {'objective': 'negative'}, random.Random(1))
    assert meta['requested_crop'] == (0, 0, 100, 80)
    assert tile.getpixel((150, 150)) == (0, 0, 0)
    targets, phase_mask, occupancy_mask = phase_targets(tile.size, geometry, known_mask=known_mask_from_metadata(tile.size, meta))
    assert not occupancy_mask[150, 150] and not phase_mask[150, 150]
    assert occupancy_mask[0, 0] and targets[4, 0, 0] == 0


def test_empty_known_tile_is_rejected(monkeypatch):
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.setattr(negative, "choose", lambda rng, weights: 1.)
    tile = SimpleNamespace(known_mask=np.zeros((384, 384), dtype=bool))
    monkeypatch.setattr(negative, "prepare_observations", lambda *args, **kwargs: SimpleNamespace(tiles=[tile]))
    with pytest.raises(ValueError, match="no known pixels"):
        negative.preprocess_negative(Image.new("RGB", (100, 100)), {"boards": []},
                                     {"objective": "negative"}, random.Random(1))
