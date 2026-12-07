"""Pixel coverage and preservation checks; run manually in the experiment environment."""
from dataclasses import asdict
import json

import numpy as np
from PIL import Image
import pytest
import torch

from grid_geometry.dataset.loader import PhaseDataset, inspect_dataset
from grid_geometry.dataset.generator import generate_dataset, sample_fractions
from grid_geometry.dataset.sampling_config import GenerationConfig
from grid_geometry.dataset.targets import PhaseGeometry, phase_targets


def geometry(box, pitch=(7., 11.)):
    return PhaseGeometry(.5, .5, *pitch, box)


@pytest.mark.parametrize('box,expected', [
    ((1, 1, 3, 3), [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]),
    ((.25, .5, 2.75, 2.25), [[.375, .5, .375, 0], [.75, 1, .75, 0], [.1875, .25, .1875, 0], [0, 0, 0, 0]]),
    ((-2, -3, 9, 8), np.ones((4, 4))),
    ((-1.5, 1.25, 1.5, 6), [[0, 0, 0, 0], [.75, .375, 0, 0], [1, .5, 0, 0], [1, .5, 0, 0]]),
    ((5, 5, 7, 8), np.zeros((4, 4))),
])
def test_exact_pixel_coverage(box, expected):
    targets, _, _ = phase_targets((4, 4), geometry(box), occupancy_mode='pixel_coverage')
    np.testing.assert_allclose(targets[4], expected, atol=1e-7)
    left, top, right, bottom = box
    area = max(0, min(4, right) - max(0, left)) * max(0, min(4, bottom) - max(0, top))
    assert targets[4].sum() == pytest.approx(area)
    assert targets[4].min() >= 0 and targets[4].max() <= 1


def test_modes_preserve_other_targets_and_masks():
    known = np.ones((5, 7), bool); known[0] = False
    visible = np.ones_like(known); visible[2, 2] = False
    for geom in (geometry((1.25, .5, 5.75, 3.25)), None):
        kwargs = dict(known_mask=known, visible_mask=visible)
        original = phase_targets((7, 5), geom, **kwargs)
        explicit = phase_targets((7, 5), geom, occupancy_mode='smooth', **kwargs)
        coverage = phase_targets((7, 5), geom, occupancy_mode='pixel_coverage', **kwargs)
        for a, b in zip(original, explicit): np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(original[0][:4], coverage[0][:4])
        for a, b in zip(original[1:], coverage[1:]): np.testing.assert_array_equal(a, b)
        if geom is None: assert not coverage[0].any()
    # Half-integer pixel centers coincide with the rectangle's edges.
    target, _, _ = phase_targets((7, 5), geometry((1.5, .5, 5.5, 4.5)), occupancy_mode='pixel_coverage')
    assert target[4, 2, 1] == .5 and target[4, 0, 1] == .25
    other_pitch, _, _ = phase_targets((7, 5), geometry((1.5, .5, 5.5, 4.5), (2., 19.)), occupancy_mode='pixel_coverage')
    np.testing.assert_array_equal(target[4], other_pitch[4])
    with pytest.raises(ValueError, match='occupancy mode'):
        phase_targets((7, 5), None, occupancy_mode='invalid')


@pytest.mark.parametrize('mode', ['smooth', 'pixel_coverage'])
@pytest.mark.parametrize('geom', [geometry((1.25, -.25, 5.75, 3.25)), None])
def test_fractions_match_selected_dense_targets(mode, geom):
    size = (7, 5)
    target, phase, occ_mask = phase_targets(size, geom, occupancy_mode=mode)
    fractions = sample_fractions(size, geom, .25, mode)
    assert fractions['grid_occupancy_fraction'] == pytest.approx((target[4] * occ_mask).mean(), abs=1e-7)
    if geom is not None:
        assert fractions['phase_supervision_fraction'] == pytest.approx(phase.mean())
    else:
        assert fractions['phase_supervision_fraction'] is None


def test_mode_config_and_loader_compatibility(tmp_path):
    assert GenerationConfig().occupancy_target_mode == 'smooth'
    assert GenerationConfig(occupancy_target_mode='pixel_coverage').occupancy_target_mode == 'pixel_coverage'
    with pytest.raises(ValueError, match='occupancy target mode'):
        GenerationConfig(occupancy_target_mode='invalid')
    root = tmp_path / 'dataset'; root.mkdir(); (root / 'train').mkdir()
    config = dict(status='complete', generator='phase-grid-v1', generator_revision=7,
                  input_size=[7, 5], transition_ratio=.25, occupancy_target_mode='smooth')
    record = dict(sample_id='000000', split='train', board_id='a',
                  geometry=asdict(geometry((1.25, .5, 5.75, 3.25))), complete=True)
    (root / 'train' / '000000.json').write_text(json.dumps(record))
    Image.new('RGB', (7, 5)).save(root / 'train' / '000000.png')
    path = root / 'config.json'; path.write_text(json.dumps(config))
    old = PhaseDataset(root, 'train').load_sample(0)
    config['occupancy_target_mode'] = 'pixel_coverage'; path.write_text(json.dumps(config))
    new = PhaseDataset(root, 'train').load_sample(0)
    assert torch.equal(old.targets[:4], new.targets[:4])
    assert torch.equal(old.phase_mask, new.phase_mask) and torch.equal(old.occupancy_mask, new.occupancy_mask)
    assert old.metadata == new.metadata and new.metadata['complete'] is True
    assert not torch.equal(old.targets[4], new.targets[4])
    for invalid in (None, 'invalid'):
        if invalid is None: config.pop('occupancy_target_mode')
        else: config['occupancy_target_mode'] = invalid
        path.write_text(json.dumps(config))
        with pytest.raises(ValueError, match='occupancy target mode'):
            PhaseDataset(root, 'train')
