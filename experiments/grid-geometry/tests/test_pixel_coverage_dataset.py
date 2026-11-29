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
    known_box = (1.25, .5, 6.25, 4.5)
    x = np.arange(size[0]) + .5; y = np.arange(size[1]) + .5
    known = ((x[None, :] >= known_box[0]) & (x[None, :] < known_box[2]) &
             (y[:, None] >= known_box[1]) & (y[:, None] < known_box[3]))
    target, phase, occ_mask = phase_targets(size, geom, known_mask=known, occupancy_mode=mode)
    fractions = sample_fractions(size, known_box, geom, .25, mode)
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
    config = dict(status='complete', generator='phase-grid-v1', generator_revision=2,
                  input_size=[7, 5], transition_ratio=.25)
    record = dict(sample_id='000000', split='train', board_id='a',
                  geometry=asdict(geometry((1.25, .5, 5.75, 3.25))), known_box=[0, 0, 7, 5], complete=True)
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
    config['occupancy_target_mode'] = 'invalid'; path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='occupancy target mode'):
        PhaseDataset(root, 'train')


@pytest.mark.parametrize('category', ['complete', 'side'])
def test_native_generation_modes_preserve_observations_and_statistics(tmp_path, category):
    roots = [tmp_path / 'smooth', tmp_path / 'coverage']
    for root, mode in zip(roots, ('smooth', 'pixel_coverage')):
        # 5 * 6.5 + the sampler's 30-pixel complete margin fits in 64 pixels;
        # a side crop requires at least ceil(64 / 6.5) + 2 cells per axis.
        config = GenerationConfig(train=3, val=0, test=0, input_size=(64, 64), seed=42,
                                  pitch_bins=((6.5, 6.5, 1.),), negative_fraction=0.,
                                  anisotropic_fraction=0.,
                                  categories={name: int(name == category) for name in ('complete', 'interior', 'side', 'corner')},
                                  workers=1, progress=False, occupancy_target_mode=mode)
        generate_dataset(root, config)
        assert json.loads((root / 'config.json').read_text())['occupancy_target_mode'] == mode
        stats = json.loads((root / 'statistics.json').read_text())
        assert stats['occupancy_target_mode'] == mode
        ds = PhaseDataset(root, 'train')
        fractions = []
        for i in range(len(ds)):
            sample = ds.load_sample(i)
            assert sample.metadata['category'] == category
            assert sample.metadata['complete'] is (category == 'complete')
            assert sample.metadata['known_box'] == [0, 0, 64, 64] and sample.occupancy_mask.all()
            assert sample.metadata['grid_occupancy_fraction'] == pytest.approx(
                (sample.targets[4] * sample.occupancy_mask).mean().item(), abs=1e-6)
            if sample.metadata['board_id'] is not None:
                fractions.append(sample.metadata['grid_occupancy_fraction'])
        summary = stats['splits']['train']['sampling_fractions']['overall']['grid_occupancy_fraction_quantiles']
        if fractions:
            assert summary['median'] == pytest.approx(np.median(fractions))
        assert inspect_dataset(root)['split_counts']['train'] == 3
    smooth, coverage = (PhaseDataset(root, 'train') for root in roots)
    for i, name in enumerate(smooth.names):
        a, b = smooth.load_sample(i), coverage.load_sample(i)
        assert (roots[0] / 'train' / f'{name}.png').read_bytes() == (roots[1] / 'train' / f'{name}.png').read_bytes()
        am, bm = dict(a.metadata), dict(b.metadata)
        am.pop('grid_occupancy_fraction'); bm.pop('grid_occupancy_fraction')
        assert am == bm
        assert torch.equal(a.targets[:4], b.targets[:4])
        assert torch.equal(a.phase_mask, b.phase_mask) and torch.equal(a.occupancy_mask, b.occupancy_mask)
