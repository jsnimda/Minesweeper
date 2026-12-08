"""Nine-channel targets and fractional physical boundary supervision."""

import math

import numpy as np
import pytest
import torch

from grid_geometry.dataset.sampling_config import GenerationConfig
from grid_geometry.dataset.targets import PhaseGeometry, known_mask_from_metadata, phase_targets, sample_fractions
from grid_geometry.phase.models.unet import phase_predictions


def geometry(box, pitch=(8., 16.)):
    return PhaseGeometry(1.25, 2.25, *pitch, box)


def test_coverage_phase_masks_and_ranges():
    g = geometry((.25, .5, 2.75, 2.25))
    targets, phase, known = phase_targets((4, 4), g)
    assert targets.shape == (9, 4, 4) and targets.dtype == np.float32
    np.testing.assert_allclose(targets[4], [[.375, .5, .375, 0], [.75, 1, .75, 0], [.1875, .25, .1875, 0], [0, 0, 0, 0]])
    assert np.abs(targets[:4]).max() <= 1 and targets[4:].min() >= 0 and targets[4:].max() <= 1
    assert targets[0, 1, 0] == pytest.approx(math.cos(2 * math.pi * (.5 - 1.25) / 8))
    assert phase[0, 0] and not phase[3, 3] and known.all()
    fractions = sample_fractions((4, 4), g)
    assert fractions["grid_occupancy_fraction"] == pytest.approx(targets[4].mean())
    assert fractions["phase_supervision_fraction"] == pytest.approx(phase.mean())


def test_boundaries_widths_order_segments_and_truncation():
    g = geometry((10.5, 12.5, 40.5, 44.5), pitch=(16., 32.))
    t, _, _ = phase_targets((64, 64), g)
    assert t[5, 20, 10] == pytest.approx(1)
    assert t[6, 20, 40] == pytest.approx(1)
    assert t[7, 12, 20] == pytest.approx(1)
    assert t[8, 44, 20] == pytest.approx(1)
    assert t[5, 20, 12] == pytest.approx(.5)
    assert t[7, 16, 20] == pytest.approx(.5)
    assert t[5, 20, 16] == 0
    assert t[5, 5, 10] == 0 and t[7, 12, 5] == 0
    fractional, _, _ = phase_targets((64, 64), geometry((10., 12., 40., 44.), pitch=(4., 4.)))
    sigma = 2 / math.sqrt(8 * math.log(2))
    assert fractional[5, 20, 9] == pytest.approx(math.exp(-.5 * (.5 / sigma) ** 2))
    assert fractional[5, 20, 9] < 1


def test_partial_interior_padding_and_known_mask():
    partial, _, mask = phase_targets((20, 20), geometry((-1., 4., 12., 30.)))
    assert not partial[5].any() and partial[6].any() and partial[7].any() and not partial[8].any()
    interior, phase, _ = phase_targets((20, 20), geometry((-10., -10., 30., 30.)))
    assert not interior[5:].any() and phase.all()
    padded, _, mask = phase_targets((20, 20), geometry((5., 5., 15., 15.)), observed_box=(4., 4., 16., 16.))
    assert mask.all() and not padded[5:, :4].any() and not padded[5:, :, :4].any()
    assert not padded[5:, 16:].any() and not padded[5:, :, 16:].any()
    invisible, _, _ = phase_targets((20, 20), geometry((3., 5., 15., 15.)), observed_box=(4., 4., 16., 16.))
    assert not invisible[5].any()
    known = np.ones((20, 20), bool); known[:, 5] = False
    targets, phase, mask = phase_targets((20, 20), geometry((5., 5., 15., 15.)), known_mask=known)
    assert not targets[5].any() and not phase[:, 5].any()
    np.testing.assert_array_equal(mask, known)


def test_known_rectangle_and_supervised_coverage():
    metadata = {"known_box": [4, 5, 16, 18], "known_pixel_fraction": 12 * 13 / 400}
    known = known_mask_from_metadata((20, 20), metadata)
    g = geometry((2., 2., 19., 19.))
    target, phase, mask = phase_targets((20, 20), g, known_mask=known, observed_box=metadata["known_box"])
    fractions = sample_fractions((20, 20), g, metadata["known_box"])
    np.testing.assert_array_equal(mask, known)
    assert fractions["grid_occupancy_fraction"] == pytest.approx((target[4] * known).mean())
    assert fractions["phase_supervision_fraction"] == pytest.approx(phase.mean())
    assert not target[5:, ~known].any()


@pytest.mark.parametrize("field", ["boundary_width_ratio", "boundary_min_width"])
@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_invalid_boundary_parameters(field, value):
    with pytest.raises(ValueError):
        GenerationConfig(**{field: value})
    with pytest.raises(ValueError):
        phase_targets((4, 4), None, **{field: value})


def test_negative_and_prediction_conversion():
    target, phase, occupancy = phase_targets((5, 4), None)
    assert not target.any() and not phase.any() and occupancy.all()
    logits = torch.zeros(1, 9, 2, 3)
    result = phase_predictions(logits)
    assert (result[:, :4] == 0).all() and (result[:, 4:] == .5).all()
    with pytest.raises(ValueError):
        phase_predictions(torch.zeros(1, 5, 2, 3))


def test_known_mask_excludes_padding_from_existing_loss_gradients():
    from grid_geometry.phase.loss import phase_loss

    logits = torch.zeros((1, 9, 4, 4), requires_grad=True)
    target = torch.zeros_like(logits)
    known = torch.zeros((1, 4, 4), dtype=torch.bool)
    known[:, 1:3, 1:3] = True
    phase_loss(logits, target, known, known).total.backward()
    assert not logits.grad[:, :, ~known[0]].any()
    assert logits.grad[:, 4, 1:3, 1:3].abs().sum() > 0
