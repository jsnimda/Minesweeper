"""Gamut-relative proposals, old-policy compatibility and real solver checks."""
from dataclasses import replace
import json
from random import Random

import numpy as np
import pytest

from synthetic_scenes.color import _vector
from synthetic_scenes.color.palette import ColorScope, _sample_lch
from synthetic_scenes.sampling.appearance.color import build_color_scopes, sample_color_palette
from synthetic_scenes.sampling.constants.appearance.color import LEGACY_SURFACE_COLORFULNESS_DISTRIBUTION
from synthetic_scenes.sampling.policies.appearance.color import ColorPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy


def test_boundary_dense_grid():
    lightness, hue = np.meshgrid(np.linspace(0.001, 0.999, 101), np.arange(360))
    maximum = _vector.max_srgb_chroma(lightness, hue)
    assert maximum.shape == lightness.shape
    assert np.all((maximum >= 0) & (maximum < 0.5))
    lch = np.column_stack((lightness.ravel(), maximum.ravel(), hue.ravel()))
    assert _vector.linear_gamut_mask(_vector.oklch_to_linear(lch)).all()
    # Within one bisection step of the radial boundary.
    lch[:, 1] += 0.5 / 4096 + 1e-9
    assert not _vector.linear_gamut_mask(_vector.oklch_to_linear(lch)).any()


@pytest.mark.parametrize('mode', ['light', 'dark'])
@pytest.mark.parametrize('profile', ['neutral', 'subtle', 'colorful', 'vibrant'])
def test_proposals_and_real_palettes(mode, profile):
    legacy = ColorPolicy(surface_colorfulness_distribution=LEGACY_SURFACE_COLORFULNESS_DISTRIBUTION)
    policies = [legacy, replace(legacy, gamut_aware=True), ColorPolicy()]
    scopes = [build_color_scopes(mode=mode, colorfulness=profile, policy=p) for p in policies]
    samples = [_sample_lch(s['surface'], np.random.default_rng(42), 4096) for s in scopes]
    assert np.array_equal(samples[0][:, [0, 2]], samples[1][:, [0, 2]])
    assert np.array_equal(samples[0][:, [0, 2]], samples[2][:, [0, 2]])
    assert np.all(samples[1][:, 1] <= scopes[0]['surface'].chroma[1])
    max_c = _vector.max_srgb_chroma(samples[2][:, 0], samples[2][:, 2])
    lo, hi = scopes[2]['surface'].relative_chroma
    assert np.all(samples[2][:, 1] >= lo * max_c)
    assert np.all(samples[2][:, 1] <= hi * max_c)
    for i in (1, 2):
        assert _vector.linear_gamut_mask(_vector.oklch_to_linear(samples[i])).all()
        for seed in range(8):
            result = sample_color_palette(rng=Random(seed), style='classic', mode=mode,
                                          colorfulness=profile, policy=policies[i])
            assert result.diagnostics.rejected_gamut == 0
            assert all(m.passed for m in result.measurements)


def test_legacy_snapshot_roundtrip():
    data = SamplingPolicy().to_dict()
    data['appearance']['color']['surface_colorfulness_distribution'] = LEGACY_SURFACE_COLORFULNESS_DISTRIBUTION
    data['appearance']['color']['budget']['candidate_batch_size'] = 256
    data = json.loads(json.dumps(data))
    restored = SamplingPolicy.from_dict(data)
    assert json.loads(json.dumps(restored.to_dict())) == data
    scopes = build_color_scopes(mode='light', colorfulness='vibrant', policy=restored.appearance.color)
    assert not scopes['surface'].gamut_aware and not scopes['foreground'].gamut_aware
    assert scopes['surface'].chroma == (0, .25)
    # Absolute proposals must retain the exact original draw ordering.
    rng = np.random.default_rng(7)
    expected = rng.random((128, 3))
    expected[:, 0] = .55 + expected[:, 0] * (1 - .55)
    expected[:, 1] *= .25
    expected[:, 2] = (expected[:, 2] * 360) % 360
    np.testing.assert_array_equal(_sample_lch(scopes['surface'], np.random.default_rng(7), 128), expected)


@pytest.mark.parametrize('bounds', [(-.1, .5), (.2, 1.1), (.8, .5)])
def test_invalid_relative_profile(bounds):
    with pytest.raises(ValueError):
        ColorPolicy(surface_colorfulness_distribution={'bad': {'weight': 1, 'relative_chroma': bounds}})


def test_custom_infeasible_absolute_lower_bound_still_rejected():
    scope = ColorScope(lightness=(.01, .02), chroma=(.2, .25), gamut_aware=True)
    lch = _sample_lch(scope, np.random.default_rng(9), 32)
    assert np.all(lch[:, 1] >= .2)
    assert not _vector.linear_gamut_mask(_vector.oklch_to_linear(lch)).any()


def test_batch_defaults_and_saved_budgets():
    revised = ColorPolicy()
    legacy = ColorPolicy(surface_colorfulness_distribution=LEGACY_SURFACE_COLORFULNESS_DISTRIBUTION)
    assert revised.budget.candidate_pool_size == legacy.budget.candidate_pool_size == 64
    assert revised.budget.candidate_batch_size == 96
    assert legacy.budget.candidate_batch_size == 256
    assert replace(legacy, gamut_aware=True).budget == legacy.budget
    # An SR.1 snapshot must keep its explicit 256-candidate budget and draws.
    data = SamplingPolicy().to_dict()
    data['appearance']['color']['budget']['candidate_batch_size'] = 256
    data = json.loads(json.dumps(data))
    restored = SamplingPolicy.from_dict(data)
    assert json.loads(json.dumps(restored.to_dict())) == data
    previous = replace(revised, budget=replace(revised.budget, candidate_batch_size=256))
    for policy in (restored.appearance.color, previous):
        result = sample_color_palette(rng=Random(42), style='classic', mode='dark',
                                      colorfulness='vibrant', policy=policy)
        if policy is restored.appearance.color:
            expected = result
        else:
            assert result.colors == expected.colors
            assert result.diagnostics == expected.diagnostics


@pytest.mark.parametrize('batch_size', [32, 64, 96, 128, 256])
def test_batch_sweep_valid_palettes(batch_size):
    policy = ColorPolicy()
    policy = replace(policy, budget=replace(policy.budget, candidate_batch_size=batch_size))
    for mode in ('light', 'dark'):
        for profile in policy.surface_colorfulness_distribution:
            first = sample_color_palette(rng=Random(42), style='classic', mode=mode,
                                         colorfulness=profile, policy=policy)
            second = sample_color_palette(rng=Random(42), style='classic', mode=mode,
                                          colorfulness=profile, policy=policy)
            assert first.colors == second.colors
            assert first.diagnostics == second.diagnostics
            assert first.diagnostics.rejected_gamut == 0
            assert all(m.passed for m in first.measurements)
