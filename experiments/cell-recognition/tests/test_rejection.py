import numpy as np
import pytest
import torch

from cell_recognition.decoding import decode_visible
from cell_recognition.labels import CONTENT_CLASSES, VISIBLE_CLASSES
from cell_recognition.models.dual_head import DualHeadOutput
from cell_recognition.rejection import (UNKNOWN, UNOBSERVED, RejectionPolicy,
                                       RejectionReason as Reason, decide_recognition)


def evidence(surface, content, *, valid=True):
    probabilities = np.full(len(CONTENT_CLASSES), 1e-100)
    for name, value in content.items():
        probabilities[CONTENT_CLASSES.index(name)] = value
    output = DualHeadOutput(torch.tensor(surface, dtype=torch.float64).log().reshape(1, 1, 2),
                            torch.from_numpy(probabilities).log().reshape(1, 1, -1))
    decoded = decode_visible(output)
    return dict(visible_probabilities=decoded.conditional_visible_probabilities.numpy(),
                extraction_valid=np.array([[valid]]),
                surface_probabilities=decoded.surface_probabilities.numpy(),
                content_probabilities=decoded.content_probabilities.numpy(),
                invalid_mass=decoded.invalid_mass.numpy(), valid_mass=decoded.valid_mass.numpy())


def test_strong_conflict_retains_raw_heads_and_candidate():
    data = evidence([.99, .01], {"two": .999, "flag": .001})
    result = decide_recognition(**data, policy=RejectionPolicy(max_invalid_mass=.2,
                                                              min_visible_raw_score=.1))
    assert result.surface.prediction.item() == 0
    assert result.content.prediction.item() == CONTENT_CLASSES.index("two")
    assert result.visible.candidate.item() == VISIBLE_CLASSES.index("two")
    assert result.visible.prediction.item() == UNKNOWN
    assert result.visible.confidence.item() > .9
    assert result.visible_raw_score.item() == pytest.approx(.00999)
    assert result.visible.reasons.item() == Reason.HIGH_INVALID_MASS | Reason.LOW_RAW_SCORE
    assert not result.visible.accepted.item()
    assert decide_recognition(**data).visible.accepted.item()


def test_joint_decoder_can_resolve_small_head_disagreement():
    result = decide_recognition(**evidence([.51, .49], {"two": .99, "flag": .01}),
                                policy=RejectionPolicy(max_invalid_mass=.6))
    assert result.surface.candidate.item() == 0
    assert result.visible.prediction.item() == VISIBLE_CLASSES.index("two")


def test_head_rejection_is_independent_and_joint_gate_is_optional():
    data = evidence([.01, .99], {"two": .51, "flag": .49})
    result = decide_recognition(**data, policy=RejectionPolicy(min_content_confidence=.8, min_content_margin=.2))
    assert result.surface.accepted.item()
    assert result.content.prediction.item() == UNKNOWN
    assert result.content.reasons.item() == Reason.LOW_CONFIDENCE | Reason.LOW_MARGIN
    assert result.visible.accepted.item()
    strict = decide_recognition(**data, policy=RejectionPolicy(min_content_confidence=.8,
                                                              require_accepted_heads=True))
    assert strict.visible.prediction.item() == UNKNOWN
    assert strict.visible.reasons.item() == Reason.CONTENT_REJECTED


def test_surface_rejection_retains_content():
    result = decide_recognition(**evidence([.5, .5], {"two": 1.}),
                                policy=RejectionPolicy(min_surface_margin=.1, require_accepted_heads=True))
    assert result.surface.prediction.item() == UNKNOWN
    assert result.content.prediction.item() == CONTENT_CLASSES.index("two")
    assert result.visible.reasons.item() == Reason.SURFACE_REJECTED


def test_unobserved_is_not_unknown_and_ignores_invalid_evidence():
    data = evidence([.5, .5], {"two": 1.}, valid=False)
    for key in ("visible_probabilities", "surface_probabilities", "content_probabilities", "invalid_mass", "valid_mass"):
        data[key][...] = np.nan
    result = decide_recognition(**data, policy=RejectionPolicy(min_visible_confidence=1.,
                                                              min_content_confidence=1., max_invalid_mass=0.))
    for head in (result.surface, result.content, result.visible):
        assert head.prediction.item() == head.candidate.item() == UNOBSERVED
        assert head.reasons.item() == Reason.NONE
        assert np.isnan(head.confidence.item()) and np.isnan(head.margin.item())
    assert np.isnan(result.visible_raw_score.item())


def test_independent_ties_and_inclusive_thresholds():
    values = np.zeros((1, 2, len(VISIBLE_CLASSES)))
    values[0, 0, :2] = .5
    values[0, 1, :2] = [.75, .25]
    valid = np.ones((1, 2), dtype=bool)
    result = decide_recognition(values, valid, policy=RejectionPolicy(min_visible_confidence=.5,
                               min_visible_margin=.5, min_visible_raw_score=.5, max_invalid_mass=0.,
                               require_accepted_heads=True))
    assert result.surface is result.content is None
    np.testing.assert_array_equal(result.visible.candidate, [[0, 0]])
    np.testing.assert_array_equal(result.visible.prediction, [[UNKNOWN, 0]])
    np.testing.assert_array_equal(result.visible.reasons, [[Reason.LOW_MARGIN, Reason.NONE]])
    np.testing.assert_array_equal(result.visible_raw_score, [[.5, .75]])


def test_valid_mass_retains_tiny_nonzero_score():
    data = evidence([1., 1e-30], {"two": 1.})
    assert data['invalid_mass'].item() == 1.
    result = decide_recognition(**data)
    assert result.visible_raw_score.item() == pytest.approx(1e-30, rel=1e-6, abs=0.)


@pytest.mark.parametrize('value', [-.01, 1.01, float('nan'), float('inf'), True, '0.5'])
def test_invalid_thresholds(value):
    with pytest.raises(ValueError, match='min_content_confidence'):
        RejectionPolicy(min_content_confidence=value)


@pytest.mark.parametrize('key,value', [('surface_probabilities', None), ('invalid_mass', np.array([[1.1]])),
                                       ('valid_mass', np.array([[.1]])), ('extraction_valid', np.array([[1]])),
                                       ('visible_probabilities', np.ones((1, 1, 16)))])
def test_invalid_evidence(key, value):
    data = evidence([.1, .9], {"two": 1.})
    data[key] = value
    with pytest.raises(ValueError):
        decide_recognition(**data)
