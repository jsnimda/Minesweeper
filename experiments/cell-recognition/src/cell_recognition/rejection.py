"""Optional post-inference rejection, independent of the trained taxonomy.

Scores are model probabilities, not calibrated correctness or OOD estimates.
All thresholds are disabled by default; fit them on held-out evidence before
using them in production. Unknown and unobserved are not learned class IDs.
"""

from dataclasses import dataclass, fields
from enum import IntFlag
from numbers import Real

import numpy as np

from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

UNKNOWN = -1
UNOBSERVED = -2


class RejectionReason(IntFlag):
    NONE = 0
    LOW_CONFIDENCE = 1
    LOW_MARGIN = 2
    HIGH_INVALID_MASS = 4
    SURFACE_REJECTED = 8
    CONTENT_REJECTED = 16
    LOW_RAW_SCORE = 32


@dataclass(frozen=True)
class RejectionPolicy:
    """Inclusive acceptance bounds; None disables the corresponding check.

    Head thresholds operate on marginal probabilities. Visible thresholds
    operate on conditional canonical probabilities (ordinary probabilities for
    independent models). The raw-score threshold additionally accounts for
    valid mass. By default a joint candidate may be accepted even if an
    individual head is rejected; require_accepted_heads opts into stricter
    behavior. Head-specific checks are not applicable to independent models.
    """

    min_surface_confidence: float | None = None
    min_surface_margin: float | None = None
    min_content_confidence: float | None = None
    min_content_margin: float | None = None
    min_visible_confidence: float | None = None
    min_visible_margin: float | None = None
    min_visible_raw_score: float | None = None
    max_invalid_mass: float | None = None
    require_accepted_heads: bool = False

    def __post_init__(self):
        if not isinstance(self.require_accepted_heads, bool):
            raise ValueError("require_accepted_heads must be boolean")
        for field in fields(self):
            if field.name == "require_accepted_heads":
                continue
            value = getattr(self, field.name)
            if value is not None and (isinstance(value, (bool, np.bool_))
                                      or not isinstance(value, Real) or not 0 <= value <= 1):
                raise ValueError(f"{field.name} must be None or a number in [0, 1]")


@dataclass(frozen=True)
class ClassDecision:
    """Board-aligned candidates, scores, accepted labels and reason bitmasks.

    On unobserved cells, candidate is UNOBSERVED, scores are NaN, and reasons
    are NONE. On observed rejected cells, prediction is UNKNOWN but candidate
    and evidence remain available. Candidate IDs belong to the corresponding
    head or visible taxonomy, never to an extended training taxonomy.
    """

    candidate: np.ndarray
    prediction: np.ndarray
    confidence: np.ndarray
    margin: np.ndarray
    reasons: np.ndarray

    @property
    def accepted(self) -> np.ndarray:
        return self.prediction >= 0


@dataclass(frozen=True)
class RecognitionDecision:
    policy: RejectionPolicy
    surface: ClassDecision | None
    content: ClassDecision | None
    visible: ClassDecision
    visible_raw_score: np.ndarray


def _probabilities(values, valid, classes, name):
    if (not isinstance(values, np.ndarray) or values.shape != (*valid.shape, len(classes))
            or not np.issubdtype(values.dtype, np.floating)):
        raise ValueError(f"Expected aligned floating-point {name} probabilities")
    observed = values[valid]
    if (not np.isfinite(observed).all() or np.any(observed < 0) or np.any(observed > 1)
            or not np.allclose(observed.sum(axis=-1), 1., atol=1e-6, rtol=1e-6)):
        raise ValueError(f"Invalid {name} probabilities")
    return values


def _decision(values, valid, minimum, margin_minimum, extra=None):
    candidate = values.argmax(axis=-1).astype(np.int64)
    top = np.partition(values, -2, axis=-1)[..., -2:]
    confidence = top.max(axis=-1)
    margin = confidence - top.min(axis=-1)
    reasons = np.zeros(valid.shape, dtype=np.uint8) if extra is None else extra.copy()
    if minimum is not None:
        reasons[confidence < minimum] |= np.uint8(RejectionReason.LOW_CONFIDENCE)
    if margin_minimum is not None:
        reasons[margin < margin_minimum] |= np.uint8(RejectionReason.LOW_MARGIN)
    reasons[~valid] = 0
    candidate[~valid] = UNOBSERVED
    prediction = np.where(reasons != 0, UNKNOWN, candidate)
    return ClassDecision(candidate, prediction, np.where(valid, confidence, np.nan),
                         np.where(valid, margin, np.nan), reasons)


def decide_recognition(visible_probabilities: np.ndarray, extraction_valid: np.ndarray, *,
                       surface_probabilities: np.ndarray | None = None,
                       content_probabilities: np.ndarray | None = None,
                       invalid_mass: np.ndarray | None = None,
                       valid_mass: np.ndarray | None = None,
                       policy: RejectionPolicy = RejectionPolicy()) -> RecognitionDecision:
    """Interpret retained CPU evidence without running the model again.

    Factorized evidence must be supplied together, or all omitted for an
    independent model. Invalid slots are never accepted or called unknown.
    No hard argmax-pair consistency rule is applied: joint decoding can
    resolve small marginal disagreements. This policy is not an OOD detector.
    """
    valid = extraction_valid
    if not isinstance(valid, np.ndarray) or valid.dtype != np.bool_ or valid.ndim != 2:
        raise ValueError("extraction_valid must be a two-dimensional boolean array")
    if not isinstance(policy, RejectionPolicy):
        raise ValueError("policy must be a RejectionPolicy")
    visible = _probabilities(visible_probabilities, valid, VISIBLE_CLASSES, "visible")
    extra = np.zeros(valid.shape, dtype=np.uint8)
    surface = content = None
    if surface_probabilities is None and content_probabilities is None and invalid_mass is None and valid_mass is None:
        raw_score = visible.max(axis=-1)
    else:
        sp = _probabilities(surface_probabilities, valid, SURFACE_CLASSES, "surface")
        cp = _probabilities(content_probabilities, valid, CONTENT_CLASSES, "content")
        if (not isinstance(invalid_mass, np.ndarray) or invalid_mass.shape != valid.shape
                or not np.issubdtype(invalid_mass.dtype, np.floating)
                or not np.isfinite(invalid_mass[valid]).all()
                or np.any(invalid_mass[valid] < 0) or np.any(invalid_mass[valid] > 1)):
            raise ValueError("Expected aligned invalid mass in [0, 1]")
        surface = _decision(sp, valid, policy.min_surface_confidence, policy.min_surface_margin)
        content = _decision(cp, valid, policy.min_content_confidence, policy.min_content_margin)
        # Preserve tiny valid mass when invalid mass rounds to one.
        mass = 1 - invalid_mass if valid_mass is None else valid_mass
        if (not isinstance(mass, np.ndarray) or mass.shape != valid.shape
                or not np.issubdtype(mass.dtype, np.floating)
                or not np.isfinite(mass[valid]).all()
                or np.any(mass[valid] < 0) or np.any(mass[valid] > 1)
                or not np.allclose(mass[valid] + invalid_mass[valid], 1., atol=1e-6, rtol=1e-6)):
            raise ValueError("Expected aligned complementary valid mass")
        raw_score = visible.max(axis=-1) * mass
        if policy.max_invalid_mass is not None:
            extra[invalid_mass > policy.max_invalid_mass] |= np.uint8(RejectionReason.HIGH_INVALID_MASS)
        if policy.require_accepted_heads:
            extra[surface.prediction == UNKNOWN] |= np.uint8(RejectionReason.SURFACE_REJECTED)
            extra[content.prediction == UNKNOWN] |= np.uint8(RejectionReason.CONTENT_REJECTED)
    if policy.min_visible_raw_score is not None:
        extra[raw_score < policy.min_visible_raw_score] |= np.uint8(RejectionReason.LOW_RAW_SCORE)
    decision = _decision(visible, valid, policy.min_visible_confidence, policy.min_visible_margin, extra)
    return RecognitionDecision(policy, surface, content, decision, np.where(valid, raw_score, np.nan))
