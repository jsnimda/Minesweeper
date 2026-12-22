"""Value-only contract for recognition evidence recorded in History."""
from enum import StrEnum


class RecordingPolicy(StrEnum):
    ESSENTIAL = 'essential'
    DETAILED = 'detailed'
    FULL = 'full'

    @classmethod
    def from_preference(cls, value: object) -> 'RecordingPolicy':
        try:
            return cls(value)
        except ValueError:
            return cls.ESSENTIAL

    def requests(self, category: 'EvidenceCategory') -> bool:
        return self in _ELIGIBLE_POLICIES[category]


class EvidenceCategory(StrEnum):
    EXISTING_EVIDENCE = 'existing_evidence'
    EXTRACTION_AND_SAMPLING = 'extraction_and_sampling'
    PREPARED_MODEL_INPUTS = 'prepared_model_inputs'
    OBSERVATION_PREPARATION_AND_RETRIES = 'observation_preparation_and_retries'
    ORIGINAL_DENSE_PREDICTIONS = 'original_dense_predictions'


_DETAILED_POLICIES = frozenset({RecordingPolicy.DETAILED, RecordingPolicy.FULL})
_ELIGIBLE_POLICIES = {
    # All current observations, results, execution evidence and explicit diagnostics.
    EvidenceCategory.EXISTING_EVIDENCE: frozenset(RecordingPolicy),
    EvidenceCategory.EXTRACTION_AND_SAMPLING: _DETAILED_POLICIES,
    EvidenceCategory.PREPARED_MODEL_INPUTS: _DETAILED_POLICIES,
    EvidenceCategory.OBSERVATION_PREPARATION_AND_RETRIES: _DETAILED_POLICIES,
    EvidenceCategory.ORIGINAL_DENSE_PREDICTIONS: frozenset({RecordingPolicy.FULL}),
}


class EvidenceAvailability(StrEnum):
    """Observed retention status for a specific piece of evidence."""

    RETAINED = 'retained'
    NOT_REQUESTED = 'not_requested'
    SOURCE_UNAVAILABLE = 'source_unavailable'
    RETENTION_FAILED = 'retention_failed'
    UNKNOWN = 'unknown'


class EvidenceOrigin(StrEnum):
    ORIGINAL_INFERENCE = 'original_inference'
    DIAGNOSTIC_REINFERENCE = 'diagnostic_reinference'
    RECONSTRUCTED = 'reconstructed'
