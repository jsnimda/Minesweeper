from recognition_lab.execution.evidence import (
    EvidenceAvailability, EvidenceCategory, EvidenceOrigin, RecordingPolicy,
)


def test_evidence_eligibility_is_cumulative():
    essential, detailed, full = RecordingPolicy
    existing = {EvidenceCategory.EXISTING_EVIDENCE}
    additional = {
        EvidenceCategory.EXTRACTION_AND_SAMPLING,
        EvidenceCategory.PREPARED_MODEL_INPUTS,
        EvidenceCategory.OBSERVATION_PREPARATION_AND_RETRIES,
    }

    assert {item for item in EvidenceCategory if essential.requests(item)} == existing
    assert {item for item in EvidenceCategory if detailed.requests(item)} == existing | additional
    assert {item for item in EvidenceCategory if full.requests(item)} == set(EvidenceCategory)


def test_availability_and_origin_are_independent_of_eligibility():
    assert RecordingPolicy.FULL.requests(EvidenceCategory.ORIGINAL_DENSE_PREDICTIONS)
    assert {status.value for status in EvidenceAvailability} == {
        'retained', 'not_requested', 'source_unavailable', 'retention_failed', 'unknown',
    }
    assert {origin.value for origin in EvidenceOrigin} == {
        'original_inference', 'diagnostic_reinference', 'reconstructed',
    }
