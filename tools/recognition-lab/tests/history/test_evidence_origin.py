from recognition_lab.execution.evidence import EvidenceOrigin


def test_diagnostic_inference_has_distinct_evidence_origin():
    assert EvidenceOrigin.DIAGNOSTIC_REINFERENCE.value == 'diagnostic_reinference'
    assert EvidenceOrigin.ORIGINAL_INFERENCE.value == 'original_inference'
