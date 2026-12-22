"""Provenance labels for retained recognition evidence."""
from enum import StrEnum

class EvidenceOrigin(StrEnum):
    ORIGINAL_INFERENCE = 'original_inference'
    DIAGNOSTIC_REINFERENCE = 'diagnostic_reinference'
    RECONSTRUCTED = 'reconstructed'
