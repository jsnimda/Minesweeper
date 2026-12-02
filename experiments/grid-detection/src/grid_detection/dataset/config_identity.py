"""Lightweight identity rules for saved detection dataset configurations."""
from hashlib import sha256
import json


LEGACY_POLICY_FIELDS = ("experiment", "generator_revision", "train", "val", "test", "seed",
                        "png_compression", "augment", "max_attempts", "scene_details", "sampling_scope",
                        "classes", "source_policy")
POLICY_FIELDS = tuple(key for key in LEGACY_POLICY_FIELDS if key != "png_compression")


def saved_fingerprint(config, fields):
    """Hash an already JSON-decoded snapshot without generation dependencies."""
    payload = json.dumps({key: config[key] for key in fields}, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()
