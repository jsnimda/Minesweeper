"""Lightweight identity for saved geometry dataset configurations."""
from hashlib import sha256
import json


GENERATOR_REVISION = 11
SUPPORTED_REVISIONS = (10, GENERATOR_REVISION)
_EXCLUDED_FIELDS = {"config_sha256", "dataset_name", "workers", "progress", "png_compression", "provenance", "status"}


def config_fingerprint(config):
    """Hash semantic settings using canonical JSON object-key normalization."""
    def normalize(item):
        if isinstance(item, dict):
            result = {}
            for key, child in item.items():
                if not isinstance(key, (str, int, float, bool)) and key is not None:
                    raise TypeError(f"Unsupported JSON object key: {type(key).__name__}")
                name = key if isinstance(key, str) else json.dumps(key, allow_nan=False)
                if name in result:
                    raise ValueError(f"Duplicate JSON key: {name}")
                result[name] = normalize(child)
            return result
        if isinstance(item, (tuple, list)):
            return [normalize(child) for child in item]
        return item

    semantic = {key: value for key, value in config.items() if key not in _EXCLUDED_FIELDS}
    payload = json.dumps(normalize(semantic), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()
