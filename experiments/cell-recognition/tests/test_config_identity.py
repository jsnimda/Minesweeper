"""Current dataset configuration identity."""
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.schema import config_fingerprint


class _Snapshot:
    def __init__(self, value):
        self.value = value

    def to_dict(self):
        return self.value


def test_current_semantic_fingerprint_uses_only_generation_semantics():
    config = GenerationConfig(train=2, val=1, test=0, seed=42)
    snapshot = config.to_dict()
    semantic = {name: snapshot[name] for name in (
        "train", "val", "test", "seed", "max_attempts", "standalone_source_budget", "sampling", "native_probability", "pitch_distribution",
        "normal_probability", "normal_gameplay", "normal_mine_density_range", "normal_use_standard_mine_counts",
        "enforce_symbol_legibility",
    )}
    payload = json.dumps(semantic, sort_keys=True, separators=(",", ":"), allow_nan=False)
    expected = sha256(payload.encode("utf-8")).hexdigest()
    assert config_fingerprint(config) == expected
    assert config_fingerprint(replace(config, workers=2, progress=False, png_compression=9)) == expected
    assert config_fingerprint(replace(config, seed=43)) != expected
    assert config_fingerprint(replace(config, max_attempts=config.max_attempts + 1)) != expected


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_fingerprint_rejects_nonfinite_values(value):
    snapshot = GenerationConfig().to_dict()
    snapshot["sampling"]["board"]["portrait_probability"] = value
    with pytest.raises(ValueError):
        config_fingerprint(_Snapshot(snapshot))


def test_fingerprint_rejects_duplicate_json_keys_after_normalization():
    snapshot = GenerationConfig().to_dict()
    snapshot["sampling"]["board"]["duplicate"] = {1: "one", "1": "other"}
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        config_fingerprint(_Snapshot(snapshot))
