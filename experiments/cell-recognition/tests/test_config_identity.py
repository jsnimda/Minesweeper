"""Dataset configuration identity and legacy fingerprint compatibility."""
from hashlib import sha256
import json
from pathlib import Path

from legacy_fixtures import historical_config

from cell_recognition.dataset.sampling_config import LegacySamplingConfig, SamplingConfig
from cell_recognition.dataset.schema import config_fingerprint
from synthetic_scenes.provenance import canonical_fingerprint


def test_historical_configuration_is_detached_and_round_trips(historical_config):
    snapshot = historical_config.to_dict()
    digest = config_fingerprint(historical_config)
    assert digest == "4d88b084ed5a054440919218804704f228c0ff270e62924f6ba75353c2580199"
    assert digest == canonical_fingerprint(snapshot)
    restored = SamplingConfig.from_dict(json.loads(json.dumps(snapshot)))
    assert config_fingerprint(restored) == digest
    snapshot['board_weights']['expert'] = 0
    snapshot['appearance']['board_style_weights'].clear()
    assert config_fingerprint(historical_config) == digest


def test_saved_schema1_snapshot_fingerprint():
    path = Path(__file__).parent / "fixtures" / "schema1_sampling.json"
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    config = LegacySamplingConfig.from_dict(snapshot)
    assert config.to_dict() == snapshot
    assert config_fingerprint(config) == "9f157bbd7affc9566c79f07efa66d215e9971fe1744e83ad39a73447cb4c465d"


def test_legacy_fingerprints_preserve_original_json_encoding():
    original = LegacySamplingConfig(appearance_weights={'faithful': .5, 'moderate': .5, 'strong': 0})
    snapshot = original.to_dict()
    del snapshot['strong_palette']
    payload = json.dumps(snapshot, sort_keys=True, separators=(',', ':'), allow_nan=False)
    expected = sha256(payload.encode('utf-8')).hexdigest()
    restored = LegacySamplingConfig.from_dict(json.loads(json.dumps(snapshot)))
    assert config_fingerprint(restored) == expected
    assert 'strong_palette' not in restored.to_dict()
