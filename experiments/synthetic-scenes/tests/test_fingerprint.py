"""Canonical generation configuration fingerprints."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from synthetic_scenes.provenance import canonical_fingerprint


def test_json_round_trip_and_key_order_are_stable():
    config = {'scale': {1.5: 2, 1.0: 1}, 'flags': {True: 3, False: 4},
              'nested': ('é', {'x': [1, 2]})}
    original = deepcopy(config)
    restored = json.loads(json.dumps(config))
    assert canonical_fingerprint(config) == canonical_fingerprint(restored)
    assert canonical_fingerprint(config) == canonical_fingerprint(dict(reversed(list(config.items()))))
    assert config == original
    restored['scale']['1.0'] = 9
    assert canonical_fingerprint(config) != canonical_fingerprint(restored)


def test_string_key_fingerprint_matches_historical_encoding():
    config = {'nested': {'beta': 2, 'alpha': (1, 3)}, 'value': 'é'}
    payload = json.dumps(config, sort_keys=True, separators=(',', ':'), allow_nan=False)
    assert canonical_fingerprint(config) == sha256(payload.encode('utf-8')).hexdigest()


@pytest.mark.parametrize('config', [{1: 'number', '1': 'text'}, {None: 1, 'null': 2},
                                    {'nested': {True: 1, 'true': 2}}])
def test_colliding_json_keys_are_rejected(config):
    with pytest.raises(ValueError, match='Duplicate JSON key'):
        canonical_fingerprint(config)


@pytest.mark.parametrize('config', [{('x',): 1}, {'value': float('nan')}, {float('inf'): 1}])
def test_non_json_or_nonfinite_values_are_rejected(config):
    with pytest.raises((TypeError, ValueError)):
        canonical_fingerprint(config)
