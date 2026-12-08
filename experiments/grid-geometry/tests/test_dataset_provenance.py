"""Geometry dataset version, configuration and completion provenance."""
from copy import deepcopy
from dataclasses import asdict
import json
import random

import pytest






@pytest.mark.parametrize('format_name,revision,valid', [
    ('phase-grid-v1', 10, True),
    (None, 7, False), ('other', 7, False), ('phase-grid-v1', None, False),
    ('phase-grid-v1', 0, False), ('phase-grid-v1', True, False),
    *[('phase-grid-v1', revision, False) for revision in (1, 2, 3, 4, 5, 6, 7, 8, 9)],
])
def test_dataset_format_and_revision(tmp_path, format_name, revision, valid):
    from grid_geometry.dataset.loader import PhaseDataset
    from grid_geometry.dataset.config_identity import config_fingerprint
    from grid_geometry.representation import REPRESENTATION_ID
    config = {'status': 'complete', 'input_size': [32, 32], 'boundary_width_ratio': .25,
              'boundary_min_width': 2., 'representation_id': REPRESENTATION_ID}
    if format_name is not None: config['generator'] = format_name
    if revision is not None: config['generator_revision'] = revision
    config['config_sha256'] = config_fingerprint(config)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    (tmp_path / 'train').mkdir()
    if valid:
        assert len(PhaseDataset(tmp_path, 'train')) == 0
    else:
        with pytest.raises(ValueError, match='format|revision'):
            PhaseDataset(tmp_path, 'train')
