"""Geometry dataset version, configuration and completion provenance."""
from copy import deepcopy
from dataclasses import asdict
import json
import random

import pytest






@pytest.mark.parametrize('format_name,revision,valid', [
    ('phase-grid-v1', 7, True),
    (None, 7, False), ('other', 7, False), ('phase-grid-v1', None, False),
    ('phase-grid-v1', 0, False), ('phase-grid-v1', True, False),
    *[('phase-grid-v1', revision, False) for revision in (1, 2, 3, 4, 5, 6, 8)],
])
def test_dataset_format_and_revision(tmp_path, format_name, revision, valid):
    from grid_geometry.dataset.loader import PhaseDataset
    config = {'status': 'complete', 'input_size': [32, 32], 'transition_ratio': .25, 'occupancy_target_mode': 'smooth'}
    if format_name is not None: config['generator'] = format_name
    if revision is not None: config['generator_revision'] = revision
    (tmp_path / 'config.json').write_text(json.dumps(config))
    (tmp_path / 'train').mkdir()
    if valid:
        assert len(PhaseDataset(tmp_path, 'train')) == 0
    else:
        with pytest.raises(ValueError, match='format|revision'):
            PhaseDataset(tmp_path, 'train')
