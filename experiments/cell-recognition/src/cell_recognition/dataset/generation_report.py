"""Accounting for shared-sampler schema 5 exports."""
from collections import Counter
from time import perf_counter

import numpy as np

from .loader import BoardMetadata
from .constants import SPLITS
from .statistics import DatasetStatistics, STATISTICS_REVISION
from .schema import SCHEMA_VERSION


def _metadata(annotation):
    source, targets = annotation['source'], annotation['targets']
    return BoardMetadata(annotation, np.asarray(source['x_edges'], dtype=np.float64),
                         np.asarray(source['y_edges'], dtype=np.float64),
                         np.asarray(source['cell_states'], dtype=np.int8),
                         np.asarray(targets['surface'], dtype=np.int8),
                         np.asarray(targets['content'], dtype=np.int8),
                         np.asarray(targets['surface_valid'], dtype=bool))


class GenerationReport:
    def __init__(self, config, dataset_name, revision, fingerprint):
        self.config = config
        self.dataset_name, self.revision, self.fingerprint = dataset_name, revision, fingerprint
        self.started = perf_counter()
        self.splits = {split: {'requested_boards': getattr(config, split), 'exported_boards': 0,
                               'attempts': 0, 'rejections': 0, 'rejection_reasons': Counter(),
                               'duration_seconds': 0.} for split in SPLITS}
        self.statistics = {split: DatasetStatistics() for split in SPLITS}
        self.overall = DatasetStatistics()
        self.board_splits, self.state_splits = {}, {}
        self.duplicate_boards = self.duplicate_states = 0

    def record(self, split, attempts, reasons):
        entry = self.splits[split]
        entry['attempts'] += attempts
        entry['rejections'] += sum(reasons.values())
        entry['rejection_reasons'].update(reasons)

    def accept(self, split, annotation):
        board, state = (annotation['source'][key] for key in ('board_id', 'game_state_id'))
        self.duplicate_boards += board in self.board_splits
        self.duplicate_states += state in self.state_splits
        self.board_splits[board] = split
        self.state_splits[state] = split
        self.splits[split]['exported_boards'] += 1
        metadata = _metadata(annotation)
        self.statistics[split].observe(metadata)
        self.overall.observe(metadata)

    def summary(self, status, failure=None):
        elapsed = perf_counter() - self.started
        splits = {}
        for name, entry in self.splits.items():
            item = dict(entry)
            item['rejection_reasons'] = dict(entry['rejection_reasons'])
            item['boards_per_second'] = entry['exported_boards'] / entry['duration_seconds'] if entry['duration_seconds'] else 0.
            item['statistics'] = self.statistics[name].summary(extraction_requested=False)
            splits[name] = item
        totals = {key: sum(entry[key] for entry in self.splits.values())
                  for key in ('requested_boards', 'exported_boards', 'attempts', 'rejections')}
        totals['duration_seconds'] = elapsed
        totals['boards_per_second'] = totals['exported_boards'] / elapsed if elapsed else 0.
        return {'schema_version': SCHEMA_VERSION, 'statistics_revision': STATISTICS_REVISION,
                'generator_revision': self.revision, 'dataset_name': self.dataset_name,
                'config_sha256': self.fingerprint, 'status': status, 'totals': totals, 'splits': splits,
                'statistics': self.overall.summary(extraction_requested=False),
                'identities': {'unique_boards': len(self.board_splits), 'unique_game_states': len(self.state_splits),
                               'accepted_duplicate_boards': self.duplicate_boards,
                               'accepted_duplicate_game_states': self.duplicate_states,
                               'cross_split_isolated': True},
                'failure': failure}
