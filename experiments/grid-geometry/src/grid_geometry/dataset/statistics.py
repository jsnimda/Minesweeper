"""Accepted source and observation statistics for geometry generation."""
from collections import Counter, defaultdict

from synthetic_scenes.dataset_statistics import AppearanceStatistics, BINS, numeric_summary


class _Summary:
    def __init__(self):
        self.totals = Counter()
        self.categories = defaultdict(Counter)
        self.values = defaultdict(list)
        self.appearance = AppearanceStatistics()

    def add(self, record):
        self.totals['images'] += 1
        self.totals['positive_images' if record['board_id'] else 'negative_images'] += 1
        source, preprocessing = record['source'], record['preprocessing']
        for key, value in (('objective', record['objective']), ('source_mode', source['scene_mode']),
                           ('nominal_scale', preprocessing['nominal_scale'])):
            self.categories[key][str(value)] += 1
        for name in ('native_size', 'captured_size'):
            for axis, value in zip(('width', 'height'), source[name]):
                self.values[f'{name}_{axis}'].append(value)
        for name, value in zip(('scale_x', 'scale_y'), preprocessing['actual_scale']):
            self.values[name].append(value)
        self.appearance.observe(source['sampling'], phase='sampling', outcome='accepted', unit='source')
        for name in ('grid_coverage_fraction', 'phase_supervision_fraction', 'grid_occupancy_fraction',
                     'effective_pitch_x', 'effective_pitch_y'):
            if record.get(name) is not None:
                self.values[name].append(record[name])
        if record['board_id']:
            for axis, value in zip(('x', 'y'), preprocessing['visible_periods']):
                self.values['visible_periods_' + axis].append(value)
            for side, value in preprocessing['truncated_sides'].items():
                self.categories['truncated_' + side][str(value).lower()] += 1
            game = source['game']
            native = source['native_board']
            for key, value in (('rows', native['rows']), ('columns', native['columns']),
                               ('style', native['style']), ('theme', native['theme']), ('status', native['status']),
                               ('gameplay_category', source['sampling']['games'][0].get('gameplay_category'))):
                self.categories[key][str(value)] += 1
            self.appearance.observe(game.get('appearance'), phase='requested', outcome='accepted', unit='board')
            self.appearance.observe(native.get('style_parameters'), phase='resolved', outcome='accepted', unit='board')
            self.appearance.observe(source['sampling']['games'][0], phase='sampling', outcome='accepted', unit='board')
        self.appearance.observe(source['capture'], phase='capture', outcome='accepted', unit='source')

    def result(self):
        def kind(name):
            if 'size_' in name: return 'dimension'
            if 'pitch' in name: return 'pitch'
            if 'fraction' in name: return 'fraction'
            return 'scale'
        totals = dict(self.totals)
        totals.setdefault('images', 0)
        return {'totals': totals, 'categories': {k: dict(v) for k, v in self.categories.items()},
                'numeric': {k: numeric_summary(v, BINS[kind(k)]) for k, v in self.values.items()},
                'appearance': self.appearance.result()}


class AcceptedStatistics:
    def __init__(self):
        self.overall = _Summary()
        self.splits = {}

    def add(self, record):
        self.overall.add(record)
        self.splits.setdefault(record['split'], _Summary()).add(record)

    def result(self, splits):
        return {'conventions': {'coverage': 'fractions use the entire model canvas',
                                'visible_periods': 'visible board extent divided by transformed pitch'},
                'requested_images': dict(splits), 'overall': self.overall.result(),
                'splits': {split: self.splits.get(split, _Summary()).result() for split in splits}}
