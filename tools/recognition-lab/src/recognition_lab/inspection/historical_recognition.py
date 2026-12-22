"""Presentation index over compatible recorded recognition values."""

from collections import defaultdict

import numpy as np

from ..recognition.state import ResultId, ResultNode
from .explorer import ExplorerItem, explorer_items
from .inspector import _inspector_sections, _reasons, _section


class HistoricalRecognition:
    def __init__(self, result, observation, selected, changed):
        self.result = result
        self.changed = changed
        self._nodes = {}
        self._values = {}
        self._owners = {}
        self._indices = {}
        detection_token = (observation, result.detection_artifact)
        geometry_token = (*detection_token, result.geometry_artifact)
        self._detection_ids = []
        self._geometry_ids = []
        cells = defaultdict(list)
        numerics = defaultdict(list)
        geometries = defaultdict(list)
        orphans = []
        for artifact, value in result.cell_results:
            cells[value.detection_index].append((artifact, value))
        for artifact, value in result.numeric_results:
            identity = ResultId((*detection_token, artifact), 'numeric', value.detection_index)
            numerics[value.detection_index].append(self._add(identity, value, value.detection_index))
        for index, grid in enumerate(result.grids):
            detection_index = grid.detection_index
            associated = (0 <= detection_index < len(result.detections)
                          and result.detections[detection_index].name == 'grid')
            owner = ResultId(geometry_token, 'geometry', index)
            self._geometry_ids.append(owner)
            children = []
            if grid.candidate_edges is not None:
                children.append(self._add(ResultId(geometry_token, 'lattice', index), grid,
                                          detection_index if associated else None, owner))
            if associated and sum(g.detection_index == detection_index for g in result.grids) == 1:
                for artifact, value in cells[detection_index]:
                    children.append(self._add(ResultId((*geometry_token, artifact), 'cell', index),
                                              value, detection_index, owner))
            node = self._add(owner, grid, detection_index if associated else None, owner, children)
            if associated:
                geometries[detection_index].append(node)
            else:
                orphans.append(node)
        boards = dict(zip(result.board_indices, result.boards, strict=True))
        cell_ids = {value.detection_index: identity for identity, value in self._values.items()
                    if identity.kind == 'cell' and value.detection_index in boards}
        self.cell_boards = {cell_ids[index]: board for index, board in boards.items() if index in cell_ids}
        roots = []
        for index, detection in enumerate(result.detections):
            identity = ResultId(detection_token, 'detection', index)
            self._detection_ids.append(identity)
            roots.append(self._add(identity, detection, index,
                                   children=geometries[index] + numerics[index]))
        self.roots = tuple(roots + orphans)
        items = explorer_items(self, describe_recorded=self._describe)
        self.overview = ResultId((observation,), 'overview', 0)
        self.items = (ExplorerItem(self.overview, 'Recognition overview', 'Historical · read-only', items),) if items else ()
        self._items = {}

        def index_items(entries):
            for entry in entries:
                self._items[entry.identity] = entry
                index_items(entry.children)

        index_items(self.items)
        self.selected = selected if selected in self._items else self.overview if items else None

    def _add(self, identity, value, detection_index, owner=None, children=()):
        node = ResultNode(identity, tuple(children))
        self._nodes[identity] = node
        self._values[identity] = value
        self._owners[identity] = owner
        self._indices[identity] = detection_index
        return node

    def select(self, identity):
        target = identity if identity in self._items else self.overview if self.items else None
        if target != self.selected:
            self.selected = target
            self.changed()

    def node(self, identity):
        return self._nodes.get(identity)

    def resolve(self, identity):
        return self._values.get(identity)

    def detection_id(self, index):
        return self._detection_ids[index]

    def geometry_id(self, index):
        return self._geometry_ids[index]

    def detection_index(self, identity):
        return self._indices.get(identity)

    def owning_geometry(self, identity):
        return self._owners.get(identity)

    def grid(self, identity):
        return self.resolve(self.owning_geometry(identity))

    def prepared(self, identity):
        return None

    @staticmethod
    def _describe(identity, value):
        if identity.kind == 'numeric':
            return 'Numeric result', value.text or 'Empty prediction'
        if identity.kind == 'cell':
            return 'Cell recognition', f'{np.count_nonzero(value.extraction_valid)} valid extractions'
        status = value.status or 'Validation unavailable'
        if identity.kind == 'lattice':
            xs, ys = value.candidate_edges
            return 'Fitted lattice', f'Board extent {len(ys) - 1} × {len(xs) - 1}'
        return 'Geometry result', status

    def sections(self, record):
        identity = self.selected
        item = self._items.get(identity)
        if item is None:
            return ()
        value = self.resolve(identity)
        provenance = [('Record', record), ('Image artifact', identity.snapshot[0])]
        if value is not None:
            provenance.append(('Result artifact', identity.snapshot[-1]))
            if identity.kind != 'detection':
                provenance.append(('Detection artifact', identity.snapshot[1]))
            if identity.kind == 'cell':
                provenance.append(('Geometry artifact', identity.snapshot[2]))
        heading = _section('Historical · read-only', provenance)
        if identity.kind == 'detection':
            return (heading, *_inspector_sections(self, identity))
        if identity.kind == 'numeric':
            digits = value.text.removeprefix('-')
            number = None
            if digits.isascii() and digits.isdecimal():
                try:
                    number = int(value.text)
                except ValueError:
                    pass
            pairs = [('Text', value.text), ('Value', number), ('Confidence', None),
                     ('Detection index (zero-based)', value.detection_index),
                     ('Crop box (px)', value.crop_box), ('Crop clipped', value.crop_clipped),
                     ('Original size', value.original_size), ('Input size', value.input_size),
                     ('Model load ID', value.model_id)]
        elif identity.kind == 'cell':
            valid = np.asarray(value.extraction_valid, dtype=bool)
            confidence = np.asarray(value.visible_probabilities).max(axis=-1)[valid]
            pairs = [('Rows', len(value.y_edges) - 1), ('Columns', len(value.x_edges) - 1),
                     ('Valid extractions', int(valid.sum())), ('Scope', value.scope),
                     ('Detection index (zero-based)', value.detection_index),
                     ('Carried forward', value.carried_forward), ('Model load ID', value.model_id),
                     ('Minimum confidence', float(confidence.min()) if confidence.size else None),
                     ('Maximum confidence', float(confidence.max()) if confidence.size else None)]
        elif identity.kind in ('geometry', 'lattice'):
            crop = value.crop
            pairs = [('Stored detection index (zero-based)', crop.detection_index),
                     ('Associated detection index (zero-based)', self.detection_index(identity)),
                     ('Crop box (px)', crop.crop_box), ('Crop clipped', crop.crop_clipped),
                     ('Status', crop.status), ('Accepted', None if crop.status is None else value.accepted),
                     ('Reasons', _reasons(crop.reasons) if crop.status is not None else None),
                     ('Rows', None if crop.y_edges is None else len(crop.y_edges) - 1),
                     ('Columns', None if crop.x_edges is None else len(crop.x_edges) - 1)]
            for axis, edges, indices in (('X', crop.x_edges, crop.x_indices), ('Y', crop.y_edges, crop.y_indices)):
                pairs.extend([(f'{axis} boundaries (px)', None if edges is None else repr(edges)),
                              (f'{axis} boundary indices', None if indices is None else repr(indices))])
        else:
            pairs = [('Results', item.summary)]
        return heading, _section(item.label, pairs)
