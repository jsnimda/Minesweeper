"""Presentation index over compatible recorded recognition values."""

from collections import defaultdict

import numpy as np

from ..recognition.state import ResultId, ResultNode
from .explorer import ExplorerItem, explorer_items
from .inspector import (
    _inspector_sections, _section, boundary_side_section, cell_recognition_section,
    compact_geometry_section, geometry_result_section, group_section,
)
from .numeric_inspection import numeric_value_section


class HistoricalRecognition:
    def __init__(self, result, observation, selected, changed, dense=()):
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
        attached_cells = set()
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
                    attached_cells.add(artifact)
                    children.append(self._add(ResultId((*geometry_token, artifact), 'cell', index),
                                              value, detection_index, owner))
            node = self._add(owner, grid, detection_index if associated else None, owner, children)
            if associated:
                geometries[detection_index].append(node)
            else:
                orphans.append(node)
        for artifact, value in result.cell_results:
            if artifact not in attached_cells:
                identity = ResultId((observation, None, None, artifact), 'cell', value.detection_index)
                orphans.append(self._add(identity, value, None))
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
        dense_items = []
        for artifact, value in dense:
            identity = ResultId((observation, artifact), 'dense', value.selection_index,
                                value.selection_subindex)
            self._add(identity, value, None)
            leaf = 'Trial' if value.selection_kind == 'trial' else 'Observation'
            dense_items.append(ExplorerItem(
                identity, f'Recorded prediction · Grid {identity.index + 1} · {leaf} {identity.subindex}',
                f'{artifact} · Model load ID {value.model_id}'))
        items = (*items, *dense_items)
        self.overview = ResultId((observation,), 'overview', 0)
        self.items = (ExplorerItem(self.overview, 'Recognition overview', 'Historical · read-only', items),) if items else ()
        self._items = {}

        def index_items(entries):
            for entry in entries:
                self._items[entry.identity] = entry
                index_items(entry.children)

        index_items(self.items)
        default = dense_items[0].identity if len(dense_items) == 1 else self.overview if items else None
        self.selected = selected if selected in self._items else default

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

    def focus_artifacts(self, artifacts):
        matches = [identity for identity in self._nodes
                   if identity.kind in ('detection', 'geometry', 'cell', 'numeric', 'dense')
                   and identity.snapshot[-1] in artifacts]
        if len(matches) == 1:
            self.select(matches[0])
        elif matches and all(identity.kind in ('detection', 'geometry') for identity in matches):
            self.select(self.overview)
        else:
            return False
        return True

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
        if identity.kind == 'dense':
            provenance.extend([
                ('Result artifact', identity.snapshot[-1]),
                ('Evidence origin', value.origin.value),
                ('Model load ID', value.model_id),
                ('Device', value.device),
                ('Duration', f'{value.duration_ms:.1f} ms'),
            ])
            return _section('Historical · read-only', provenance),
        if value is not None:
            provenance.append(('Result artifact', identity.snapshot[-1]))
            if identity.kind != 'detection':
                provenance.append(('Detection artifact', identity.snapshot[1]))
            if identity.kind in ('geometry', 'lattice') and value.status is not None:
                provenance.extend([
                    ('Originating detection index (zero-based)', self.detection_index(identity)),
                    ('Stored detection index (zero-based)', value.detection_index),
                ])
            if identity.kind == 'cell':
                provenance.append(('Geometry artifact', identity.snapshot[2]))
        if identity.kind == 'detection':
            sections = _inspector_sections(self, identity)
            numeric = [node.id for node in self.node(identity).children if node.id.kind == 'numeric']
            if len(numeric) == 1:
                provenance.append(('Numeric artifact', numeric[0].snapshot[-1]))
                sections += self._numeric_sections(self.resolve(numeric[0]))
        elif identity.kind == 'numeric':
            sections = (*_inspector_sections(self, self.detection_id(value.detection_index)),
                        *self._numeric_sections(value))
        elif identity.kind in ('game', 'unassociated'):
            sections = (group_section(identity.kind, len(item.children)),)
        elif identity.kind == 'cell':
            provenance.append(('Model load ID', value.model_id))
            grid = self.grid(identity)
            geometry = self._geometry_sections(identity, grid) if grid is not None else ()
            sections = (_recorded_cell_section(value), *geometry,
                        _recorded_cell_properties(value))
        elif identity.kind in ('geometry', 'lattice'):
            sections = (*self._geometry_sections(identity, value), _recorded_geometry_properties(value.crop))
        else:
            sections = (_section(item.label, [('Results', item.summary)]),)
        return _section('Historical · read-only', provenance), *sections

    def _numeric_sections(self, value):
        detection = self.result.detections[value.detection_index]
        section = numeric_value_section(
            text=value.text, detection=detection, crop_box=value.crop_box, clipped=value.crop_clipped,
            original=value.original_size, prepared=value.input_size, model_id=value.model_id,
        )

        digits = value.text.removeprefix('-')
        number = None
        if digits.isascii() and digits.isdecimal():
            try:
                number = int(value.text)
            except ValueError:
                pass
        return section, _section('Recorded numeric properties', [('Value', number)])

    def _geometry_sections(self, identity, grid):
        crop = grid.crop
        if crop.status is None:
            return (geometry_result_section(self.detection_index(identity), crop.detection_index),)
        origin_x, pitch_x = _fitted_axis(crop.x_edges, crop.x_indices)
        origin_y, pitch_y = _fitted_axis(crop.y_edges, crop.y_indices)
        sections = [compact_geometry_section(
            status=crop.status, accepted=grid.accepted, reasons=crop.reasons,
            rows=None if crop.y_edges is None else len(crop.y_edges) - 1,
            columns=None if crop.x_edges is None else len(crop.x_edges) - 1,
            origin_x=origin_x, origin_y=origin_y, pitch_x=pitch_x, pitch_y=pitch_y,
        )]
        if _has_boundary_sides(crop):
            sections.append(_section('Boundary consensus', [('Total disagreement (cells)', None)]))
            for side, index in zip(('left', 'right', 'top', 'bottom'), (*crop.x_indices, *crop.y_indices)):
                sections.append(boundary_side_section(side, status='resolved', index=index))
        return tuple(sections)


def _fitted_axis(edges, indices):
    if edges is None or len(edges) < 2 or not indices or len(indices) != 2:
        return None, None
    if indices[1] - indices[0] != len(edges) - 1:
        return None, None
    # Candidate edges are origin + pitch × lattice index, rounded to stored floats.
    pitch = (edges[-1] - edges[0]) / (len(edges) - 1)
    origin = edges[0] - pitch * indices[0]
    fitted = origin + pitch * np.arange(indices[0], indices[1] + 1)
    if not np.allclose(edges, fitted, rtol=1e-12, atol=1e-12):
        return None, None
    return origin, pitch


def _recorded_cell_section(value):
    rows, columns = len(value.y_edges) - 1, len(value.x_edges) - 1
    valid = int(np.count_nonzero(value.extraction_valid))
    total = rows * columns
    if value.carried_forward:
        summary = f'Carried forward {rows} × {columns} cell predictions from the previous frame'
    else:
        summary = f'Recognized {rows} × {columns}: {valid} valid, {total - valid} invalid'
        if value.requested_indices is not None and value.encoded_indices is not None:
            checked, encoded = len(value.requested_indices), len(value.encoded_indices)
            summary += f'; checked {checked}, encoded {encoded}/{total}, reused {total - encoded}'
    return cell_recognition_section(rows, columns, valid, summary)


def _has_boundary_sides(crop):
    return (crop.status is not None and crop.x_indices and crop.y_indices
            and len(crop.x_indices) == len(crop.y_indices) == 2)


def _recorded_geometry_properties(crop):
    pairs = [('Crop box (px)', crop.crop_box), ('Crop clipped', crop.crop_clipped)]
    for axis, edges, indices in (('X', crop.x_edges, crop.x_indices), ('Y', crop.y_edges, crop.y_indices)):
        pairs.append((f'{axis} boundaries (px)', None if edges is None else repr(edges)))
        if not _has_boundary_sides(crop):
            pairs.append((f'{axis} boundary indices', None if indices is None else repr(indices)))
    return _section('Recorded geometry properties', pairs)


def _recorded_cell_properties(value):
    valid = np.asarray(value.extraction_valid, dtype=bool)
    confidence = np.asarray(value.visible_probabilities)[valid].max(axis=-1) if valid.any() else None
    return _section('Recorded cell properties', [
        ('Scope', value.scope), ('Detection index (zero-based)', value.detection_index),
        ('Minimum confidence', float(confidence.min()) if confidence is not None else None),
        ('Maximum confidence', float(confidence.max()) if confidence is not None else None),
    ])
