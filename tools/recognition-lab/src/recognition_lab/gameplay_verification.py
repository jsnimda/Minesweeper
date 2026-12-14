"""Conservative, private verification of full-board gameplay observations.

This module performs no capture, inference, publishing or desktop input. A caller
must provide a freshly captured frame and full-board recognition for each current
executor request. Exact pixel comparison intentionally rejects animation, cursor
occlusion and rendering noise; matching pixels cannot prove game identity.
"""
from math import ceil, floor, isfinite
from dataclasses import replace
from weakref import ref

import numpy as np
from cell_recognition.labels import VISIBLE_CLASSES
from .recognition.results import validate_region


_REVEALED = frozenset(('revealed_empty', 'one', 'two', 'three', 'four',
                       'five', 'six', 'seven', 'eight'))
_ALLOWED = _REVEALED | {'hidden', 'flag'}


def _board_data(frame, recognition, result, grid, model):
    if frame.capture is None or frame.mapping is None:
        raise ValueError('Capture provenance and desktop mapping are required')
    mapping = frame.mapping
    capture = frame.capture
    if capture.backend == 'MSS' and isinstance(capture.monitor, dict):
        try:
            mx, my, mw, mh = (capture.monitor[key] for key in ('left', 'top', 'width', 'height'))
        except KeyError as exc:
            raise ValueError('Invalid capture monitor provenance') from exc
    elif capture.backend == 'Qt' and callable(getattr(capture.monitor, 'geometry', None)):
        geometry = capture.monitor.geometry()
        mx, my, mw, mh = geometry.x(), geometry.y(), geometry.width(), geometry.height()
    else:
        raise ValueError('Invalid capture monitor provenance')
    rx, ry, rw, rh = validate_region(capture.region, mw, mh)
    if ((mapping.pixel_width, mapping.pixel_height) != frame.size
            or (mapping.origin_x, mapping.origin_y, mapping.logical_width, mapping.logical_height)
            != (mx + rx, my + ry, rw, rh)
            or not all(isfinite(v) for v in (mapping.origin_x, mapping.origin_y,
                                              mapping.logical_width, mapping.logical_height))
            or mapping.logical_width <= 0 or mapping.logical_height <= 0):
        raise ValueError('Invalid capture mapping')
    if (recognition.source_image is not frame.image or recognition.source_result is not result
            or recognition.grid is not grid or recognition.model_id != model[0]
            or recognition.checkpoint_path != model[1] or recognition.checkpoint_sha256 != model[2]
            or recognition.film_surface_context_enabled != model[3]):
        raise ValueError('Stale or incompatible recognition identity')
    work = getattr(recognition.board, 'incremental_workload', None)
    if recognition.carried_forward or (work is not None and getattr(work, 'targeted', False)):
        raise ValueError('Full, current cell recognition is required')
    if (not any(candidate is grid for candidate in result.grids) or grid.accepted_geometry is None
            or not 0 <= grid.detection_index < len(result.detections)
            or result.detections[grid.detection_index].name != 'grid'):
        raise ValueError('Accepted grid geometry is required')
    board = recognition.board
    rows, columns = board.rows, board.columns
    x, y = (np.asarray(edges, dtype=float) for edges in grid.accepted_geometry)
    if (rows <= 0 or columns <= 0 or x.shape != (columns + 1,) or y.shape != (rows + 1,)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.all(np.diff(x) > 0) or not np.all(np.diff(y) > 0)
            or x[0] < 0 or y[0] < 0 or x[-1] > frame.size[0] or y[-1] > frame.size[1]
            or not np.array_equal(board.x_edges, x) or not np.array_equal(board.y_edges, y)):
        raise ValueError('Invalid or incompatible board geometry')
    valid = np.asarray(board.extraction_valid)
    predictions = np.asarray(board.visible_predictions)
    rectangles = np.asarray(board.source_rectangles)
    if (valid.shape != (rows, columns) or valid.dtype.kind != 'b' or not valid.all()
            or predictions.shape != (rows, columns) or predictions.dtype.kind not in 'iu'
            or rectangles.shape != (rows, columns, 4)):
        raise ValueError('Invalid cell extraction or predictions')
    states = []
    for r in range(rows):
        line = []
        for c in range(columns):
            if not np.array_equal(rectangles[r, c], (x[c], y[r], x[c + 1], y[r + 1])):
                raise ValueError('Cell source bounds do not match accepted geometry')
            class_id = int(predictions[r, c])
            if not 0 <= class_id < len(VISIBLE_CLASSES) or VISIBLE_CLASSES[class_id] not in _ALLOWED:
                raise ValueError(f'Unsupported or terminal cell state at {(r, c)}')
            line.append(VISIBLE_CLASSES[class_id])
        states.append(tuple(line))
    return tuple(states), x.copy(), y.copy()


class GameplayVerifier:
    """Validate observations for one executor against its analyzed capture.

    Every request must still be the executor's current single-use token. The
    caller must observe each token exactly once and then immediately submit the
    returned state to ``executor.observe(token, state, compatible=True)``. On any
    failure, stop execution and report the error to the executor. The verifier
    keeps private copies and never changes the session or recognition results.
    """
    def __init__(self, executor, analyzed_frame, analyzed_recognition):
        self.executor = executor
        self.result = analyzed_recognition.source_result
        self.grid = analyzed_recognition.grid
        self.model = (analyzed_recognition.model_id, analyzed_recognition.checkpoint_path,
                      analyzed_recognition.checkpoint_sha256, analyzed_recognition.film_surface_context_enabled)
        self.states, self.x, self.y = _board_data(analyzed_frame, analyzed_recognition,
                                                   self.result, self.grid, self.model)
        provenance = analyzed_frame.capture
        self.capture = replace(provenance, monitor=dict(provenance.monitor) if isinstance(provenance.monitor, dict)
                               else provenance.monitor)
        self.mapping = analyzed_frame.mapping
        self.size = analyzed_frame.size
        self._image = analyzed_frame.image.copy()
        self._used_captures = [(ref(analyzed_frame), ref(analyzed_frame.image))]
        self._last_request = None

    def verify(self, request, frame, recognition):
        if request is None or request is not self.executor.observation_request or request is self._last_request:
            raise ValueError('Obsolete observation request')
        if any(frame is old_frame() or frame.image is old_image() for old_frame, old_image in self._used_captures):
            raise ValueError('A fresh capture is required')
        if frame.capture != self.capture or frame.mapping != self.mapping or frame.size != self.size:
            raise ValueError('Capture provenance, dimensions or mapping changed')
        states, x, y = _board_data(frame, recognition, self.result, self.grid, self.model)
        if not np.array_equal(x, self.x) or not np.array_equal(y, self.y):
            raise ValueError('Board geometry changed')
        action = request.action
        row, col = action.cell
        if not (0 <= row < len(states) and 0 <= col < len(states[0])):
            raise ValueError('Action target is outside the board')
        if self._last_request is None:
            if request.phase != 'before':
                raise ValueError('Initial observation must precede an action')
        elif request.phase == 'after':
            if self._last_request.phase != 'before' or self._last_request.action != action:
                raise ValueError('Observation does not follow the requested action')
        elif request.phase != 'before' or (self._last_request.phase == 'before' and
                not (self._last_request.action.kind == 'reveal' and
                     self.states[self._last_request.action.cell[0]][self._last_request.action.cell[1]] in _REVEALED)):
            raise ValueError('Observation does not follow the previous action')
        after = request.phase == 'after'
        changed = set()
        for r, line in enumerate(states):
            for c, state in enumerate(line):
                old = self.states[r][c]
                if state == old:
                    continue
                target = (r, c) == (row, col)
                permitted = (after and ((target and action.kind == 'unflag' and old == 'flag' and state == 'hidden')
                             or (target and action.kind == 'flag' and old == 'hidden' and state == 'flag')
                             or (action.kind == 'reveal' and old == 'hidden' and state in _REVEALED)))
                if not permitted:
                    raise ValueError(f'Unexpected cell transition at {(r, c)}: {old} to {state}')
                changed.add((r, c))
        if after:
            target_old, target_new = self.states[row][col], states[row][col]
            required = {'unflag': ('flag', 'hidden'), 'flag': ('hidden', 'flag')}.get(action.kind)
            if ((required is not None and (target_old, target_new) != required)
                    or (action.kind == 'reveal' and not (target_old == 'hidden' and target_new in _REVEALED))
                    or action.kind not in ('unflag', 'flag', 'reveal')):
                raise ValueError('Unexpected target transition')
        # Compare every pixel inside the board except pixels overlapping cells that
        # legitimately changed; fractional edges are conservatively rounded out.
        left, top, right, bottom = floor(x[0]), floor(y[0]), ceil(x[-1]), ceil(y[-1])
        mask = np.ones((bottom - top, right - left), dtype=bool)
        for r, c in changed:
            interior = (slice(ceil(y[r]), floor(y[r + 1])), slice(ceil(x[c]), floor(x[c + 1])))
            if (self._image[interior].size == 0 or
                    np.array_equal(self._image[interior], frame.image[interior])):
                raise ValueError(f'No pixel evidence for cell transition at {(r, c)}')
            mask[floor(y[r]) - top:ceil(y[r + 1]) - top,
                 floor(x[c]) - left:ceil(x[c + 1]) - left] = False
        if not mask.any() or not np.array_equal(self._image[top:bottom, left:right][mask],
                                                frame.image[top:bottom, left:right][mask]):
            raise ValueError('Board pixels changed outside permitted cell transitions')
        self.states = states
        self._image = frame.image.copy()
        self._used_captures.append((ref(frame), ref(frame.image)))
        self._last_request = request
        state = states[row][col]
        return 'revealed' if state in _REVEALED else state
