"""Image content, labels and navigation for each viewer coordinate space."""
from PIL import Image
import numpy as np

from ..capture.frame import valid_frame_mapping
from ..inspection.cell_inspection import hit_cell, hit_recognition
from ..inspection.dense_inspection import (CHANNEL_MODES, MONTAGE_CHANNELS, OVERVIEW_MODE, PHASE_LEGEND, PHASE_MODE,
                                           PREDICTION_MODES,
                                           PROBABILITY_LEGEND, channel_image, montage_size, prediction_montage)
from ..inspection.observation_view import mask_image
from ..recognition.session import RecognitionSession
from .cell_visualization import CellVisualizationCache
from .contextual_evidence import ContextualEvidence
from .viewport import reanchor_viewport


CONTEXTUAL_MODES = ('Model input', 'Known mask', *CHANNEL_MODES)


class ViewerContent:
    def __init__(self, session: RecognitionSession, canvas, content_mode, content_label, legend_label,
                 image_status, cursor_status):
        self.session = session
        self.canvas = canvas
        self.content_mode = content_mode
        self.content_label = content_label
        self.legend_label = legend_label
        self.image_status = image_status
        self.cursor_status = cursor_status
        self._cell_cache = CellVisualizationCache()
        self._view_states = {}
        self._view_key = None
        self._screenshot_key = None
        self.kind = None
        self.board_identity = None
        self.board_result = None

    def clear_cursor_status(self):
        self.cursor_status.setText('Cursor: —')
        self.cursor_status.setToolTip('')

    def reset_navigation(self):
        self.clear_cursor_status()
        self._view_states.clear()
        self._view_key = None
        self._screenshot_key = None
        self.kind = None
        self.board_identity = None
        self.board_result = None

    def _set_image(self, kind, key, image, *, screenshot_key=None, evidence=None):
        self.clear_cursor_status()
        canvas = self.canvas
        previous_kind = self.kind
        previous_screenshot = self._screenshot_key
        self.kind, self._view_key, self._screenshot_key = kind, key, screenshot_key
        if screenshot_key is not None and screenshot_key == previous_screenshot:
            canvas.set_contextual_evidence(evidence)
            return
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        if previous_kind is not None and canvas.image_size is not None:
            size = (canvas.width(), canvas.height())
            previous_space = 'source' if previous_kind == 'context' else previous_kind
            self._view_states[previous_space] = (canvas.image_size, canvas.transform, canvas.mode, size, canvas.tracked_dpr)
        canvas.set_image(image)
        if evidence is not None:
            canvas.set_contextual_evidence(evidence)
        old = self._view_states.get('source' if kind == 'context' else kind)
        if image is None or old is None or old[0] != image.size:
            return
        _, transform, navigation_mode, old_size, dpr = old
        if navigation_mode == 'fit':
            canvas.fit()
        else:
            size = (canvas.width(), canvas.height())
            if min(*old_size, *size) > 0:
                canvas.set_transform(reanchor_viewport(transform, old_size, size, dpr, canvas.tracked_dpr))

    def update(self, *, mode=None, prediction_status=None, in_context=False):
        if mode is None:
            mode = self.content_mode.currentText()
        source = mode == 'Source image'
        board_mode = mode == 'Recognized board'
        frame = self.session.frame
        selection = self.session.selection
        if board_mode:
            # Follow explicit grid navigation and retain the displayed board on unrelated inspection.
            if (identity := selection.geometry_id()) is not None:
                self.board_identity = identity
            self.board_result = selection.cell_result_for(self.board_identity)
        else:
            self.board_identity = None
            self.board_result = None
        board_result = self.board_result
        board_image = self._cell_cache.get(board_result, build=board_mode)
        tile = None
        dense = None
        contextual = in_context and mode in CONTEXTUAL_MODES
        if contextual:
            self._update_context(mode, frame, selection, prediction_status)
            return
        if mode in PREDICTION_MODES:
            dense = selection.dense_prediction
            kind = 'prediction_overview' if mode in MONTAGE_CHANNELS else 'prediction'
            key = (kind, mode, dense)
            image = None
            dimensions = None
            if dense is not None:
                h, w = dense.fields.shape[1:]
                dimensions = montage_size(w, h, mode) if mode in MONTAGE_CHANNELS else (w, h)
                if key != self._view_key:
                    image = (prediction_montage(dense.fields, mode) if mode in MONTAGE_CHANNELS
                             else channel_image(dense.fields, CHANNEL_MODES.index(mode)))
        elif source or board_mode:
            image = frame.image if source and frame is not None else (board_image if board_mode else None)
            kind = 'source' if source else 'board'
            key = (kind, id(frame) if source else id(board_result))
            dimensions = (frame.size if source and frame is not None else image.size if image is not None else None)
        else:
            kind = 'mask' if mode == 'Known mask' else 'observation'
            snapshot = selection.snapshot
            identity = selection.selected
            tile = None if snapshot is None else snapshot.prepared(identity)
            key = (kind, identity if tile is not None else None, id(tile))
            dimensions = tile.image.size if tile is not None else None
            image = None
            if tile is not None and key != self._view_key:
                image = mask_image(tile) if kind == 'mask' else tile.image
        if frame is not None:
            space = 'Screenshot' if source else 'Board' if board_mode else 'Montage' if kind == 'prediction_overview' else 'Model input'
            self.image_status.setText(f'{space}: {dimensions[0]} × {dimensions[1]}' if dimensions else f'{space}: —')
            self.image_status.setToolTip(f'Source image: {frame.size[0]} × {frame.size[1]}')
        if key != self._view_key:
            self._set_image(kind, key, image, screenshot_key=id(frame) if source and frame is not None else None)
        self._update_labels(mode, kind, board_result, dense, tile, prediction_status)

    def _update_context(self, mode, frame, selection, prediction_status):
        dense = selection.dense_prediction if mode in CHANNEL_MODES and not prediction_status else None
        snapshot = selection.snapshot
        tile = (dense.request.tile if dense is not None else
                snapshot.prepared(selection.selected) if snapshot is not None and mode not in CHANNEL_MODES else None)
        kind = 'mask' if mode == 'Known mask' else 'observation'
        key = ('context', mode, id(frame), id(tile), dense)
        if key != self._view_key:
            image = None
            if dense is not None:
                image = channel_image(dense.fields, CHANNEL_MODES.index(mode))
            elif tile is not None:
                image = mask_image(tile) if kind == 'mask' else tile.image
            evidence = None if frame is None else ContextualEvidence(frame.size, tile, image)
            self._set_image('context', key, None if frame is None else frame.image,
                            screenshot_key=None if frame is None else id(frame), evidence=evidence)
        self._update_labels(mode, kind, None, dense, tile, prediction_status,
                            coordinates='In context · Screenshot pixels')
        dimensions = '—' if frame is None else f'{frame.size[0]} × {frame.size[1]}'
        self.image_status.setText(f'In context · Screenshot: {dimensions}')
        self.image_status.setToolTip('Evidence mapped into the original screenshot coordinates.')

    def _update_labels(self, mode, kind, board_result, dense, tile, prediction_status, *, coordinates='Model-input pixels'):
        if kind == 'source':
            self.content_label.setText('Source image · Screenshot pixels')
            self.legend_label.clear()
            self.legend_label.hide()
        elif kind == 'board':
            if board_result is None:
                self.content_label.setText('Recognized board · Cell recognition unavailable')
            else:
                board = board_result.board
                valid = int(board.extraction_valid.sum())
                self.content_label.setText(f'Recognized board · Model predictions, not verified game state · '
                                           f'{board.rows} × {board.columns} · {valid} valid, {board.rows * board.columns - valid} invalid')
            self.legend_label.clear()
            self.legend_label.hide()
        elif mode in PREDICTION_MODES:
            self.legend_label.clear()
            self.legend_label.hide()
            if dense is None:
                status = prediction_status or 'Select predicted evidence and click Inspect prediction'
                suffix = f' · {coordinates}' if coordinates != 'Model-input pixels' else ''
                self.content_label.setText(f'{mode} · {status}{suffix}')
            else:
                request = dense.request
                leaf = 'Trial' if request.identity.kind == 'trial' else 'Observation'
                legend = (PHASE_LEGEND + '; ' + PROBABILITY_LEGEND if mode == OVERVIEW_MODE else
                          PHASE_LEGEND if mode == PHASE_MODE or mode in CHANNEL_MODES[:4] else PROBABILITY_LEGEND)
                self.content_label.setText(f'{mode} · {leaf} {request.identity.subindex} · Diagnostic re-inference · '
                                           f'{request.provenance.resolved_device} · {dense.duration_ms:.1f} ms · '
                                           f'{"Montage pixels" if mode in MONTAGE_CHANNELS else coordinates}')
                self.legend_label.setText(legend + ' · Unknown pixels shown unmasked')
                self.legend_label.show()
        else:
            self.legend_label.clear()
            self.legend_label.hide()
            if tile is None:
                self.content_label.setText(f'{mode} · Select a trial or observation in the result tree')
            else:
                identity = self.session.selection.selected
                leaf = 'Trial' if identity.kind == 'trial' else 'Observation'
                detail = ' · White = known, black = unknown' if kind == 'mask' else ' · Retained RGB canvas'
                self.content_label.setText(f'{mode} · {leaf} {identity.subindex} · {coordinates}{detail}')

    def update_cursor_status(self, inspection):
        if self.kind == 'context':
            self._update_context_cursor(inspection)
            return
        if self.kind == 'board':
            pixel = inspection.pixel
            text = f'Board pixels: {inspection.x:.3f}, {inspection.y:.3f}' + (f' | Pixel: {pixel[0]}, {pixel[1]}' if pixel is not None else ' | Pixel: —')
            self.cursor_status.setText(self._cell_cursor(text, 'Recognized board', inspection))
            self.cursor_status.setToolTip('Coordinates refer to the reconstructed prediction board.')
            return
        if inspection.pixel is None:
            detail = 'Pixel: — | RGB: —'
        else:
            x, y = inspection.pixel
            r, g, b, _ = inspection.rgba
            detail = f'Pixel: {x}, {y} | RGB: {r}, {g}, {b}'
        if self.kind == 'prediction_overview':
            self.cursor_status.setText(f'{self._view_key[1]} · Montage pixels; select a channel for pixel inspection')
            self.cursor_status.setToolTip('The montage contains labels and gutters, not a model-input coordinate space.')
            return
        if self.kind in ('observation', 'mask', 'prediction'):
            snapshot = self.session.selection.snapshot
            tile = None if snapshot is None else snapshot.prepared(self.session.selection.selected)
            if self.kind == 'prediction' and inspection.pixel is not None:
                dense = self.session.selection.dense_prediction
                if dense is not None:
                    x, y = inspection.pixel
                    channel = CHANNEL_MODES.index(self._view_key[1])
                    detail = f'Pixel: {x}, {y} | Value: {dense.fields[channel, y, x]:.6f}'
            text = f'Model input: {inspection.x:.3f}, {inspection.y:.3f} | {detail}'
            if tile is not None and inspection.pixel is not None:
                sx, sy = tile.input_to_screen((inspection.x, inspection.y))
                x, y = inspection.pixel
                text += f' | Screenshot: {sx:.3f}, {sy:.3f} | {"Known" if tile.known_mask[y, x] else "Unknown"}'
            self.cursor_status.setText(text)
            self.cursor_status.setToolTip('Model-input coordinates; screenshot mapping uses this observation’s transform.')
            return
        text = f'Image pixels: {inspection.x:.3f}, {inspection.y:.3f} | {detail}'
        if self.kind == 'source':
            frame = self.session.frame
            if (valid_frame_mapping(frame) and inspection.pixel is not None
                    and 0 <= inspection.x < frame.size[0] and 0 <= inspection.y < frame.size[1]):
                dx, dy = frame.mapping.to_desktop(inspection.x, inspection.y)
                text += f' | Desktop logical: {dx:.3f}, {dy:.3f}'
            text = self._cell_cursor(text, 'Source image', inspection)
        self.cursor_status.setText(text)
        self.cursor_status.setToolTip(text + f' | Exact viewer coordinate: ({inspection.x!r}, {inspection.y!r})')

    def _update_context_cursor(self, inspection):
        evidence = self.canvas.contextual_evidence
        text = f'In context · Screenshot: {inspection.x:.3f}, {inspection.y:.3f}'
        mapped = evidence.inspect(inspection.x, inspection.y) if evidence is not None else None
        if mapped is not None:
            x, y = mapped.pixel
            _, mode, _, _, dense = self._view_key
            text += f' | Model input: {mapped.x:.3f}, {mapped.y:.3f} | Pixel: {x}, {y}'
            text += f' | {"Known" if evidence.tile.known_mask[y, x] else "Unknown"}'
            if dense is not None:
                text += f' | Value: {dense.fields[CHANNEL_MODES.index(mode), y, x]:.6f}'
            elif mode == 'Model input':
                r, g, b, _ = mapped.rgba
                text += f' | RGB: {r}, {g}, {b}'
        self.cursor_status.setText(text)
        self.cursor_status.setToolTip('Screenshot coordinates and, inside the mapped tile, model-input coordinates.')

    def hit_cell(self, mode, x, y):
        if mode == 'Recognized board':
            if self.board_result is not None:
                cell = hit_cell(self.board_result.board, mode, x, y)
                if cell is not None:
                    return self.board_identity, cell
            return None
        return hit_recognition(self.session.selection, mode, x, y)

    def _cell_cursor(self, text, mode, inspection):
        if inspection.pixel is not None:
            hit = self.hit_cell(mode, inspection.x, inspection.y)
            if hit is not None:
                identity, (row, column) = hit
                text += f' | Recognition cell row {row}, column {column} · Geometry {identity.index + 1}'
        return text
