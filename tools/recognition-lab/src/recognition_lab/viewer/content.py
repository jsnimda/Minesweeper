"""Image content, labels and navigation for each viewer coordinate space."""
from PIL import Image
import numpy as np

from ..capture.frame import valid_frame_mapping
from ..inspection.cell_inspection import hit_recognition
from ..inspection.dense_inspection import (CHANNEL_MODES, OVERVIEW_MODE, PHASE_LEGEND, PREDICTION_MODES,
                                           PROBABILITY_LEGEND, channel_image, overview_size, prediction_overview)
from ..inspection.observation_view import mask_image
from ..recognition.session import RecognitionSession
from .contextual_evidence import ContextualEvidence
from .viewport import reanchor_viewport


CONTEXTUAL_MODES = ('Model input', 'Known mask', *CHANNEL_MODES)


class ViewerContent:
    def __init__(self, session: RecognitionSession, canvas, content_label, legend_label,
                 image_status, cursor_status):
        self.session = session
        self.canvas = canvas
        self.content_label = content_label
        self.legend_label = legend_label
        self.image_status = image_status
        self.cursor_status = cursor_status
        self._view_states = {}
        self._view_key = None
        self._screenshot_key = None
        self.kind = None

    def clear_cursor_status(self):
        self.cursor_status.setText('Cursor: —')
        self.cursor_status.setToolTip('')

    def reset_navigation(self):
        self.clear_cursor_status()
        self._view_states.clear()
        self._view_key = None
        self._screenshot_key = None
        self.kind = None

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
            self._view_states[previous_space] = (canvas.image_size, canvas.transform, canvas.mode, size, canvas.tracked_dpr, canvas.window_origin())
        canvas.set_image(image)
        if evidence is not None:
            canvas.set_contextual_evidence(evidence)
        old = self._view_states.get('source' if kind == 'context' else kind)
        if image is None or old is None or old[0] != image.size:
            return
        _, transform, navigation_mode, old_size, dpr, origin = old
        if navigation_mode == 'fit':
            canvas.fit()
        else:
            size = (canvas.width(), canvas.height())
            if min(*old_size, *size) > 0:
                if dpr == canvas.tracked_dpr:
                    x, y = canvas.window_origin()
                    transform = transform.panned(origin[0] - x, origin[1] - y)
                else:
                    transform = reanchor_viewport(transform, old_size, size, dpr, canvas.tracked_dpr)
                canvas.set_transform(transform)

    def update(self, *, mode='Source image', prediction_status=None, in_context=False,
               evidence_opacity=50, dim_background=False):
        source = mode == 'Source image'
        frame = self.session.frame
        selection = self.session.selection
        tile = None
        dense = None
        contextual = in_context and mode in CONTEXTUAL_MODES
        if contextual:
            self._update_context(mode, frame, selection, prediction_status, evidence_opacity, dim_background)
            return
        if mode in PREDICTION_MODES:
            dense = selection.dense_prediction if not prediction_status else None
            kind = 'prediction_overview' if mode == OVERVIEW_MODE else 'prediction'
            key = (kind, mode, dense, evidence_opacity if dense is not None else None)
            image = None
            dimensions = None
            if dense is not None:
                h, w = dense.fields.shape[1:]
                dimensions = overview_size(w, h) if mode == OVERVIEW_MODE else (w, h)
                if key != self._view_key:
                    blend = dict(background=dense.request.tile.image, opacity=evidence_opacity)
                    image = self._prediction_image(mode, dense, **blend)
                    if self._view_key is not None and key[:-1] == self._view_key[:-1]:
                        self._view_key = key
                        self.canvas.update_image_pixels(image)
        elif source:
            image = frame.image if frame is not None else None
            kind = 'source'
            key = (kind, id(frame))
            dimensions = frame.size if frame is not None else None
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
            space = 'Screenshot' if source else 'Montage' if kind == 'prediction_overview' else 'Model input'
            self.image_status.setText(f'{space}: {dimensions[0]} × {dimensions[1]}' if dimensions else f'{space}: —')
            self.image_status.setToolTip(f'Source image: {frame.size[0]} × {frame.size[1]}')
        if key != self._view_key:
            self._set_image(kind, key, image, screenshot_key=id(frame) if source and frame is not None else None)
        self._update_labels(mode, kind, dense, tile, prediction_status)

    def _update_context(self, mode, frame, selection, prediction_status, evidence_opacity, dim_background):
        dense = selection.dense_prediction if mode in CHANNEL_MODES and not prediction_status else None
        snapshot = selection.snapshot
        tile = (dense.request.tile if dense is not None else
                snapshot.prepared(selection.selected) if snapshot is not None and mode not in CHANNEL_MODES else None)
        kind = 'mask' if mode == 'Known mask' else 'observation'
        self._set_context(mode, None if frame is None else frame.image,
                          None if frame is None else id(frame), tile, dense,
                          evidence_opacity, dim_background)
        self._update_labels(mode, kind, dense, tile, prediction_status,
                            coordinates='In context · Screenshot pixels')
        dimensions = '—' if frame is None else f'{frame.size[0]} × {frame.size[1]}'
        self.image_status.setText(f'In context · Screenshot: {dimensions}')
        self.image_status.setToolTip('Evidence mapped into the original screenshot coordinates.')

    @staticmethod
    def _prediction_image(mode, dense, **blend):
        if mode == OVERVIEW_MODE:
            return prediction_overview(dense.fields, **blend)
        return channel_image(dense.fields, CHANNEL_MODES.index(mode), **blend)

    def _set_context(self, mode, source, source_key, tile, dense, opacity, dim_background):
        key = ('context', mode, source_key, id(tile), dense)
        if key != self._view_key:
            image = None
            if dense is not None:
                image = self._prediction_image(mode, dense)
            elif tile is not None:
                image = mask_image(tile) if mode == 'Known mask' else tile.image
            size = (source.shape[1], source.shape[0]) if isinstance(source, np.ndarray) else (
                source.size if source is not None else None)
            evidence = None if size is None else ContextualEvidence(
                size, tile, image, evidence_opacity=opacity, dim_background=dim_background)
            self._set_image('context', key, source, screenshot_key=source_key, evidence=evidence)
        elif (evidence := self.canvas.contextual_evidence) is not None:
            if (evidence.evidence_opacity, evidence.dim_background) != (opacity, dim_background):
                evidence.evidence_opacity = opacity
                evidence.dim_background = dim_background
                self.canvas.update()

    def update_recorded(self, source, observation, dense, *, mode, in_context, opacity, dim_background):
        """Present a resolved recording without consulting the Live session."""
        if dense is None or mode == 'Source image':
            key = ('source', observation)
            if key != self._view_key:
                self._set_image('source', key, source, screenshot_key=observation)
            return
        prediction = mode in PREDICTION_MODES
        if prediction:
            kind = 'prediction_overview' if mode == OVERVIEW_MODE else 'prediction'
        else:
            kind = 'mask' if mode == 'Known mask' else 'observation'
        background = dense.model_input
        if in_context:
            self._set_context(mode, source, observation, dense.tile, dense if prediction else None,
                              opacity, dim_background)
        else:
            key = (kind, mode, dense, opacity if prediction and background is not None else None)
            if key != self._view_key:
                if prediction:
                    image = self._prediction_image(mode, dense, background=background, opacity=opacity)
                else:
                    image = mask_image(dense) if kind == 'mask' else background
                if self._view_key is not None and key[:-1] == self._view_key[:-1]:
                    self._view_key = key
                    self.canvas.update_image_pixels(image)
                else:
                    self._set_image(kind, key, image)
        snapshot = dense.snapshot
        coordinates = ('In context · Screenshot pixels' if in_context else
                       'Montage pixels' if mode == OVERVIEW_MODE else 'Model-input pixels')
        origin = snapshot.origin.value.replace('_', ' ').capitalize()
        detail = (' · White = known, black = unknown' if kind == 'mask' else
                  ' · Full strength (prepared RGB unavailable)'
                  if prediction and not in_context and background is None else '')
        if dense.tile is None:
            detail += ' · Sampling transform unavailable'
        self.content_label.setText(
            f'Recorded {mode} · {origin} · Model load ID {snapshot.model_id} · '
            f'{snapshot.device} · {snapshot.duration_ms:.1f} ms · {coordinates}{detail}')
        self.legend_label.setVisible(prediction)
        if prediction:
            self.legend_label.setText(self._prediction_legend(mode))
        space = 'Screenshot' if in_context else 'Montage' if mode == OVERVIEW_MODE else 'Model input'
        width, height = self.canvas.image_size
        self.image_status.setText(f'Historical · {space}: {width} × {height}')
        self.image_status.setToolTip(f'Recorded image artifact {observation[0]}')

    @staticmethod
    def _prediction_legend(mode):
        legend = (PHASE_LEGEND + '; ' + PROBABILITY_LEGEND if mode == OVERVIEW_MODE else
                  PHASE_LEGEND if mode in CHANNEL_MODES[:4] else PROBABILITY_LEGEND)
        return legend + ' · Unknown pixels shown unmasked'

    def _update_labels(self, mode, kind, dense, tile, prediction_status, *, coordinates='Model-input pixels'):
        if kind == 'source':
            self.content_label.setText('Source image · Screenshot pixels')
            self.legend_label.clear()
            self.legend_label.hide()
        elif mode in PREDICTION_MODES:
            self.legend_label.clear()
            self.legend_label.hide()
            if dense is None:
                status = prediction_status or 'Prediction unavailable'
                suffix = f' · {coordinates}' if coordinates != 'Model-input pixels' else ''
                self.content_label.setText(f'{mode} · {status}{suffix}')
            else:
                request = dense.request
                leaf = 'Trial' if request.identity.kind == 'trial' else 'Observation'
                self.content_label.setText(f'{mode} · {leaf} {request.identity.subindex} · Diagnostic re-inference · '
                                           f'{request.provenance.resolved_device} · {dense.duration_ms:.1f} ms · '
                                           f'{"Montage pixels" if mode == OVERVIEW_MODE else coordinates}')
                self.legend_label.setText(self._prediction_legend(mode))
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

    def update_cursor_status(self, inspection, *, recorded=None):
        if self.kind == 'context':
            self._update_context_cursor(inspection)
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
            if recorded is None:
                selection = self.session.selection
                snapshot = selection.snapshot
                tile = None if snapshot is None else snapshot.prepared(selection.selected)
                dense = selection.dense_prediction
            else:
                tile, dense = recorded.tile, recorded
            if self.kind == 'prediction' and inspection.pixel is not None:
                if dense is not None:
                    x, y = inspection.pixel
                    channel = CHANNEL_MODES.index(self._view_key[1])
                    detail = f'Pixel: {x}, {y} | Value: {dense.fields[channel, y, x]:.6f}'
            text = f'Model input: {inspection.x:.3f}, {inspection.y:.3f} | {detail}'
            if tile is not None and inspection.pixel is not None:
                sx, sy = tile.input_to_screen((inspection.x, inspection.y))
                x, y = inspection.pixel
                text += f' | Screenshot: {sx:.3f}, {sy:.3f} | {"Known" if tile.known_mask[y, x] else "Unknown"}'
            elif recorded is not None and inspection.pixel is not None:
                x, y = inspection.pixel
                text += f' | {"Known" if recorded.known_mask[y, x] else "Unknown"}'
            self.cursor_status.setText(text)
            self.cursor_status.setToolTip(
                'Model-input coordinates; screenshot mapping uses this observation’s transform.'
                if tile is not None else 'Model-input coordinates.')
            return
        text = f'Image pixels: {inspection.x:.3f}, {inspection.y:.3f} | {detail}'
        if self.kind == 'source':
            frame = self.session.frame
            if (valid_frame_mapping(frame) and inspection.pixel is not None
                    and 0 <= inspection.x < frame.size[0] and 0 <= inspection.y < frame.size[1]):
                dx, dy = frame.mapping.to_desktop(inspection.x, inspection.y)
                text += f' | Desktop logical: {dx:.3f}, {dy:.3f}'
            text = self._cell_cursor(text, inspection)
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

    def _cell_cursor(self, text, inspection):
        if inspection.pixel is not None:
            hit = hit_recognition(self.session.selection, inspection.x, inspection.y)
            if hit is not None:
                identity, (row, column) = hit
                text += f' | Recognition cell row {row}, column {column} · Geometry {identity.index + 1}'
        return text
