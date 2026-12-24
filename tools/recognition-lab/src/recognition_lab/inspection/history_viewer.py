"""Read-only viewing of images and results explicitly associated with a record."""
from PIL import Image
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox
from ..viewer.viewport import reanchor_viewport
from ..gameplay import select_guess
from ..history.dense_presentation import RecordedDenseEvidence, dense_outputs, dense_snapshot
from ..viewer.content import ViewerContent
from ..history.solver_visualization import prepare_solver
from ..execution import Execution, InputContext, Iteration, Operation
from ..history.resolution import displayed_result_link, resolve_state, resolve_workflow_result
from ..history.gameplay_presentation import capture_accepted, is_gameplay, only, reused_grid
from ..history.visualization import (prepare_visualization,
                                      standalone_solver, visualization_key)
from ..viewer.cell_visualization import CONFIDENCE_LEGEND, STATE_LEGEND, draw_cell_outline
from ..viewer.rendering import RecognitionStyle, draw, draw_selection, rendering_availability
from ..viewer.solver_visualization import (draw_solver_guess, draw_solver_overlay,
                                           solver_overlay_description)
from ..viewer.selection import image_point, selection_region
from .cell_inspection import hit_cell, recorded_cell_details, selected_bounds
from .solver_inspection import solver_cell_details
from .historical_recognition import HistoricalRecognition


class HistoryViewer:
    def __init__(self, window):
        self.window = window
        self.record = self.saved = self.state = None
        self._result_key = self._result_role = self._inspection_state = None
        self._solver_key = self._image_key = self._visualization_key = None
        self.prepared = self.presentation = self._inspector_key = None
        self._saved_layers = ()
        self.selected_cell = self._cell_inspector_key = None
        self.solver = None
        self._images = []
        self._source = self._dense_key = self.dense = self.content = None
        self.mode = QComboBox()
        self.mode.setToolTip('Recorded images associated with the selected record')
        self.mode_action = window.viewer_toolbar.insertWidget(window.actions['geometry_viewer'], self.mode)
        self.mode_action.setVisible(False)
        self.mode.currentIndexChanged.connect(self.draw)
        window.history_panel.can_inspect = self.can_inspect
        window.history_panel.record_selected.connect(self.select)
        window.history_panel.records_refreshed.connect(self.refresh)
        window.history_panel.live_requested.connect(self.return_to_live)
        window.history_inspector.navigate.connect(window.history_panel.select_record)
        window.explorer_tabs.currentChanged.connect(self.inspect_selection)

    @property
    def active(self): return self.record is not None

    @property
    def can_present_in_context(self):
        return self._source is not None and self.dense is not None and self.dense.tile is not None

    def can_inspect(self):
        w = self.window
        return not (w.operations.active or w.capture_in_progress or w.gameplay_controller.active)

    def select(self, identity):
        w = self.window
        if not self.can_inspect():
            w.history_panel.return_to_live()
            return
        identity, role = identity if isinstance(identity, tuple) else (identity, None)
        repo = w.history_recorder.repository
        try:
            record = repo.store.get(identity)
        except KeyError:
            w.history_panel.return_to_live()
            return
        if not isinstance(record, (Execution, InputContext, Iteration, Operation)):
            w.history_panel.return_to_live()
            return
        owner = self._workflow(record)
        if (role is not None or self._result_key is None or owner.id != self._result_key[0]
                or isinstance(record, Execution) and not w.history_panel.inspection_only):
            self._result_role = role
        if not self.active:
            self.saved = (w.canvas.source_image, w.canvas.transform, w.canvas.mode,
                          w.workspace.currentWidget(), w.inspector_pages.currentWidget(),
                          w.inspection_tabs.currentWidget(), w.canvas.contextual_evidence,
                          (w.canvas.width(), w.canvas.height()) if w.canvas.isVisible() else None,
                          w.canvas.tracked_dpr, w.size())
            checks = (w.show_overlays, *w.layer_default_checks)
            self._saved_channel = w.prediction_views.checkedAction()
            self._saved_presentation = w.geometry_presentation.checkedAction()
            self.evidence_mode = w._preferred_geometry_evidence
            self.content = ViewerContent(w.session, w.canvas, w.content_label, w.legend_label,
                                         w.image_status, w.cursor_status)
            self._saved_layers = tuple((check.setChecked, check.isChecked()) for check in checks) + tuple(
                (setter, getter()) for _, _, _, getter, setter, _ in w.layer_default_settings)
            self.mode_action.setVisible(True)
            w.workspace.setCurrentWidget(w.viewer_container)
        self._inspect_record(record, owner)
        w.update_secondary_viewer_toolbar()
        w.refresh_inspector_tabs(restore=w.history_inspector)
        w.update_action_states()

    def _workflow(self, record):
        if isinstance(record, (Execution, InputContext)):
            return record
        return self.window.history_recorder.repository.store.get(record.execution_id)

    def refresh(self):
        if not self.active or not self.can_inspect():
            return
        repo = self.window.history_recorder.repository
        try:
            record = repo.store.get(self.record.id)
        except KeyError:
            self.window.history_panel.return_to_live()
            return
        self._inspect_record(record, self._workflow(record))

    def _inspect_record(self, record, owner):
        w = self.window
        repo = w.history_recorder.repository
        link = displayed_result_link(owner, self._result_role) if isinstance(owner, Execution) else None
        ids = (link.source_id, *link.artifact_ids) if link is not None else ()
        legacy = None
        if isinstance(owner, InputContext) or (owner.name == 'dense inspection' and link is None):
            legacy = resolve_state(repo, owner.id)
        key = (owner.id, link, tuple(repo.has_payload(identity) for identity in ids if identity is not None),
               legacy.artifacts if legacy is not None else ())
        result_changed = key != self._result_key
        self.record = record
        if result_changed:
            same_legacy_owner = legacy is not None and self._result_key is not None and self._result_key[0] == owner.id
            observation_id = self._image_key[0] if same_legacy_owner else None
            self._result_key = key
            self.state = legacy if legacy is not None else resolve_workflow_result(repo, owner, link)
            self._apply_result(link, observation_id)

        # The execution inspector still exposes operation inputs, outputs and
        # causal evidence independently of what is displayed in the Viewer.
        inspection = legacy if legacy is not None and record.id == owner.id else resolve_state(repo, record.id)
        inspection_changed = inspection != self._inspection_state
        if inspection_changed:
            self._inspection_state = inspection
            w.history_inspector.set_record(record, state=inspection)
        if (result_changed or inspection_changed) and isinstance(record, Operation):
            self._focus_operation(record)
        self.inspect_selection()

    def _apply_result(self, link, observation_id):
        self._images = list(self.state.observations)
        with QSignalBlocker(self.mode):
            self.mode.clear()
            for observation in self._images:
                ref = observation.reference
                label = 'Recaptured image' if ref.artifact_type == 'gameplay_recapture' else 'Input image'
                if link is not None and link.role != 'default':
                    label += f' · {link.role.capitalize()}'
                    if ref.artifact_type == 'gameplay_recapture' and not capture_accepted(
                        self.window.history_recorder.repository, ref
                    ):
                        label += ' · Rejected or unconfirmed capture'
                self.mode.addItem(f'{label} · {ref.id}')
            if not self._images:
                self.mode.addItem('Image unavailable')
            index = next((i for i, item in enumerate(self._images)
                          if item.reference.id == observation_id), 0)
            self.mode.setCurrentIndex(index)
        self.draw()

    def _focus_operation(self, operation):
        repo = self.window.history_recorder.repository
        store = repo.store
        outputs = store.output_artifacts(operation.id)
        targets = {ref.id for ref in outputs}
        displayed = {item.reference for item in self.state.artifacts}
        if any(ref in displayed and ref.artifact_type == 'solver_result' for ref in outputs):
            targets.update(ref.id for ref in store.input_artifacts(operation.id)
                           if ref.artifact_type == 'recognition_cells')
        if targets and self.presentation.focus_artifacts(targets):
            self.window.result_tree_controller.sync_selection()

    def update_solver(self, observation):
        w = self.window
        refs = [item for item in self.state.artifacts
                if item.reference.artifact_type == 'solver_result' and 'output' in item.roles]
        observation_id = observation.reference.id if observation is not None else None
        standalone = standalone_solver(self.state.record)
        # A board-level summary may be shown when its image provenance is unknown.
        result = next((item for item in reversed(refs)
                       if not item.observation_ids or item.observation_ids == (observation_id,)), None)
        gameplay = is_gameplay(self.state)
        if standalone or gameplay:
            result = refs[0] if len(refs) == 1 else None
        key = (result, observation_id, self._visualization_key)
        if key == self._solver_key:
            return
        self._solver_key = key
        analysis = payload = None
        if result is not None and result.available:
            try:
                payload = w.history_recorder.repository.payload(result.reference.id)
                analysis = payload['analysis']
            except (KeyError, TypeError, ValueError):
                pass
        self.solver = prepare_solver(w.history_recorder.repository, self.state, result, observation,
                                     self.prepared, analysis, gameplay=gameplay) if self._source is not None else None
        dashboard = w.solver_dashboard
        values = {key: 'Unavailable' for key in dashboard.fields}
        if analysis is not None:
            def text(value): return str(getattr(value, 'value', value))
            values.update(counts=f"{len(analysis['safe'])} safe · {len(analysis['mines'])} mines · {len(analysis['unresolved'])} unresolved",
                          method=text(analysis['method']), completion=text(analysis['status']),
                          consistency=text(analysis['consistency']), nodes=str(analysis['nodes']),
                          search_calls=str(analysis['search_calls']), readiness='Historical · read-only')
            if standalone or gameplay:
                duration = payload.get('duration_ms')
                if duration is not None:
                    values['duration'] = f'{duration:.1f} ms'
                if self.solver is not None:
                    board = self.solver.request.recognition.board
                    values['grid'] = f'{board.rows} × {board.columns}'
                    if self.solver.drawable:
                        guess = select_guess(self.solver.analysis, board)
                        if self.solver.analysis.safe:
                            values['risk'] = '0.00%'
                            values['next_step'] = f'{len(self.solver.analysis.safe)} safe to reveal'
                        elif guess is not None:
                            values['risk'] = values['guess'] = f'{float(guess[0]) * 100:.2f}%'
                            row, column = guess[1]
                            values['next_step'] = f'Guess at row {row + 1}, column {column + 1}'
                        elif self.solver.analysis.mines:
                            values['next_step'] = f'{len(self.solver.analysis.mines)} proven mines'
            compatible = self.solver is not None if standalone or gameplay else bool(result.observation_ids)
            dashboard.status.setText('Historical solver result' if compatible else
                                     'Historical solver result · image provenance unavailable')
        else: dashboard.status.setText('Historical solver result unavailable')
        for key, value in values.items(): dashboard.fields[key].setText(value)

    @property
    def inspecting_recognition(self):
        return (self.active and self.presentation is not None
                and bool(self.presentation.items)
                and self.window.explorer_tabs.currentWidget() is self.window.recognition_explorer)

    @property
    def inspected_cell(self):
        if self.selected_cell is not None and self.presentation is not None:
            identity, cell = self.selected_cell
            if identity == self.presentation.selected and identity in self.presentation.cell_boards:
                return cell
        return None

    def click(self, point):
        if not self.can_inspect():
            return
        w = self.window
        if self.content.kind != 'source':
            return
        position = image_point(w.canvas.transform, point, w.canvas.image_size)
        scope = w.visualization_state.scope.grids
        if position is not None and self.presentation is not None:
            for identity, board in reversed(self.presentation.cell_boards.items()):
                if scope is not None and identity.index not in scope:
                    continue
                cell = hit_cell(board, *position)
                if cell is not None:
                    self.selected_cell = (identity, cell)
                    self.presentation.select(identity)
                    w.result_tree_controller.sync_selection()
                    w.explorer_tabs.setCurrentWidget(w.recognition_explorer)
                    self.inspect_selection(restore=w._inspector_widgets['cell'])
                    self.redraw()
                    return
        if self.selected_cell is not None:
            self.selected_cell = None
            self.inspect_selection()
            self.redraw()

    def inspect_selection(self, *args, reveal=False, restore=None):
        if not self.active:
            return
        w = self.window
        if self.inspecting_recognition:
            key = (self.presentation, self.presentation.selected, self.record.id)
            if key != self._inspector_key:
                self._inspector_key = key
                w.inspector_controller.numeric_previews.set_result(None)
                w.inspector_controller.show_properties(self.presentation.sections(self.record.id))
            cell = self.inspected_cell
            if cell is not None:
                identity = self.presentation.selected
                cell_key = (key, cell, self._image_key, self._solver_key)
                if cell_key != self._cell_inspector_key:
                    self._cell_inspector_key = cell_key
                    snapshot = self.presentation.resolve(identity)
                    board = self.presentation.cell_boards[identity]
                    inspector = w.inspector_controller.cell_inspector
                    inspector.set_details(
                        recorded_cell_details(snapshot, board, cell, self._source),
                        provenance=(f'Grid {identity.index} · detection {snapshot.detection_index} (zero-based)\n'
                                    f'Cell artifact {identity.snapshot[-1]} · model load ID {snapshot.model_id}'),
                    )
                    solver = self.solver
                    if solver is not None and solver.cell_artifact == identity.snapshot[-1]:
                        details = solver_cell_details(solver.request.recognition, cell, solver)
                        inspector.set_solver_details(details)
                    else:
                        inspector.solver_summary.setText('Compatible recorded solver result unavailable.')
        if reveal and self.inspecting_recognition:
            restore = w._inspector_widgets['properties']
        w.refresh_inspector_tabs(restore=restore)

    def select_object(self):
        if self.can_inspect():
            self.inspect_selection()
            self.redraw()

    def draw(self, *args):
        if not self.active: return
        w = self.window
        repository = w.history_recorder.repository
        index = self.mode.currentIndex()
        observation = self._images[index] if 0 <= index < len(self._images) else None
        image_key = (observation.reference.id, observation.available) if observation is not None else (None, False)
        image_changed = image_key != self._image_key
        if image_changed:
            self._image_key = image_key
            image = None
            if image_key[1] and repository.image_dimensions(image_key[0]) is not None:
                try:
                    image = Image.fromarray(repository.payload(image_key[0]))
                except (KeyError, ValueError):
                    pass
            self._source = image
            self.content.reset_navigation()
        consumed_cells = standalone_solver(self.state.record)
        evidence = visualization_key(repository, self.state, image_key[0])
        refs = [item.reference for item in self.state.artifacts]
        cell = only(refs, ('recognition_cells',))
        image = observation.reference if observation is not None else None
        reuse = None
        if cell is not None and image is not None and any(
            ref.artifact_type == 'gameplay_recognition_binding' for ref in refs
        ):
            candidate = reused_grid(repository, cell, image)
            if candidate is not None and all(ref in refs for ref in candidate[:2]):
                reuse = candidate
        key = (consumed_cells, evidence, reuse)
        if key != self._visualization_key:
            self._visualization_key = key
            self.prepared = prepare_visualization(repository, key[1], consumed_cells=consumed_cells, reuse=reuse)
        self.update_solver(observation)
        outputs = dense_outputs(self.state, image_key[0])
        presentation_key = (image_key, key, outputs)
        if self.presentation is None or self._presentation_key != presentation_key:
            self._presentation_key = presentation_key
            selected = self.presentation.selected if self.presentation is not None else None
            self.presentation = HistoricalRecognition(
                self.prepared, image_key[0], selected, self.select_object,
                dense=tuple((item.reference.id, value) for item in outputs
                            if (value := dense_snapshot(repository, item)) is not None))
            if self.selected_cell is not None:
                identity, cell = self.selected_cell
                if (self._source is None or
                        selected_bounds(self.presentation.cell_boards.get(identity), cell) is None):
                    self.selected_cell = None
            w.result_tree_controller.set_presentation(self.presentation)
            w.update_empty_states()
            w.result_tree.setEnabled(self.can_inspect() and bool(self.presentation.items))
        self.inspect_selection()
        self.redraw()

    def update_content(self):
        w = self.window
        selected = self.presentation.selected if self.presentation is not None else None
        identity = selected if selected is not None and selected.kind == 'dense' else None
        key = (self._image_key, identity) if identity is not None else None
        if key != self._dense_key:
            self._dense_key = key
            self.dense = (RecordedDenseEvidence.decode(self.presentation.resolve(identity), self._source)
                          if identity is not None else None)
        available = self.dense is not None
        actions = w.geometry_evidence_actions
        actions['Model input'].setEnabled(available and self.dense.model_input is not None)
        actions['Model output'].setEnabled(available)
        actions['Known mask'].setEnabled(available)
        preferred = actions[self.evidence_mode]
        (preferred if preferred.isEnabled() else actions['Source image']).setChecked(True)
        mode = w.active_content_mode()
        in_context = w._geometry_in_context(mode)
        w.update_secondary_viewer_toolbar()
        w.evidence_opacity.set_value(w._active_opacity(mode))
        self.content.update_recorded(self._source, self._image_key, self.dense, mode=mode,
                                     in_context=in_context, opacity=w.evidence_opacity.value,
                                     dim_background=w.dim_background.isChecked())
        if mode == 'Source image':
            size = w.canvas.image_size
            w.content_label.setText('Historical · ' + (self.mode.currentText() if size else 'Image unavailable'))
            w.image_status.setText(f'Historical: {size[0]} × {size[1]}' if size else 'Historical image unavailable')
            w.image_status.setToolTip('Recorded pixels; historical desktop mapping unavailable')

    def redraw(self):
        w = self.window
        result = self.prepared
        if result is None:
            return
        self.update_content()
        presentation = self.presentation
        identity = presentation.selected if presentation is not None else None
        w.visualization_state.sync(presentation, identity)
        scope = w.visualization_state.scope
        grid_indices = (None if scope.grids is None else
                        {result.grids[index].detection_index for index in scope.grids})
        boards = tuple(board for index, board in zip(result.board_indices, result.boards, strict=True)
                       if grid_indices is None or index in grid_indices)
        numeric_labels = result.numeric_labels
        if identity is not None and identity.kind == 'numeric':
            value = presentation.resolve(identity)
            numeric_labels = ((value.detection_index, value.text),)

        image_size = w.canvas.image_size if self.content.kind == 'source' else None
        availability = rendering_availability(result, scope, numeric_labels, source_image=image_size is not None)
        availability['cell'] = image_size is not None and bool(boards)
        solver = self.solver
        availability['solver'] = (image_size is not None and solver is not None and solver.drawable
                                  and (grid_indices is None or solver.detection_index in grid_indices))
        if scope.detections is not None:
            availability['detections'] &= bool(scope.detections)
        if scope.grids is not None:
            has_edges = any(result.grids[index].candidate_edges is not None for index in scope.grids)
            availability['boundaries'] &= has_edges
            availability['centers'] &= has_edges
        w.visualization_state.set_availability(availability)
        w.update_layer_tips(source_image=image_size is not None, content_mode=w.active_content_mode())
        for key, widget in w.visualization_state.widgets.items():
            widget.setEnabled(bool(availability.get(key)))
        w.cell_overlay.setEnabled(availability['cell'])
        w.cell_opacity.setEnabled(availability['cell'])
        w.solver_probability_labels.setEnabled(availability['solver'] and solver.has_probability_labels)
        solver_visible = w.visualization_state.effective('solver')
        probability_labels = w.solver_probability_labels.isChecked()
        w.solver_overlay_legend.setText(solver_overlay_description(solver if solver_visible else None)
                                       if availability['solver'] else 'Historical solver visualization unavailable')
        cell_mode = w.cell_overlay.currentText()
        cell_visible = w.visualization_state.effective('cell')
        w.cell_legend.setText('Cell visualization unavailable for this content' if not availability['cell'] else
                              'Cell visualization off' if not cell_visible else
                              STATE_LEGEND if cell_mode == 'Predicted states' else CONFIDENCE_LEGEND)
        if self.content.kind != 'source':
            w.canvas.set_visualization(None)
            return
        labels = [label for key, label in (
            ('detections', 'detections'), ('numeric', 'numeric results'), ('boundaries', 'grid geometry'),
            ('cell', 'cell results'), ('crops', 'crop regions'), ('solver', 'solver results')) if availability[key]]
        w.legend_label.setText('Recorded overlays available · ' + ', '.join(labels) if labels else
                               'No recorded overlays available for this image')
        if result.reused_geometry:
            w.legend_label.setText(w.legend_label.text() + ' · Reused detection and geometry')
        w.legend_label.show()

        layers = {key: w.visualization_state.effective(key) for key in w.layer_widgets}
        style = RecognitionStyle(w.stroke_mode.currentData(), w.stroke_width.value(), w.vector_opacity.value() / 100)
        cell_opacity = w.cell_opacity.value() / 100
        annotation_opacity = w.annotation_opacity.value() / 100
        overlap_opacity = w.annotation_overlap_opacity.value() / 100

        bounds = selection_region(presentation, identity,
                                  None if identity is not None and identity.kind in ('detection', 'numeric') else layers)

        cell_bounds = None
        if (self.inspected_cell is not None
                and (scope.grids is None or identity.index in scope.grids)):
            cell_bounds = selected_bounds(presentation.cell_boards[identity], self.inspected_cell)

        def visualize(canvas, magnification, dpr):
            if cell_visible:
                for board in boards:
                    w.draw_viewer_cells(canvas, board, cell_mode, cell_opacity, magnification, fills=True)
            if solver_visible:
                draw_solver_overlay(canvas, solver, magnification=magnification, dpr=dpr, guess_outline=False)
            if solver_visible:
                draw_solver_guess(canvas, solver, magnification, dpr)
            draw(canvas, result, layers, style, magnification, dpr, numeric_labels, image_size, scope,
                 annotation_opacity=annotation_opacity, overlap_opacity=overlap_opacity, restrict_grid_lines=True)
            if cell_visible:
                for board in boards:
                    w.draw_viewer_cells(canvas, board, cell_mode, cell_opacity, magnification, fills=False)

            if solver_visible and probability_labels:
                draw_solver_overlay(canvas, solver, magnification=magnification, dpr=dpr,
                                    fills=False, labels=True, guess_outline=False)

            draw_selection(canvas, bounds, magnification, dpr, style.opacity)
            draw_cell_outline(canvas, cell_bounds, magnification, dpr)

        w.canvas.set_visualization(visualize if image_size is not None and (labels or bounds or cell_bounds) else None)

    def cursor(self, inspection):
        if not self.active: self.window.viewer_content.update_cursor_status(inspection)
        elif self.content.kind != 'source':
            self.content.update_cursor_status(inspection, recorded=self.dense)
        else: self.window.cursor_status.setText(f'Historical pixels: {inspection.x:.3f}, {inspection.y:.3f} | Pixel: {inspection.pixel}')

    def return_to_live(self):
        if not self.active: return
        w = self.window
        image, transform, mode, workspace, inspector, inspection_panel, evidence, size, dpr, window_size = self.saved
        for setter, value in self._saved_layers:
            setter(value)
        self._saved_layers = ()
        self.record = self.saved = self.state = None
        self._result_key = self._result_role = self._inspection_state = None
        self._solver_key = self._image_key = self._visualization_key = None
        self.prepared = self.presentation = self._inspector_key = None
        self._source = self._dense_key = self.dense = self.content = None
        self._saved_channel.setChecked(True)
        self._saved_presentation.setChecked(True)
        w.evidence_opacity.setEnabled(True)
        w.dim_background.setEnabled(True)
        for action in w.geometry_presentation_actions.values():
            action.setEnabled(True)
        w.result_tree_controller.set_presentation(None)
        w.update_empty_states()
        w.inspector_controller.refresh()
        for widget in (*w.visualization_state.widgets.values(), w.cell_overlay, w.cell_opacity,
                       w.solver_probability_labels):
            widget.setEnabled(True)
        self.selected_cell = self._cell_inspector_key = None
        self.solver = None
        self._images = []
        self.mode_action.setVisible(False)
        w.canvas.set_image(image)
        w.canvas.set_contextual_evidence(evidence)
        w.history_timeline.return_to_live()
        w.workspace.setCurrentWidget(workspace); w.refresh_inspector_tabs(restore=inspector)
        w.inspection_tabs.setCurrentWidget(inspection_panel)
        w.update_action_states()
        w.redraw(); w.viewer_content.clear_cursor_status()
        if mode == 'manual':
            # Restore the transform after the live controls resize the canvas.
            w.viewer_layout.activate()
            new_size = (w.canvas.width(), w.canvas.height())
            resized = w.size() != window_size or w.canvas.tracked_dpr != dpr
            if resized and size is not None and min(*size, *new_size) > 0:
                transform = reanchor_viewport(transform, size, new_size, dpr, w.canvas.tracked_dpr)
            w.canvas.set_transform(transform)
