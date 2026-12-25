import sys
from contextlib import ExitStack
from pathlib import Path
from dataclasses import replace
from PIL import Image
import numpy as np
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, QSize, Qt, QThread, QTimer, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialogButtonBox, QDockWidget, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QHeaderView, QLabel, QListWidget, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QTabWidget, QToolBar,
    QToolButton, QTreeWidget, QVBoxLayout, QWidget,
)

from ..wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from ..capture.frame import Frame, FrameMetadata
from ..capture.coordinate_verification import DisplayConfiguration, ScreenInfo, validate_primary_mapping
from ..capture.screen import capture_frame, capture_provenance, monitors, rebind_restored_capture, screen_token
from ..capture.region_selection import screen_for_monitor, select_region
from ..diagnostics.live_performance import LivePerformance
from ..diagnostics.panel import DiagnosticsPanel
from ..diagnostics.performance_panel import PerformancePanel
from ..diagnostics.session_log import SessionLog
from ..gameplay_readiness import bound_gameplay_readiness, gameplay_readiness, plan_description
from ..inspection.history_inspector import HistoryInspector
from ..inspection.history_timeline import HistoryTimeline
from ..inspection.history_panel import HistoryPanel
from ..inspection.history_viewer import HistoryViewer
from ..inspection.cell_inspection import hit_recognition, selected_bounds
from ..inspection.dense_inspection import (CHANNEL_MODES, CHANNEL_NAMES, OVERVIEW_MODE, PREDICTION_MODES,
                                          unavailable_reason)
from ..inspection.inspector_controller import InspectorController, selected_numeric_result
from ..inspection.performance_inspection import recognition_performance, viewer_producer
from ..inspection.result_tree_controller import ResultTreeController
from ..models.configuration import MODEL_KEYS, checkpoint_path, model_directory, stored_path
from ..models.configuration_controller import ModelConfigurationController
from ..models.controls import ModelControls
from ..models.lifecycle_controller import ModelLifecycleController
from ..paths import PROJECT_ROOT
from ..recognition.trace import TraceRecorder, trace_context, trace_scope
from ..recognition.controller import RecognitionController
from ..recognition.persistence import load_run_all, save_run_all
from ..recognition.pipeline import Pipeline, Settings
from ..recognition.provenance import stage_summary
from ..recognition.reporting import completion_summary, grid_validation_messages
from ..recognition.session import RecognitionSession
from ..recognition.state import ResultId
from ..history.recording import HistoryRecorder
from ..history.recognition import RecognitionExecutionRecorder
from ..history.solver import SolverExecutionRecorder
from ..solver_controller import SolverController
from ..solver_evidence import SolverSettings
from ..viewer.cell_labels import CellLabels
from ..viewer.cell_visualization import (CONFIDENCE_LEGEND, STATE_LEGEND, draw_cell_outline,
                                         draw_cells)
from ..viewer.content import CONTEXTUAL_MODES, ViewerContent
from ..viewer.desktop_overlay import Overlay, OverlayState
from ..viewer.image_viewer import ImageViewer
from ..viewer.toolbar import EvidenceOpacityAction, set_control_description, style_text_button
from ..viewer.rendering import (RecognitionStyle, current_numeric_labels, rendering_availability, draw,
                                draw_boundary_selection, draw_inspection_detection_outlines,
                                draw_selection)
from ..viewer.selection import hit_detection, image_point, selection_region
from ..viewer.viewport import WHEEL_STEP_FACTOR
from ..viewer.visualization_scope import VisualizationState
from ..viewer.label_appearance import (ADAPTIVE, DEFAULT_LABEL_APPEARANCE, LABEL_APPEARANCE_LABELS,
                                       LabelBackdrop, normalize_label_appearance)
from ..viewer.solver_visualization import (draw_action_outlines, draw_solver_overlay,
                                           prepare_solver_presentation, solver_overlay_description,
                                           solver_presentation_key, visible_solver_results)
from ..viewer.zoom_selector import ZoomSelector
from ..viewer.zoom_text import format_percent
from .configuration_dialog import ConfigurationDialog
from .icons import icon
from .gameplay_controller import GameplayController
from .operations import OperationController
from .component_layers import ComponentLayers
from .preferences_controller import PreferencesController
from .workspace_controller import WorkspaceController
from .solver_dashboard import SolverDashboard


_DEFAULT_VISIBLE_LAYERS = frozenset({'detections', 'detection_labels', 'numeric', 'boundaries', 'solver'})
_DEFAULT_CELL_MODE = 'Predicted states'
_DEFAULT_CELL_OPACITY = 65
_EVIDENCE_PRESENTATION_KEY = 'viewer/evidence_presentation'
_DIM_BACKGROUND_KEY = 'viewer/dim_background'
_OPACITY_PREFERENCES = {
    'In context': ('viewer/prediction_opacity', 50),
    'Isolated': ('viewer/isolated_opacity', 100),
}
_DEFAULT_ANNOTATION_OPACITY = 100
_DEFAULT_ANNOTATION_OVERLAP_OPACITY = 60
_DEFAULT_VECTOR_STYLE = RecognitionStyle()
_SOLVER_BOOLEAN_PREFERENCES = (
    ('separate_unconstrained_colors', 'layers/separate_unconstrained_colors', True),
    ('unconstrained_probabilities', 'layers/unconstrained_probabilities', True),
    ('next_action_outlines', 'layers/next_action_outlines', True),
)
_LABEL_APPEARANCE_KEY = 'layers/label_appearance'


class _LayerLegend(QLabel):
    def __init__(self, text=''):
        super().__init__(text)
        # Fill the form field and take the vertical space reserved for wrapped text.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setWordWrap(True)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Minesweeper Recognition Lab')
        self.resize(1450, 850)
        self._initialize_state()
        self._initialize_settings()
        self._build_workspace()
        self._create_actions()
        self.setup_shortcuts()
        self.setup_viewer_toolbar()
        self._build_welcome_page()
        self._build_explorer_dock()
        self._build_configuration_dialog()
        self._build_inspection_dock()
        self._build_diagnostics_dock()
        docks = (self.explorer_dock, self.inspection_dock, self.diagnostics_dock)
        WorkspaceController.initialize_docks(self, *docks)
        self._build_menus()
        self._build_main_toolbar()
        self.workspace_controller = WorkspaceController(
            self, *docks, self.bar, self.actions['focus'], self.app_settings,
            self.preferences_controller.restore_workspace_enabled, self.update_action_states)
        self.actions['reset_layout'].triggered.connect(self.workspace_controller.reset_layout)
        self.actions['focus'].triggered.connect(self.workspace_controller.toggle_focus)
        self.actions['exit_focus'].triggered.connect(self.workspace_controller.exit_focus)
        self._build_status_bar()
        self.history_viewer = HistoryViewer(self)
        self.history_timeline = HistoryTimeline(self)
        self._restore_session()
        self._connect_configuration_signals()
        self._refresh_initial_ui()
        if self._reuse_mss:
            self._initialize_mss()

    def _initialize_state(self):
        self.pipeline = Pipeline()
        self.session = RecognitionSession()
        self.live_performance = LivePerformance()
        self.history_recorder = HistoryRecorder()
        self.recognition_history = RecognitionExecutionRecorder(self.history_recorder, self.log_event, self.session)
        self.solver_history = SolverExecutionRecorder(
            self.history_recorder, self.log_event, capture_sources=self.recognition_history.solver_sources,
            display_numeric=self.recognition_history.display_numeric)
        self._display_screens = set()
        self._solver_presentation_cache = {}
        self._live_outline_signature = None
        application = QApplication.instance()
        application.screenAdded.connect(self._display_changed)
        application.screenRemoved.connect(self._display_changed)
        application.primaryScreenChanged.connect(self._display_changed)
        self._connect_display_screens()
        self.folder_files = []
        self.capture_in_progress = False
        self._dense_preview_timer = QTimer(self)
        self._dense_preview_timer.setSingleShot(True)
        self._dense_preview_timer.timeout.connect(self._request_dense_preview)
        self.session_log = SessionLog()
        self.operations = OperationController(lambda: self.session.generation, self.log_event, self)
        self.operations.started.connect(self.operation_started)
        self.operations.progress.connect(self.model_load_progress)
        self.operations.succeeded.connect(self.operation_succeeded)
        self.operations.failed.connect(self.operation_failed)
        self.operations.settled.connect(self.operation_settled)
        self.operations.discarded.connect(self.operation_discarded)
        self.operations.finished.connect(self.operation_finished)
        self.recognition_controller = RecognitionController(
            self.session, self.pipeline, self.operations, settings=self.settings,
            capture_in_progress=lambda: self.capture_in_progress, log_event=self.log_event,
            warn=lambda title, message: QMessageBox.warning(self, title, message),
            derived_changed=self.refresh_derived_results,
            dense_inspection_enabled=self._live_inspection_enabled,
            before_replace=lambda: self.canvas.cancel_pointer(),
            snapshot_changed=self.refresh_snapshot, status_changed=self.show_diagnostics,
            clear_result_selection=self.clear_run_all_result_selection,
            record_result=self.record_recognition_result,
            capture_reused=self.recognition_history.capture_reused,
            save_accepted_run=self._save_accepted_run)

        self.solver_controller = SolverController(
            self.session, self.operations, settings=self.solver_settings,
            capture_in_progress=lambda: self.capture_in_progress,
            changed=self.refresh_selection,
            warn=lambda title, message: QMessageBox.warning(self, title, message),
            log_event=self.log_event, history=self.solver_history, record_result=self.record_recognition_result)
        self.session.selection.solver_result_for = self.solver_controller.result_for
        self.gameplay_controller = GameplayController(self)

    def _initialize_settings(self):
        settings_dir = PROJECT_ROOT / '.local'
        settings_dir.mkdir(parents=True, exist_ok=True)
        self._saved_run_all = settings_dir / 'latest-run-all.zip'
        self.app_settings = QSettings(str(settings_dir / 'settings.ini'), QSettings.Format.IniFormat)
        self._reuse_mss = self.app_settings.value('capture/reuse_mss', False, type=bool)
        self._mss_instance = None
        self.app_settings.remove('layers/cell_visible')
        self.app_settings.remove('layers/automatic')
        # The toolbar exists by the time preferences are applied in _restore_session.
        self.preferences_controller = PreferencesController(
            self.app_settings, self, QApplication.style().objectName(),
            lambda style: self.bar.setToolButtonStyle(style), self.update_action_icons,
            persistence_changed=self._run_all_persistence_changed)
        self._startup_load_enabled = self.preferences_controller.auto_load_models()
        self._startup_load_scheduled = False
        self._closing = False
        self._auto_recognition_generation = None
        self._startup_load_timer = QTimer(self)
        self._startup_load_timer.setSingleShot(True)
        self._startup_load_timer.timeout.connect(self.startup_load_models)

    def _build_workspace(self):
        self.folder_open = False
        self.overlay = Overlay(self.overlay_state)
        self.canvas = ImageViewer()
        self.canvas.clicked.connect(self.viewer_clicked)
        self.workspace = QStackedWidget()
        self.setCentralWidget(self.workspace)
        self.viewer_container = QWidget()
        self.viewer_layout = QVBoxLayout(self.viewer_container)
        self.viewer_layout.setContentsMargins(0, 0, 0, 0); self.viewer_layout.setSpacing(0)
        self.viewer_toolbar = QToolBar('Viewer')
        self.viewer_toolbar.setMovable(False)
        self.viewer_layout.addWidget(self.viewer_toolbar)
        self.secondary_viewer_toolbar = QToolBar('Viewer tool controls')
        self.secondary_viewer_toolbar.setMovable(False)
        self.secondary_viewer_toolbar.hide()
        self.viewer_layout.addWidget(self.secondary_viewer_toolbar)
        self.prediction_viewer_toolbar = QToolBar('Model output')
        self.prediction_viewer_toolbar.setMovable(False)
        self.prediction_viewer_toolbar.hide()
        self.viewer_layout.addWidget(self.prediction_viewer_toolbar)
        self.content_label = QLabel('Source image · Screenshot pixels')
        self.content_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.content_label.setWordWrap(True)
        self.content_label.setContentsMargins(0, 2, 0, 2)
        self.legend_label = QLabel(); self.legend_label.setTextFormat(Qt.TextFormat.RichText)
        self.legend_label.setWordWrap(True)
        self.legend_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.prediction_retry = QPushButton('Retry')
        # macOS layout-item margins can affect the row even while Retry is hidden.
        self.prediction_retry.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        self.prediction_retry.hide()
        self.prediction_retry.clicked.connect(self._retry_dense_preview)
        content_status = QHBoxLayout()
        content_status.addWidget(self.content_label, 1)
        content_status.addWidget(self.prediction_retry)
        self.viewer_layout.addLayout(content_status)
        self.viewer_layout.addWidget(self.legend_label)
        self.viewer_layout.addWidget(self.canvas, 1)
        self.workspace.addWidget(self.viewer_container)
        self.setDockNestingEnabled(True)

    def _create_actions(self):
        # Commands are shared by menus, toolbar, and model controls.
        self.actions = {}
        for key, title, fn in [
            ('open_image', 'Open image…', self.open_image),
            ('open_folder', 'Open folder…', self.open_folder),
            ('capture_screen', 'Capture screen', lambda: self.capture(False)),
            ('capture_region', 'Capture new region…', lambda: self.capture(True)),
            ('save', 'Save screenshot…', self.save_image),
            ('yolo', 'Run detection', lambda: self.recognition_controller.run('yolo')),
            ('geometry', 'Run geometry', lambda: self.recognition_controller.run('geometry')),
            ('all', 'Run all', lambda: self.recognition_controller.run('all')),
            ('cells', 'Recognize cells', self.recognition_controller.run_cells),
            ('geometry_viewer', 'Geometry', None),
            ('numeric', 'Recognize numeric display', self.recognition_controller.run_numeric),
            ('analyze_board', 'Analyze board', self.solver_controller.run),
            ('play_next_step', 'Play next step', self.gameplay_controller.start),
            ('recapture_analyze', 'Recapture and analyze', self.gameplay_controller.start_refresh),
            ('overlay', 'Toggle desktop overlay', self.toggle_overlay),
            ('fit', 'Fit to window', self.canvas.fit),
            ('actual', 'Actual size', self.canvas.actual_size),
            ('mouse', 'Inspect mouse position', self.mouse_position),
            ('load_yolo', 'Load YOLO', lambda: self.lifecycle_controller.model_action('yolo', True)),
            ('unload_yolo', 'Unload YOLO', lambda: self.lifecycle_controller.model_action('yolo', False)),
            ('load_phase', 'Load PhaseGridUNet', lambda: self.lifecycle_controller.model_action('phase', True)),
            ('unload_phase', 'Unload PhaseGridUNet', lambda: self.lifecycle_controller.model_action('phase', False)),
            ('load_cell', 'Load cell model', lambda: self.lifecycle_controller.model_action('cell', True)),
            ('unload_cell', 'Unload cell model', lambda: self.lifecycle_controller.model_action('cell', False)),
            ('load_numeric', 'Load numeric model', lambda: self.lifecycle_controller.model_action('numeric', True)),
            ('unload_numeric', 'Unload numeric model', lambda: self.lifecycle_controller.model_action('numeric', False)),
            ('load_all_models', 'Load All Models', lambda: self.lifecycle_controller.load_all_models()),
            ('unload_all_models', 'Unload All Models', lambda: self.lifecycle_controller.unload_all_models()),
            ('profile_save', 'Save Profile', lambda: self.configuration_controller.save_profile()),
            ('profile_new', 'Save as New Profile…', lambda: self.configuration_controller.new_profile()),
            ('profile_rename', 'Rename Profile…', lambda: self.configuration_controller.rename_profile()),
            ('profile_revert', 'Revert to Saved Profile', lambda: self.configuration_controller.revert_profile()),
            ('profile_delete', 'Delete Profile…', lambda: self.configuration_controller.delete_profile()),
            ('preferences', 'Preferences…', self.preferences_controller.edit_preferences),
            ('configuration', 'Run Configuration…', self.show_configuration),
            ('quit', 'Quit', self.close),
            ('reset_layout', 'Reset layout', None),
            ('focus', 'Focus mode', None),
            ('show_overlays', 'Show overlays', None),
            ('exit_focus', 'Exit focus mode', None),
        ]:
            action = QAction(title, self)
            if sys.platform == 'darwin':
                action.setIconVisibleInMenu(False)
            if fn is not None:  # Overlay and layout actions are connected after their targets exist.
                action.triggered.connect(fn)
            self.actions[key] = action
        self.actions['focus'].setCheckable(True)
        self.actions['show_overlays'].setCheckable(True)
        self.actions['geometry_viewer'].setCheckable(True)

    def _build_welcome_page(self):
        welcome = QWidget(); welcome.setAutoFillBackground(True)
        welcome_palette = QPalette()
        welcome_palette.setColor(QPalette.ColorRole.Window, QColor('#272727'))
        welcome_palette.setColor(QPalette.ColorRole.WindowText, QColor('#eeeeee'))
        welcome.setPalette(welcome_palette)
        welcome_layout = QVBoxLayout(welcome); welcome_layout.setSpacing(14)
        welcome_layout.addStretch()
        heading = QLabel('Recognition Lab')
        heading_font = heading.font(); heading_font.setPointSize(heading_font.pointSize() + 5); heading_font.setBold(True)
        heading.setFont(heading_font); heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome_layout.addWidget(heading)
        message = QLabel('Open an image or capture a screen to begin inspection.')
        message.setAlignment(Qt.AlignmentFlag.AlignCenter); message.setWordWrap(True); welcome_layout.addWidget(message)
        welcome_buttons = QHBoxLayout(); welcome_buttons.addStretch()
        for key in ('open_image', 'open_folder', 'capture_screen'):
            button = QToolButton(); button.setDefaultAction(self.actions[key])
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly); welcome_buttons.addWidget(button)
        welcome_buttons.addStretch(); welcome_layout.addLayout(welcome_buttons); welcome_layout.addStretch()
        self.welcome_page = welcome
        self.workspace.addWidget(welcome); self.workspace.setCurrentWidget(welcome)

    def _build_explorer_dock(self):
        explorer = QWidget(); explorer_layout = QVBoxLayout(explorer)
        explorer_layout.setContentsMargins(4, 4, 4, 4)
        explorer_layout.setSpacing(8)
        images_heading = QLabel('Images')
        results_heading = QLabel('Recognition results')
        for heading in (images_heading, results_heading):
            font = heading.font(); font.setBold(True); heading.setFont(font)
        self.file_list = QListWidget(); self.file_list.currentRowChanged.connect(self.folder_selected)
        self.images_empty = QLabel('No folder open.'); self.images_empty.setWordWrap(True)
        self.open_folder_empty = QToolButton(); self.open_folder_empty.setDefaultAction(self.actions['open_folder'])
        self.open_folder_empty.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.result_tree = QTreeWidget()
        self.result_tree.setColumnCount(2); self.result_tree.setHeaderLabels(['Result', 'Summary'])
        self.result_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.result_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.result_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.result_tree_controller = ResultTreeController(
            self.result_tree, self.session.selection, self.inspect_recognition_selection, self.navigate_result,
            preserve_overview=lambda: (hasattr(self, 'visualization_state')
                and self.visualization_state.context == ('overview', self.session.generation)),
            selection_enabled=self._live_inspection_enabled)
        self.result_tree.itemClicked.connect(self._reinspect_recognition_item)
        self.results_empty = QLabel('No recognition results available.'); self.results_empty.setWordWrap(True)
        explorer_layout.addWidget(images_heading)
        explorer_layout.addWidget(self.images_empty)
        explorer_layout.addWidget(self.open_folder_empty, 0, Qt.AlignmentFlag.AlignLeft)
        explorer_layout.addWidget(self.file_list, 2)
        explorer_layout.addSpacing(8)
        explorer_layout.addWidget(results_heading)
        explorer_layout.addWidget(self.results_empty)
        explorer_layout.addWidget(self.result_tree, 1)
        explorer_layout.addStretch(1)
        self.explorer_layout = explorer_layout
        self.performance_panel = PerformancePanel()
        self.explorer_tabs = QTabWidget()
        self.recognition_explorer = explorer
        self.explorer_tabs.addTab(explorer, 'Recognition')
        self.explorer_tabs.addTab(self.performance_panel.explorer, 'Performance')
        self.history_panel = HistoryPanel(self.history_recorder.repository, settings=self.app_settings)
        self.history_panel.clear_requested.connect(self._confirm_clear_history)
        self.explorer_tabs.addTab(self.history_panel, 'History')
        self.explorer_dock = self.make_dock('Explorer', self.explorer_tabs, Qt.DockWidgetArea.LeftDockWidgetArea)

    def _build_inspection_dock(self):
        self.inspection_tabs = QTabWidget()
        self.inspector_panel = self._build_inspector_panel()
        self.layers_panel = self._build_layers_panel()
        self.solver_panel = self._build_solver_panel()
        self.inspection_tabs.addTab(self.inspector_panel, 'Inspector')
        self.inspection_tabs.addTab(self.layers_panel, 'Layers')
        self.inspection_tabs.addTab(self.solver_panel, 'Solver')
        self.inspection_dock = self.make_dock('Inspection', self.inspection_tabs, Qt.DockWidgetArea.RightDockWidgetArea)
        self.performance_panel.bind_navigation(
            self.inspect_performance_selection, self._live_inspection_enabled)

    def _live_inspection_enabled(self):
        history = getattr(self, 'history_viewer', None)
        return history is None or not history.active

    def _reinspect_recognition_item(self, item, column):
        if not self._live_inspection_enabled():
            self.history_viewer.inspect_selection(reveal=True)
        elif self._inspected_operation is not None:
            self.inspect_recognition_selection()

    def inspect_recognition_selection(self, *, page=None):
        self._inspected_operation = None
        if page is not None:
            self.refresh_inspector_tabs(restore=self._inspector_widgets[page])
        self.refresh_selection()

    def inspect_performance_selection(self, *, reveal=False):
        self._inspected_operation = self.performance_panel.selected_key
        self.refresh_inspector_tabs(restore=self.performance_panel.inspector if reveal else None)

    def select_inspector_page(self, mode):
        self.refresh_inspector_tabs(restore=self._inspector_widgets[mode])
        self.inspection_tabs.setCurrentWidget(self.inspector_panel)

    def _inspector_group(self):
        identity = self.result_tree_controller.current_identity()
        if (self.session.selection.selected is None and identity is not None
                and identity.kind in ('game', 'unassociated')):
            return identity
        return None

    def _analysis_target(self):
        history = getattr(self, 'history_viewer', None)
        historical = history is not None and history.active
        if historical:
            if not history.inspecting_recognition:
                return None
            snapshot = history.presentation
            identity = snapshot.selected
        else:
            selection = self.session.selection
            snapshot, identity = selection.snapshot, selection.selected
        if snapshot is None or identity is None or identity.kind != 'component':
            return None
        evidence = snapshot.resolve(identity)
        partition = evidence.analysis.partition if evidence is not None else None
        if not partition or type(identity.subindex) is not int or not 0 <= identity.subindex < len(partition):
            return None
        return snapshot, identity, evidence, historical

    def open_mathematical_analysis(self):
        target = self._analysis_target()
        if target is None:
            self.inspector_controller.analysis_button.hide()
            return
        from ..inspection.analysis_window import AnalysisWindow

        snapshot, identity, evidence, historical = target
        context = 'Live · retained analysis'
        if historical:
            history = self.history_viewer
            owner = history._workflow(history.record)
            role = history._result_role
            context = f'History · {owner.name} · {owner.id}'
            if role:
                context += f' · {role.title()}'
        detection = snapshot.detection_index(identity)
        labels = self.result_tree_controller.component_labels(identity)
        if labels:
            context += ' · ' + ' · '.join(labels)
        context += f' · Detection index {detection} (zero-based)'
        original = getattr(evidence.cell, 'original_detection_index', detection)
        if original != detection:
            context += f' · Original detection index {original} (zero-based)'
        if self.analysis_window is None:
            self.analysis_window = AnalysisWindow(self)
        self.analysis_window.set_label_appearance(self.label_appearance.currentData())
        self.analysis_window.open_component(evidence, identity.subindex, context, historical)

    def refresh_inspector_tabs(self, *, restore=None):
        self.inspector_controller.analysis_button.setVisible(self._analysis_target() is not None)
        selection = self.session.selection
        history = getattr(self, 'history_viewer', None)
        frame = self.session.frame
        acquisition = None
        if history is not None and history.active:
            key = ('history', history.record.id)
            available = {'history'}
            if self.performance_panel.historical and self.performance_panel.selected_key is not None:
                available.add('performance')
            preferred = 'history'
            if history.inspecting_recognition:
                available.add('properties')
                preferred = 'properties'
                cell = history.inspected_cell
                key = ('historical recognition', history.record.id, history.presentation.selected, cell)
                if cell is not None:
                    available.add('cell')
                    preferred = 'cell'
        elif (self._inspected_operation is not None
              and self.performance_panel.show_operation(self._inspected_operation)):
            key = ('performance', self._inspected_operation)
            preferred = 'performance'
            available = {preferred}
            if frame is not None:
                available.add('image')
        else:
            identity = selection.selected
            if selection.snapshot is None or selection.snapshot.node(identity) is None:
                identity = self._inspector_group()
            cell = selection.selected_cell
            # A retained detection or group can receive a fresh snapshot ID during a geometry update.
            role = (identity.kind, identity.index, identity.subindex) if identity is not None else None
            key = (selection.detection_identity if role is not None else None,
                   selection.selection_revision, role, cell)
            available = {'image'} if frame is not None or identity is None else set()
            preferred = 'image'
            if identity is not None:
                available.add('properties')
                preferred = 'properties'
                if selected_numeric_result(self.session, self.pipeline) is not None:
                    available.add('numeric_ctc')
                    if identity.kind == 'numeric':
                        preferred = 'numeric_ctc'
                if cell is not None:
                    available.add('cell')
                    preferred = 'cell'
            self._inspected_operation = None
            image = frame.image if frame is not None else None
            if identity is None:
                acquisition = self.live_performance.operation_for(image)
                inspection = (self.performance_panel.inspection_for(
                    acquisition, (), 'Acquisition of the current source image.', ('acquisition',))
                    if acquisition is not None else None)
                measurements = (inspection,) if inspection is not None else ()
                key = ('source image', self.session.generation, acquisition)
            else:
                measurements = recognition_performance(selection, identity, image, self.pipeline,
                                                       self.live_performance, self.performance_panel)
            self.performance_panel.inspector.set_context(key, measurements)
            if measurements:
                available.add('performance')

        tabs = self.inspector_pages
        tabs.tabBar().setEnabled(history is None or not history.active or len(available) > 1)
        current = tabs.currentWidget()
        widgets = {self._inspector_widgets[mode] for mode in available}
        same_recognition_object = (
            isinstance(key, tuple) and isinstance(self._inspector_context, tuple)
            and key[:-1] == self._inspector_context[:-1]
        )
        target = self._inspector_widgets[preferred]
        if restore in widgets:
            target = restore
        elif key == self._inspector_context and current in widgets:
            target = current
        elif (restore is None and key != self._inspector_context
              and (history is None or not history.active)
              and self._inspected_operation is None
              and (acquisition is not None or (selection.selected is not None and not same_recognition_object))):
            remembered = self._inspector_widgets.get(self._recognition_inspector_preference)
            if remembered in widgets:
                target = remembered
        self._inspector_context = key
        for widget in widgets:
            tabs.setTabVisible(tabs.indexOf(widget), True)
        tabs.setCurrentWidget(target)
        for mode, widget in self._inspector_widgets.items():
            if mode not in available:
                tabs.setTabVisible(tabs.indexOf(widget), False)

    def _show_inspection_panel(self, panel):
        self.workspace_controller.exit_focus()
        self.inspection_tabs.setCurrentWidget(panel)
        self.inspection_dock.show()
        self.inspection_dock.raise_()

    def _build_inspector_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        self.inspector_pages = QTabWidget()
        self.inspector_pages.setUsesScrollButtons(True)
        self._recognition_inspector_preference = None
        layout.addWidget(self.inspector_pages, 1)

        self._inspector_widgets = {}
        self.inspector_controller = InspectorController(
            self._inspector_widgets.__setitem__, self.session, self.pipeline, self.solver_controller)
        self.inspector_controller.current_group = self._inspector_group
        self.analysis_window = None
        self.inspector_controller.analysis_button.clicked.connect(self.open_mathematical_analysis)
        self.history_inspector = HistoryInspector(self.history_recorder.repository)
        self._inspector_widgets.update(performance=self.performance_panel.inspector, history=self.history_inspector)
        for mode, label in (
            ('properties', 'Properties'), ('numeric_ctc', 'Numeric CTC'), ('cell', 'Cell'),
            ('performance', 'Performance'), ('history', 'History'), ('image', 'Image'),
        ):
            self.inspector_pages.addTab(self._inspector_widgets[mode], label)
        self._inspected_operation = None
        self._inspector_context = None
        self.inspector_pages.tabBarClicked.connect(self._remember_recognition_inspector_tab)
        return panel

    def _remember_recognition_inspector_tab(self, index):
        if index < 0 or self._inspected_operation is not None or not self._live_inspection_enabled():
            return
        self._recognition_inspector_preference = next(
            (mode for mode, widget in self._inspector_widgets.items()
             if self.inspector_pages.widget(index) is widget),
            self._recognition_inspector_preference,
        )

    def _build_layers_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.layer_groups = {}
        forms = {}
        for title in ('Image', 'Detection', 'Geometry', 'Cell recognition', 'Solver', 'Constraint components',
                      'Recognition diagnostics', 'Annotation appearance', 'Vector appearance', 'Desktop overlay'):
            group = QGroupBox(title)
            form = QFormLayout(group)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            self.layer_groups[title] = group
            forms[title] = form
            layout.addWidget(group)
        self.show_overlays = QCheckBox('Show overlays')
        self.show_overlays.setChecked(True)
        forms['Image'].addRow(self.show_overlays)
        action = self.actions['show_overlays']
        action.setChecked(True)
        action.toggled.connect(self.show_overlays.setChecked)
        self.show_overlays.toggled.connect(action.setChecked)
        self.show_overlays.toggled.connect(self.canvas.set_overlays_visible)

        self.pixel_grid = QCheckBox('Show source pixel grid')
        self.pixel_grid.setToolTip(self.toolbar_pixel_grid.toolTip())
        self.pixel_grid.setChecked(self.app_settings.value('layers/pixel_grid', self.canvas.pixel_grid_visible, type=bool))
        self.canvas.set_pixel_grid_visible(self.pixel_grid.isChecked())
        self.toolbar_pixel_grid.setChecked(self.pixel_grid.isChecked())
        self.pixel_grid.toggled.connect(self.canvas.set_pixel_grid_visible)
        self.pixel_grid.toggled.connect(lambda value: self.app_settings.setValue('layers/pixel_grid', value))
        forms['Image'].addRow(self.pixel_grid)
        self.toolbar_pixel_grid.toggled.connect(self.pixel_grid.setChecked)
        self.pixel_grid.toggled.connect(self.toolbar_pixel_grid.setChecked)

        self.layer_widgets = {}
        for key, label, group in [
            ('detections', 'Bounding boxes', 'Detection'),
            ('detection_labels', 'Detection labels', 'Detection'),
            ('numeric', 'Numeric recognition', 'Detection'),
            ('boundaries', 'Grid boundaries', 'Geometry'),
            ('centers', 'Cell centers', 'Geometry'),
            ('crops', 'Initial observation region', 'Recognition diagnostics'),
            ('tiles', 'Observation layout', 'Recognition diagnostics'),
            ('initial_tiles', 'Initial tiles (blue)', 'Recognition diagnostics'),
            ('retry_tiles', 'Retry tiles (orange)', 'Recognition diagnostics'),
        ]:
            check = QCheckBox(label); check.setChecked(key in _DEFAULT_VISIBLE_LAYERS)
            check.toggled.connect(self.redraw)
            self.layer_widgets[key] = check
            forms[group].addRow(check)
        cell_form = forms['Cell recognition']
        self.cell_visible = QCheckBox('Show visualization')
        cell_form.addRow(self.cell_visible)
        self.cell_overlay = WheelSafeComboBox()
        self.cell_overlay.addItems([_DEFAULT_CELL_MODE, 'Confidence'])
        mode = self.app_settings.value('layers/cell_mode', _DEFAULT_CELL_MODE, type=str)
        self.cell_overlay.setCurrentText(mode if self.cell_overlay.findText(mode) >= 0 else _DEFAULT_CELL_MODE)
        cell_form.addRow('Mode', self.cell_overlay)
        self.cell_opacity = WheelSafeSpinBox(); self.cell_opacity.setRange(0, 100)
        try:
            cell_opacity = self.app_settings.value('layers/cell_opacity', _DEFAULT_CELL_OPACITY, type=int)
        except (TypeError, ValueError):
            cell_opacity = _DEFAULT_CELL_OPACITY
        self.cell_opacity.setValue(cell_opacity)
        self.cell_opacity.setSuffix('%')
        cell_form.addRow('Opacity', self.cell_opacity)
        self.cell_legend = _LayerLegend('Cell visualization off')
        cell_form.addRow('Legend', self.cell_legend)
        self.cell_overlay.currentTextChanged.connect(lambda value: self.app_settings.setValue('layers/cell_mode', value))
        self.cell_opacity.valueChanged.connect(lambda value: self.app_settings.setValue('layers/cell_opacity', value))
        self.cell_visible.toggled.connect(lambda: self.redraw(schedule_prediction=False))
        self.cell_overlay.currentIndexChanged.connect(self.redraw)
        self.cell_opacity.valueChanged.connect(self.redraw)

        solver_form = forms['Solver']
        self.solver_overlay = QCheckBox('Show visualization')
        self.solver_overlay.setChecked('solver' in _DEFAULT_VISIBLE_LAYERS)
        self.solver_overlay.toggled.connect(lambda: self.redraw(schedule_prediction=False))
        solver_form.addRow(self.solver_overlay)
        self.solver_probability_labels = QCheckBox('Show mine probability percentages')
        self.solver_probability_labels.toggled.connect(lambda: self.redraw(schedule_prediction=False))
        solver_form.addRow(self.solver_probability_labels)
        for attribute, label, key, default in (
            ('separate_unconstrained_colors', 'Separate unconstrained colors',
             'layers/separate_unconstrained_colors', True),
            ('unconstrained_probabilities', 'Unconstrained probabilities',
             'layers/unconstrained_probabilities', True),
            ('next_action_outlines', 'Next-action outlines',
             'layers/next_action_outlines', True),
        ):
            control = QCheckBox(label)
            control.setMinimumWidth(0)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            try:
                value = self.app_settings.value(key, default, type=bool)
            except (TypeError, ValueError):
                value = default
            control.setChecked(value)
            solver_form.addRow(control)
            setattr(self, attribute, control)
            control.toggled.connect(lambda checked, setting=key, fallback=default:
                                    self._save_sparse_layer_setting(setting, fallback, checked))
            control.toggled.connect(lambda: self.redraw(schedule_prediction=False))
        self.label_appearance = WheelSafeComboBox()
        self.label_appearance.setMinimumWidth(48)
        self.label_appearance.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for label, value in LABEL_APPEARANCE_LABELS:
            self.label_appearance.addItem(label, value)
        try:
            appearance = normalize_label_appearance(
                self.app_settings.value(_LABEL_APPEARANCE_KEY, DEFAULT_LABEL_APPEARANCE, type=str))
        except (TypeError, ValueError):
            appearance = DEFAULT_LABEL_APPEARANCE
        self.label_appearance.setCurrentIndex(max(0, self.label_appearance.findData(appearance)))
        solver_form.addRow('Label appearance', self.label_appearance)
        self.label_appearance.currentIndexChanged.connect(self.label_appearance_changed)
        self.shared_solver_controls = (
            self.separate_unconstrained_colors, self.unconstrained_probabilities,
            self.next_action_outlines, self.label_appearance,
        )
        self.solver_overlay_legend = _LayerLegend()
        solver_form.addRow('Legend', self.solver_overlay_legend)

        self.component_layers = ComponentLayers(self.layer_groups['Constraint components'],
                                                self.solver_overlay, self.app_settings,
                                                lambda: self.redraw(schedule_prediction=False))
        annotation_form = forms['Annotation appearance']
        self.annotation_opacity = WheelSafeSpinBox()
        self.annotation_overlap_opacity = WheelSafeSpinBox()
        for label, control, key, default in (
            ('Opacity', self.annotation_opacity, 'layers/annotation_opacity', _DEFAULT_ANNOTATION_OPACITY),
            ('Overlap opacity', self.annotation_overlap_opacity, 'layers/annotation_overlap_opacity', _DEFAULT_ANNOTATION_OVERLAP_OPACITY),
        ):
            control.setRange(0, 100)
            try:
                value = self.app_settings.value(key, default, type=int)
            except (TypeError, ValueError):
                value = default
            control.setValue(value)
            control.setSuffix('%')
            annotation_form.addRow(label, control)
            control.valueChanged.connect(lambda value, setting=key: self.app_settings.setValue(setting, value))
            control.valueChanged.connect(self.redraw_annotation_appearance)

        vector_form = forms['Vector appearance']
        self.stroke_mode = WheelSafeComboBox()
        self.stroke_mode.addItem('Screen space', 'screen')
        self.stroke_mode.addItem('Image space', 'image')
        mode = self.app_settings.value('layers/stroke_mode', _DEFAULT_VECTOR_STYLE.mode, type=str)
        self.stroke_mode.setCurrentIndex(max(0, self.stroke_mode.findData(mode)))
        vector_form.addRow('Stroke mode', self.stroke_mode)
        self.stroke_width = WheelSafeDoubleSpinBox()
        self.stroke_width.setRange(.5, 8)
        self.stroke_width.setSingleStep(.5)
        screen = self.stroke_mode.currentData() == 'screen'
        self.stroke_width.setSuffix(' physical px' if screen else ' source px')
        self.vector_opacity = WheelSafeSpinBox()
        self.vector_opacity.setRange(0, 100)
        self.vector_opacity.setSuffix('%')
        for label, control, key, default in (
            ('Stroke width', self.stroke_width, 'layers/stroke_width', _DEFAULT_VECTOR_STYLE.width if screen else 2.0),
            ('Opacity', self.vector_opacity, 'layers/vector_opacity', round(_DEFAULT_VECTOR_STYLE.opacity * 100)),
        ):
            try:
                value = self.app_settings.value(key, default, type=type(default))
            except (TypeError, ValueError):
                value = default
            control.setValue(value)
            vector_form.addRow(label, control)
            control.valueChanged.connect(lambda value, setting=key: self.app_settings.setValue(setting, value))
        self.stroke_mode.currentIndexChanged.connect(self.stroke_mode_changed)
        self.stroke_width.valueChanged.connect(self.redraw)
        self.vector_opacity.valueChanged.connect(self.redraw)

        overlay_form = forms['Desktop overlay']
        overlay_button = QToolButton(); overlay_button.setDefaultAction(self.actions['overlay'])
        overlay_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        overlay_form.addRow(overlay_button)
        self.overlay_layer_widgets = {}
        for key, label in [('detections', 'Overlay detections'), ('numeric', 'Overlay numeric recognition'),
                           ('crops', 'Overlay crop boundaries'), ('boundaries', 'Overlay grid boundaries')]:
            check = QCheckBox(label); check.setChecked(True); check.toggled.connect(self.redraw)
            self.overlay_layer_widgets[key] = check
            overlay_form.addRow(check)
        self.opacity = WheelSafeDoubleSpinBox()
        self.opacity.setRange(.1, 1); self.opacity.setSingleStep(.1); self.opacity.setValue(.8)
        self.opacity.valueChanged.connect(self.overlay.setWindowOpacity)
        overlay_form.addRow('Overlay opacity', self.opacity)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.RestoreDefaults)
        self.restore_layers_button = buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults)
        self.restore_layers_button.clicked.connect(self.restore_layer_defaults)
        layout.addWidget(buttons)
        layout.addStretch(1)
        scroll = self.scroll_panel(panel)
        widgets = {**self.layer_widgets, 'cell': self.cell_visible, 'solver': self.solver_overlay}
        self.visualization_state = VisualizationState(widgets)
        self.layer_default_checks = {
            **{check: key in _DEFAULT_VISIBLE_LAYERS for key, check in widgets.items()},
            self.solver_probability_labels: False,
            self.separate_unconstrained_colors: True,
            self.unconstrained_probabilities: True,
            self.next_action_outlines: True,
        }
        self.layer_default_settings = (
            ('pixel_grid', self.pixel_grid, self.pixel_grid.toggled, self.pixel_grid.isChecked,
             self.pixel_grid.setChecked, False),
            ('cell_mode', self.cell_overlay, self.cell_overlay.currentTextChanged, self.cell_overlay.currentText,
             self.cell_overlay.setCurrentText, _DEFAULT_CELL_MODE),
            ('stroke_mode', self.stroke_mode, self.stroke_mode.currentIndexChanged, self.stroke_mode.currentData,
             lambda mode: self.stroke_mode.setCurrentIndex(self.stroke_mode.findData(mode)), _DEFAULT_VECTOR_STYLE.mode),
            ('label_appearance', self.label_appearance, self.label_appearance.currentIndexChanged,
             self.label_appearance.currentData,
             lambda mode: self.label_appearance.setCurrentIndex(self.label_appearance.findData(mode)),
             DEFAULT_LABEL_APPEARANCE),
            *((key, control, control.valueChanged, control.value, control.setValue, default)
              for key, control, default in (
                  ('cell_opacity', self.cell_opacity, _DEFAULT_CELL_OPACITY),
                  ('component_opacity', self.component_layers.opacity, 35),
                  ('annotation_opacity', self.annotation_opacity, _DEFAULT_ANNOTATION_OPACITY),
                  ('annotation_overlap_opacity', self.annotation_overlap_opacity, _DEFAULT_ANNOTATION_OVERLAP_OPACITY),
                  ('stroke_width', self.stroke_width, _DEFAULT_VECTOR_STYLE.width),
                  ('vector_opacity', self.vector_opacity, round(_DEFAULT_VECTOR_STYLE.opacity * 100)),
              )),
        )
        for control in self.component_layers.controls.values():
            control.toggled.connect(self.update_restore_layers_button)
        self.show_overlays.toggled.connect(self.update_restore_layers_button)
        for check in self.layer_default_checks:
            check.toggled.connect(self.update_restore_layers_button)
        for _, _, changed, _, _, _ in self.layer_default_settings:
            changed.connect(self.update_restore_layers_button)
        self.update_restore_layers_button()
        outer = QWidget()
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(4, 4, 4, 4)
        outer_layout.addWidget(scroll)
        return outer

    def _build_configuration_dialog(self):
        self.configuration_dialog = ConfigurationDialog(self, self.actions, self.open_solver_settings)
        self.model_controls = ModelControls(self.configuration_dialog.forms['Recognition'],
                                            self.actions, PROJECT_ROOT, self.choose_path)
        form = self.configuration_dialog.forms['Capture']
        self.backend = WheelSafeComboBox(); self.backend.addItems(['MSS', 'Qt']); self.backend.currentTextChanged.connect(self.refresh_monitors)
        self.monitor = WheelSafeComboBox(); self.highres = QCheckBox('MSS high resolution on macOS'); self.highres.setChecked(True)
        self.hide_panel = QCheckBox('Hide lab during capture'); self.hide_panel.setChecked(True)
        form.addRow('Capture backend', self.backend); form.addRow('Monitor', self.monitor)
        form.addRow(self.highres)
        self.reuse_mss = QCheckBox('Reuse MSS instance')
        self.reuse_mss.setToolTip(
            'Keep an MSS instance available between screenshot acquisitions instead of creating '
            'and closing an instance for each acquisition.')
        self.reuse_mss.setChecked(self._reuse_mss)
        reuse_row = QHBoxLayout()
        reuse_row.addWidget(self.reuse_mss)
        self.apply_mss_reuse = QPushButton('Apply', autoDefault=False)
        self.apply_mss_reuse.setEnabled(False)
        reuse_row.addWidget(self.apply_mss_reuse)
        self.reuse_mss.toggled.connect(
            lambda checked: self.apply_mss_reuse.setEnabled(checked != self._reuse_mss))
        self.apply_mss_reuse.clicked.connect(self._confirm_mss_reuse)
        self.configuration_dialog.rejected.connect(lambda: self.reuse_mss.setChecked(self._reuse_mss))
        form.addRow(reuse_row)
        form.addRow(self.hide_panel)
        self.configuration_dialog.add_planned_settings()

    def _confirm_mss_reuse(self):
        if self.capture_in_progress or self.operations.active or self.gameplay_controller.active:
            return
        enabled = self.reuse_mss.isChecked()
        if enabled == self._reuse_mss:
            return
        self._reuse_mss = enabled
        self.app_settings.setValue('capture/reuse_mss', enabled)
        self.apply_mss_reuse.setEnabled(False)
        if enabled:
            self._initialize_mss()
        else:
            self.close_mss()

    def _initialize_mss(self):
        try:
            import mss
            self._mss_instance = mss.MSS()
        except Exception as exc:
            self.log_event('error', 'capture',
                           f'MSS reuse initialization failed. Using per-acquisition MSS: {exc}')

    def close_mss(self):
        instance, self._mss_instance = self._mss_instance, None
        if instance is not None:
            try:
                instance.close()
            except Exception as exc:
                self.log_event('error', 'capture', f'MSS reuse closure failed: {exc}')

    def _acquire_screen(self, backend, monitor, region, high_resolution):
        # Both capture continuations run on the window thread. Keep native
        # resources there too, including Windows' GetWindowDC/ReleaseDC pair.
        if QThread.currentThread() != self.thread():
            raise RuntimeError('Screen acquisition must run on the window thread')
        if backend != 'MSS' or self._mss_instance is None:
            return capture_frame(backend, monitor, region, high_resolution)
        try:
            return capture_frame(backend, monitor, region, high_resolution,
                                 mss_instance=self._mss_instance)
        except Exception:
            with trace_scope('MSS closure'):
                self.close_mss()
            self.log_event('error', 'capture',
                           'Persistent MSS acquisition failed. Future captures will use per-acquisition MSS.')
            raise

    def open_solver_settings(self):
        self._show_inspection_panel(self.solver_panel)
        self.solver_dashboard.settings_toggle.setChecked(True)

    def show_configuration(self):
        if self.operations.active or self.capture_in_progress:
            return
        if self.model_indicator()[0] is not None:
            self.configuration_dialog.categories.setCurrentRow(1)
        self.configuration_dialog.show()
        self.configuration_dialog.raise_()
        self.configuration_dialog.activateWindow()

    def _build_solver_panel(self):
        self.solver_dashboard = SolverDashboard(self.actions, self.solver_controller)
        self.solver_dashboard.layout().setContentsMargins(4, 4, 4, 4)
        self.solver_dashboard.auto_flag.toggled.connect(self.update_action_states)
        self.solver_mode = self.solver_dashboard.mode
        self.solver_global_mines = self.solver_dashboard.use_global_mine_count
        key = 'solver/use_global_mine_count'
        with QSignalBlocker(self.solver_global_mines):
            self.solver_global_mines.setChecked(self.app_settings.value(key, True, type=bool))
        self.solver_global_mines.toggled.connect(lambda value: self.app_settings.setValue(key, value))
        self.solver_budget = self.solver_dashboard.budget
        return self.scroll_panel(self.solver_dashboard)

    def solver_settings(self):
        return SolverSettings(self.solver_mode.currentData(),
                              self.solver_global_mines.isChecked(),
                              self.solver_budget.value())

    def _build_diagnostics_dock(self):
        self.diagnostics_panel = DiagnosticsPanel(self.session_log)
        self.performance_panel.bind_timeline(self.diagnostics_panel.timeline)
        self.diagnostics_panel.overlay_changed.connect(self.redraw)
        self.diagnostics_dock = self.make_dock('Diagnostics', self.diagnostics_panel, Qt.DockWidgetArea.BottomDockWidgetArea)

    def _build_menus(self):
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu('File')
        for key in ('open_image', 'open_folder', 'capture_screen', 'capture_region', 'save'): file_menu.addAction(self.actions[key])
        file_menu.addSeparator(); file_menu.addAction(self.actions['preferences']); file_menu.addAction(self.actions['quit'])
        view_menu = menu_bar.addMenu('View')
        for key in ('fit', 'actual', 'show_overlays', 'overlay', 'focus', 'reset_layout'): view_menu.addAction(self.actions[key])
        view_menu.addSeparator()
        for dock in (self.explorer_dock, self.inspection_dock, self.diagnostics_dock):
            view_menu.addAction(dock.toggleViewAction())
        view_menu.addSeparator()
        for key, panel in (('show_inspector', self.inspector_panel), ('show_layers', self.layers_panel),
                           ('show_solver', self.solver_panel)):
            action = view_menu.addAction(self.inspection_tabs.tabText(self.inspection_tabs.indexOf(panel)))
            action.triggered.connect(lambda checked, panel=panel: self._show_inspection_panel(panel))
            self.actions[key] = action
        recognition_menu = menu_bar.addMenu('Recognition')
        for key in ('yolo', 'geometry', 'all', 'cells', 'numeric', 'analyze_board'):
            recognition_menu.addAction(self.actions[key])
        models_menu = menu_bar.addMenu('Models')
        models_menu.addAction(self.actions['configuration']); models_menu.addSeparator()
        models_menu.addAction(self.actions['load_all_models']); models_menu.addAction(self.actions['unload_all_models']); models_menu.addSeparator()
        for key in ('load_yolo', 'unload_yolo', 'load_phase', 'unload_phase', 'load_cell', 'unload_cell', 'load_numeric', 'unload_numeric'): models_menu.addAction(self.actions[key])
        tools_menu = menu_bar.addMenu('Tools'); tools_menu.addAction(self.actions['mouse'])

    def _build_main_toolbar(self):
        self.bar = QToolBar('Main', self); self.bar.setObjectName('mainToolbar'); self.addToolBar(self.bar)
        self.bar.setIconSize(QSize(18, 18))
        for key, label in [('open_image', 'Open image'), ('open_folder', 'Open folder'),
                           ('capture_screen', 'Capture screen'), ('capture_region', 'Capture region'),
                           ('yolo', 'Detect'), ('geometry', 'Geometry'), ('all', 'Run all'),
                           ('fit', 'Fit'), ('focus', 'Focus'),
                           ('configuration', 'Run Configuration'), ('preferences', 'Preferences')]:
            self.actions[key].setIconText(label)
        for group in (('open_image', 'open_folder', 'capture_screen', 'capture_region'),
                      ('yolo', 'geometry', 'all', 'numeric'), ('configuration', 'preferences')):
            if self.bar.actions(): self.bar.addSeparator()
            for key in group:
                self.bar.addAction(self.actions[key])
        self.configuration_button = self.bar.widgetForAction(self.actions['configuration'])
        self.model_status_chip = QWidget(self.configuration_button)
        self.model_status_chip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.model_status_chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        chip_layout = QHBoxLayout(self.model_status_chip)
        chip_layout.setContentsMargins(5, 1, 5, 1)
        chip_layout.setSpacing(3)
        self.model_status_icon = QLabel(self.model_status_chip)
        self.model_status_text = QLabel(self.model_status_chip)
        chip_layout.addWidget(self.model_status_icon)
        chip_layout.addWidget(self.model_status_text)
        layout = QHBoxLayout(self.configuration_button)
        layout.setContentsMargins(0, 0, 3, 0)
        layout.addStretch()
        layout.addWidget(self.model_status_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        self.bar.iconSizeChanged.connect(lambda _: self.update_model_indicator())
        self.bar.toolButtonStyleChanged.connect(lambda _: self.update_model_indicator())

    def _build_status_bar(self):
        self.image_status = QLabel('Image: —'); self.zoom_status = QLabel('Zoom: —')
        self.cursor_status = QLabel('Cursor: —'); self.device_status = QLabel('Device setting: auto')
        for label in (self.image_status, self.zoom_status, self.cursor_status, self.device_status): self.statusBar().addPermanentWidget(label)
        self.canvas.magnification_changed.connect(self.update_zoom_status)
        self.viewer_content = ViewerContent(
            self.session, self.canvas, self.content_label, self.legend_label,
            self.image_status, self.cursor_status)
        self.canvas.cursor_changed.connect(lambda value: self.history_viewer.cursor(value))
        self.canvas.cursor_left.connect(self.viewer_content.clear_cursor_status)
        self.model_controls.device.currentTextChanged.connect(lambda value: self.device_status.setText(f'Device setting: {value}'))
        self.statusBar().showMessage('Ready')

    def _restore_session(self):
        self.configuration_controller = ModelConfigurationController(
            self.model_controls, self.app_settings, PROJECT_ROOT, self.actions, self,
            lambda: not self.operations.active and not self.capture_in_progress,
            lambda key: self.lifecycle_controller.checkpoint_changed(key),
            lambda *args: self.lifecycle_controller.device_changed(*args),
            lambda *_: self.lifecycle_controller.update_loaded(), self.statusBar().showMessage)
        self.lifecycle_controller = ModelLifecycleController(
            self.model_controls, self.configuration_controller, self.pipeline, PROJECT_ROOT, self.actions,
            self.settings, self.preferences_controller.warm_up_models, self.operations,
            lambda: self.capture_in_progress, self.recognition_controller.model_changed,
            self.recognition_controller.invalidate_model_results, self.recognition_controller.models_unloaded,
            self.log_event, self.update_action_states)
        self.refresh_monitors()
        self.preferences_controller.apply_preferences()
        self.workspace_controller.restore_workspace()
        self.configuration_controller.restore()
        self._restore_saved_run_all()

    def _save_accepted_run(self, frame, result, cells, numerics, numeric_status):
        if self.preferences_controller.preserve_run_all_enabled():
            try:
                save_run_all(self._saved_run_all, frame, result, cells, numerics, numeric_status)
            except Exception as exc:
                self.log_event('error', 'workspace', f'Could not save Run All result: {exc}', None)

    def _run_all_persistence_changed(self, enabled):
        if not enabled:
            try:
                self._saved_run_all.unlink(missing_ok=True)
            except OSError as exc:
                self.log_event('error', 'workspace', f'Could not remove saved Run All result: {exc}', None)

    def _restore_saved_run_all(self):
        if not self.preferences_controller.preserve_run_all_enabled():
            return
        try:
            saved = load_run_all(self._saved_run_all, rebind_frame=rebind_restored_capture)
            if saved is not None:
                frame, result, cells, numerics, numeric_status = saved
                self.set_frame(frame)
                self.session.selection.restore(result, cells, numerics, numeric_status)
                self.refresh_snapshot()
                self.history_recorder.defer_restored_input()
        except Exception as exc:
            if self.session.frame is not None:
                self.set_frame(None)
            self.log_event('error', 'workspace', f'Could not restore Run All result: {exc}', None)

    def _connect_configuration_signals(self):
        self.configuration_controller.connect_signals()
        self.model_controls.film_surface_context.toggled.connect(self.film_surface_context_changed)

    def film_surface_context_changed(self, enabled):
        self.pipeline.film_surface_context_enabled = enabled
        self.recognition_controller.invalidate_cells()
        self.solver_controller.settings_changed()
        self.update_action_states()

    def _refresh_initial_ui(self):
        self.update_empty_states()
        self.lifecycle_controller.update_loaded()
        self.inspector_controller.refresh_properties()
        self.refresh_inspector_tabs()
        self.redraw()
        QApplication.instance().paletteChanged.connect(self.update_action_icons)
        QApplication.instance().installEventFilter(self)

    def make_dock(self, title, widget, area):
        dock = QDockWidget(title, self); dock.setObjectName(title.lower() + 'Dock')
        content = QWidget(dock)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(0)
        return_button = QToolButton(content)
        return_button.setObjectName('returnToDockButton')
        return_button.setText('Return to dock')
        return_button.setToolTip('Return to dock')
        return_button.clicked.connect(lambda: dock.setFloating(False))
        return_button.setVisible(dock.isFloating())
        dock.topLevelChanged.connect(return_button.setVisible)
        layout.addWidget(return_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(widget, 1)
        dock.setWidget(content)
        self.addDockWidget(area, dock)
        return dock

    def log_event(self, severity, operation, message, job=None):
        self.session_log.add(severity, operation, message, job)
        if hasattr(self, 'diagnostics_panel'):
            self.diagnostics_panel.refresh_log()

    def scroll_panel(self, panel):
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        return scroll

    def update_zoom_status(self, magnification):
        self.zoom_status.setText(f'Zoom: {format_percent(magnification)}')

    def setup_viewer_toolbar(self):
        bar = self.viewer_toolbar
        bar.setIconSize(QSize(16, 16))
        self.zoom_out = QAction('Zoom out', self)
        set_control_description(self.zoom_out, 'Zoom out at viewport center')
        self.zoom_out.triggered.connect(lambda: self.canvas.zoom_by(1 / WHEEL_STEP_FACTOR))
        bar.addAction(self.zoom_out)
        self.zoom_selector = ZoomSelector(self.canvas)
        self.zoom_selector.setStatusTip(self.zoom_selector.toolTip())
        bar.addWidget(self.zoom_selector)
        self.zoom_in = QAction('Zoom in', self)
        set_control_description(self.zoom_in, 'Zoom in at viewport center')
        self.zoom_in.triggered.connect(lambda: self.canvas.zoom_by(WHEEL_STEP_FACTOR))
        bar.addAction(self.zoom_in)
        for key in ('fit', 'actual'):
            action = self.actions[key]
            bar.addAction(action)
            style_text_button(bar.widgetForAction(action))
        bar.addSeparator()
        self.toolbar_pixel_grid = QAction('Show source pixel grid', self)
        self.toolbar_pixel_grid.setCheckable(True)
        set_control_description(self.toolbar_pixel_grid, 'Show source pixel grid at 800% magnification or greater')
        self.minimap_toggle = QAction('Show minimap', self)
        self.minimap_toggle.setCheckable(True); self.minimap_toggle.setChecked(True)
        set_control_description(self.minimap_toggle, 'Show minimap when the image is not fully visible')
        self.minimap_toggle.toggled.connect(self.canvas.set_minimap_enabled)
        bar.addAction(self.toolbar_pixel_grid)
        bar.addAction(self.minimap_toggle)
        bar.addAction(self.actions['focus'])
        bar.addSeparator()
        action = self.actions['geometry_viewer']
        bar.addAction(action)
        button = bar.widgetForAction(action)
        style_text_button(button)
        button.ensurePolished()
        button.setAutoRaise(False)

        self.setup_secondary_viewer_toolbar()

    def setup_secondary_viewer_toolbar(self):
        bar = self.secondary_viewer_toolbar
        bar.setIconSize(self.viewer_toolbar.iconSize())
        self.geometry_evidence = QActionGroup(bar)
        self.geometry_evidence_actions = {}
        for mode, description in (
            ('Source image', 'Show the source screenshot'),
            ('Model input', 'Show the selected observation’s model input'),
            ('Known mask', 'Show which model input pixels contain source evidence'),
            ('Model output', 'Show the selected observation’s geometry predictions'),
        ):
            action = QAction(mode, self.geometry_evidence, checkable=True)
            set_control_description(action, description)
            action.setData(mode)
            self.geometry_evidence.addAction(action)
            self.geometry_evidence_actions[mode] = action
            bar.addAction(action)
            style_text_button(bar.widgetForAction(action))
        self._preferred_geometry_evidence = 'Source image'
        self.geometry_evidence_actions[self._preferred_geometry_evidence].setChecked(True)
        self.geometry_evidence.triggered.connect(self._geometry_evidence_selected)

        self.geometry_presentation_separator = bar.addSeparator()
        self.geometry_presentation = QActionGroup(bar)
        self.geometry_presentation_actions = {}
        for label, description in (
            ('Isolated', 'Show the evidence on its own'),
            ('In context', 'Show the evidence in its screenshot location'),
        ):
            action = QAction(label, self.geometry_presentation, checkable=True)
            set_control_description(action, description)
            self.geometry_presentation.addAction(action)
            self.geometry_presentation_actions[label] = action
            bar.addAction(action)
            style_text_button(bar.widgetForAction(action))
        presentation = self.app_settings.value(_EVIDENCE_PRESENTATION_KEY, 'In context', type=str)
        self.geometry_presentation_actions.get(
            presentation, self.geometry_presentation_actions['In context']).setChecked(True)
        self.geometry_presentation.triggered.connect(self._geometry_presentation_selected)
        self.evidence_opacity_separator = bar.addSeparator()
        self.dim_background = QAction('Dim background', bar, checkable=True)
        set_control_description(self.dim_background, 'Darken the screenshot outside contextual evidence')
        self.dim_background.setChecked(self.app_settings.value(_DIM_BACKGROUND_KEY, False, type=bool))
        self.dim_background.triggered.connect(self._dim_background_changed)
        bar.addAction(self.dim_background)
        style_text_button(bar.widgetForAction(self.dim_background))
        self._opacity_preferences = {}
        for presentation, (key, default) in _OPACITY_PREFERENCES.items():
            try:
                opacity = self.app_settings.value(key, default, type=int)
            except (TypeError, ValueError):
                opacity = default
            self._opacity_preferences[presentation] = max(0, min(100, opacity))
        self.evidence_opacity = EvidenceOpacityAction(bar, self._active_opacity('Source image'))
        self.evidence_opacity.valueChanged.connect(self._evidence_opacity_changed)
        bar.addAction(self.evidence_opacity)
        self.setup_prediction_viewer_toolbar()

        self._syncing_viewer_tool = False
        self._geometry_selection = (None, 0)
        self._geometry_detection = None
        action = self.actions['geometry_viewer']
        action.toggled.connect(self.viewer_tool_toggled)
        action.enabledChanged.connect(self.update_secondary_viewer_toolbar)
        self.update_secondary_viewer_toolbar()

    def setup_prediction_viewer_toolbar(self):
        bar = self.prediction_viewer_toolbar
        bar.setIconSize(self.viewer_toolbar.iconSize())
        self.prediction_views = QActionGroup(bar)
        self.prediction_view_actions = {}
        for index, (label, mode) in enumerate(zip(('Overview', *CHANNEL_NAMES), (OVERVIEW_MODE, *CHANNEL_MODES))):
            if index == 1:
                bar.addSeparator()
            action = QAction(label, self.prediction_views, checkable=True)
            action.setData(mode)
            set_control_description(action, f'Show the {label.lower()} prediction view')
            self.prediction_view_actions[mode] = action
            bar.addAction(action)
            style_text_button(bar.widgetForAction(action))
        self.prediction_view_actions[OVERVIEW_MODE].setChecked(True)
        self.prediction_views.triggered.connect(self.redraw)

    def viewer_tool_toggled(self):
        if self._syncing_viewer_tool:
            return
        self.update_secondary_viewer_toolbar()
        self.redraw()
        self.update_action_states()

    def set_viewer_tool_checked(self, action, checked):
        # Keep QAction.changed available to native buttons during programmatic changes.
        self._syncing_viewer_tool = True
        try:
            action.setChecked(checked)
        finally:
            self._syncing_viewer_tool = False

    def _geometry_evidence_selected(self, action):
        if self._live_inspection_enabled():
            self._preferred_geometry_evidence = action.data()
        self.redraw()

    def geometry_viewer_active(self):
        if not self._live_inspection_enabled():
            return False
        action = self.actions['geometry_viewer']
        return action.isChecked() and action.isEnabled()

    def update_geometry_viewer(self):
        if not self._live_inspection_enabled():
            return
        selection = self.session.selection
        identity = selection.selected
        selection_key = (identity, selection.selection_revision)
        previous = self._geometry_selection[0]
        detection = selection.detection()
        # Gameplay recapture remaps the selected grid into a new snapshot.
        carried_selection = (identity is not None and previous is not None
                             and identity.kind == previous.kind == 'geometry'
                             and identity.snapshot is not previous.snapshot
                             and selection.snapshot.result.carried_geometry
                             and detection is not None and detection is self._geometry_detection)
        changed = selection_key != self._geometry_selection and not carried_selection
        self._geometry_selection = selection_key
        self._geometry_detection = detection
        relevant = identity is not None and identity.kind in (
            'geometry', 'preliminary', 'trial', 'plan', 'observations', 'observation', 'lattice', 'validation')
        action = self.actions['geometry_viewer']
        action.setEnabled(relevant)
        activate = relevant and changed
        if (activate or not relevant) and action.isChecked() != activate:
            self.set_viewer_tool_checked(action, activate)

        prepared = relevant and selection.snapshot.prepared(identity) is not None
        self.geometry_evidence_actions['Model input'].setEnabled(prepared)
        self.geometry_evidence_actions['Known mask'].setEnabled(prepared)
        self.geometry_evidence_actions['Model output'].setEnabled(
            relevant and unavailable_reason(selection, self.pipeline) is None)
        effective = self.geometry_evidence_actions[self._preferred_geometry_evidence]
        if not effective.isEnabled():
            effective = self.geometry_evidence_actions['Source image']
        effective.setChecked(True)
        self.update_secondary_viewer_toolbar()

    def active_content_mode(self):
        if not self.geometry_viewer_active():
            return 'Source image'
        mode = self.geometry_evidence.checkedAction().data()
        if mode == 'Model output':
            return self.prediction_views.checkedAction().data()
        return mode

    def update_secondary_viewer_toolbar(self):
        live = self._live_inspection_enabled()
        geometry = self.geometry_viewer_active()
        for action in self.geometry_evidence_actions.values():
            action.setVisible(geometry)
        output = geometry and self.geometry_evidence.checkedAction().data() == 'Model output'
        self.geometry_presentation_separator.setVisible(geometry)
        for action in self.geometry_presentation_actions.values():
            action.setVisible(geometry)
        self.evidence_opacity_separator.setVisible(geometry)
        self.evidence_opacity.setVisible(geometry)
        self.dim_background.setVisible(geometry)
        self.prediction_retry.setEnabled(live and not self.operations.active and not self.capture_in_progress)
        if not output or not live:
            self.prediction_retry.hide()
            self._dense_preview_timer.stop()
        self.secondary_viewer_toolbar.setVisible(geometry)
        self.prediction_viewer_toolbar.setVisible(output)

    def setup_shortcuts(self):
        for key, shortcut in [('open_image', QKeySequence.StandardKey.Open),
                              ('save', QKeySequence.StandardKey.Save),
                              ('preferences', QKeySequence.StandardKey.Preferences),
                              ('quit', QKeySequence.StandardKey.Quit)]:
            self.actions[key].setShortcuts(shortcut)
        self.actions['open_folder'].setShortcut(QKeySequence('Ctrl+Shift+O'))
        self.actions['focus'].setShortcut(QKeySequence('Ctrl+Shift+F'))
        for key, shortcut in [('fit', 'F'), ('actual', '1'), ('show_overlays', 'G'), ('exit_focus', 'Escape')]:
            action = self.actions[key]
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            self.canvas.addAction(action)

    def update_action_icons(self, *args):
        names = {'open_image': 'folder-open', 'open_folder': 'folder', 'capture_screen': 'monitor',
                 'capture_region': 'scan-line', 'yolo': 'scan', 'geometry': 'grid-3x3',
                 'all': 'play', 'fit': 'maximize', 'actual': 'scaling',
                 'focus': 'panels-top-left', 'configuration': 'settings-2', 'preferences': 'settings', 'save': 'save'}
        palette = QApplication.palette()
        self.history_panel.update_order_icon()
        self.minimap_toggle.setIcon(icon('map', palette))
        self.zoom_out.setIcon(icon('zoom-out', palette))
        self.zoom_in.setIcon(icon('zoom-in', palette))
        self.toolbar_pixel_grid.setIcon(icon('grid-3x3', palette))
        for key, name in names.items():
            self.actions[key].setIcon(icon(name, palette))
        self.update_action_states()

    def model_indicator(self):
        """Derive attention from the current configuration and lifecycle state."""
        controller = self.lifecycle_controller
        configured = [key for key in MODEL_KEYS if self.configuration_controller.configured_path(key) is not None]
        if not configured:
            return '#d38a00', 'No models configured', 'Models not configured'
        operation = self.operations.operation
        label = operation.label if operation else ''
        loading = set(configured) if label == 'load all models' else {
            key for key in configured if label in (f'{key} model load', f'{key} model replacement')
        }
        labels = {'yolo': 'detection', 'phase': 'geometry', 'cell': 'cell recognition', 'numeric': 'numeric recognition'}
        failed = [labels[key] for key in configured if key not in loading and key in controller.failures]
        if failed:
            return '#dc3545', 'Loading failed: ' + ', '.join(failed), 'Model loading failed'
        warm_failed = [labels[key] for key in configured if key not in loading
                       and controller.preparation_failure(key) is not None]
        if warm_failed:
            return '#d38a00', 'Warm-up failed: ' + ', '.join(warm_failed), 'Model warm-up failed'
        if loading:
            return None, 'Models loading', ''
        loaded = sum(getattr(self.pipeline, key) is not None
                     and getattr(self.pipeline, key + '_path') == self.configuration_controller.configured_path(key)
                     and (key not in ('cell', 'numeric') or getattr(self.pipeline, key + '_requested_device', None) == self.model_controls.device.currentText())
                     for key in configured)
        if loaded == len(configured):
            from ..models.preparation import preparation_key, still_on_device
            try:
                prepared = all(self.pipeline.preparation.signature(key) is not None
                               and self.pipeline.preparation.signature(key) == preparation_key(self.pipeline, key, self.settings())
                               and still_on_device(self.pipeline, key, self.settings()) for key in configured)
            except Exception:
                prepared = False
            return None, 'Configured models ready' if prepared else 'Configured models loaded', ''
        if loaded:
            return None, f'{loaded}/{len(configured)} configured models loaded', ''
        return None, 'Configured models not loaded', ''

    def update_model_indicator(self):
        badge, status, chip_text = self.model_indicator()
        action = self.actions['configuration']
        self.model_status_chip.setVisible(badge is not None)
        self.configuration_button.setAccessibleDescription(status)
        if badge:
            name = 'circle-alert' if badge == '#dc3545' else 'triangle-alert'
            font = QFont(self.configuration_button.font())
            if font.pixelSize() > 0:
                font.setPixelSize(max(1, round(font.pixelSize() * 0.9)))
            elif font.pointSizeF() > 0:
                font.setPointSizeF(font.pointSizeF() * 0.9)
            font.setWeight(QFont.Weight.Normal)
            self.model_status_text.setFont(font)
            self.model_status_text.setText(chip_text)
            dark = QApplication.palette().color(QPalette.ColorRole.Window).lightness() < 128
            background, foreground = (('#49252B', '#FF9AA5') if dark else ('#FCE8E8', '#B42332')) if badge == '#dc3545' else (('#45391C', '#FFD666') if dark else ('#FFF3CD', '#795500'))
            icon_palette = QPalette(QApplication.palette())
            icon_palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.ButtonText, QColor(foreground))
            icon_size = self.configuration_button.iconSize()
            chip_icon_size = QSize(max(1, round(icon_size.width() * 0.75)), max(1, round(icon_size.height() * 0.75)))
            self.model_status_icon.setPixmap(icon(name, icon_palette).pixmap(chip_icon_size))
            color = QColor(background)
            self.model_status_chip.setStyleSheet(
                f'background: rgba({color.red()}, {color.green()}, {color.blue()}, 179); border-radius: 4px;')
            self.model_status_text.setStyleSheet(f'color: {foreground}; background: transparent;')
            self.model_status_icon.setStyleSheet('background: transparent;')
            width = self.model_status_chip.sizeHint().width()
            self.configuration_button.setStyleSheet(f'QToolButton {{ padding-right: {width}px; }}')
        else:
            self.configuration_button.setStyleSheet('')
        tip = 'Run Configuration — Change execution settings. ' + status
        action.setToolTip(tip)
        action.setStatusTip(tip)

    def update_command_tips(self, prerequisites=None):
        from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
        bypass = (getattr(getattr(self.pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
                  and not self.pipeline.film_surface_context_enabled)
        descriptions = {'open_image': 'Open an image file', 'open_folder': 'Browse images in a folder',
                        'capture_screen': 'Capture a new screen and clear recognition', 'capture_region': 'Capture a new region and clear recognition',
                        'yolo': 'Run grid detection', 'geometry': 'Run geometry on detected grids',
                        'all': 'Run detection and geometry; recognize the first accepted grid when a cell model is loaded',
                        'cells': 'Recognize the entire grid',
                        'geometry_viewer': 'Inspect geometry evidence for the selected result',
                        'numeric': 'Recognize the selected numeric display',
                        'analyze_board': 'Analyze the selected grid using its cell predictions',
                        'fit': 'Fit the image to the workspace',
                        'actual': 'View the image at actual size', 'focus': 'Show or hide the workspace panels',
                        'configuration': 'Change execution settings in Run Configuration',
                        'preferences': 'Change application-wide preferences', 'save': 'Save the original image'}
        if bypass:
            descriptions['cells'] = 'Recognize the entire grid with FiLM surface board context bypassed'
        for key, description in descriptions.items():
            missing = prerequisites.get(key, []) if prerequisites else []
            tip = description + ('. Requires: ' + ', '.join(missing) if missing else '')
            action = self.actions[key]
            shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            action.setToolTip(tip + (f' ({shortcut})' if shortcut else ''))
            action.setStatusTip(tip)

    def eventFilter(self, watched, event):
        if watched is getattr(self, 'configuration_button', None) and event.type() == QEvent.Type.FontChange:
            QTimer.singleShot(0, self.update_model_indicator)
        if (event.type() == QEvent.Type.ToolTip and not self.preferences_controller.tooltips_enabled()
                and isinstance(watched, (QToolButton, QPushButton)) and self.isAncestorOf(watched)):
            return True
        return super().eventFilter(watched, event)

    def update_empty_states(self):
        self.images_empty.setText('No supported images in this folder.' if self.folder_open else 'No folder open.')
        self.images_empty.setVisible(not self.folder_files)
        self.open_folder_empty.setVisible(not self.folder_files)
        self.file_list.setVisible(bool(self.folder_files))
        if not self._live_inspection_enabled():
            self.results_empty.setText('No recorded recognition results for this observation.')
        else:
            self.results_empty.setText('No detections or geometry results.' if self.session.result is not None
                                       else 'No recognition results available.')
        has_results = self.result_tree.topLevelItemCount() > 0
        self.results_empty.setVisible(not has_results)
        self.result_tree.setVisible(has_results)
        self.explorer_layout.setStretch(self.explorer_layout.count() - 1,
                                        0 if self.folder_files or has_results else 1)

    def update_action_states(self):
        busy = self.operations.active
        capturing = self.capture_in_progress
        from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
        film = getattr(getattr(self.pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
        self.model_controls.film_surface_context.setEnabled(film and not busy and not capturing)
        image = self.session.frame is not None
        result = self.session.result is not None
        mapped = image and self.session.frame.mapping is not None
        for key in ('open_image', 'open_folder', 'capture_screen', 'capture_region'):
            self.actions[key].setEnabled(not capturing)
        self.actions['save'].setEnabled(image and not capturing)
        idle = not busy and not capturing
        self.configuration_dialog.setEnabled(idle)
        self.actions['configuration'].setEnabled(idle)
        settings = self.settings()
        previous_mode = self.active_content_mode()
        self.update_geometry_viewer()
        if self.active_content_mode() != previous_mode:
            self.redraw()
        prerequisites = self.recognition_controller.action_prerequisites(settings, idle)
        for key, missing in prerequisites.items():
            self.actions[key].setEnabled(not missing)
        prerequisites['analyze_board'] = self.solver_controller.prerequisites()
        self.actions['analyze_board'].setEnabled(not prerequisites['analyze_board'])
        self.update_command_tips(prerequisites)
        self.update_model_indicator()
        errors, plan = gameplay_readiness(self.session, self.solver_controller, self.pipeline, busy=not idle,
                                          auto_flag=self.solver_dashboard.auto_flag.isChecked())
        if not errors:
            try:
                self.verified_primary_mapping()
            except Exception as exc:
                errors.append(str(exc))
        historical = hasattr(self, 'history_viewer') and self.history_viewer.active
        if not historical:
            self.solver_dashboard.update_summary(self.session.selection.grid(), self.solver_controller.current_result,
                                                 self.solver_controller.status, errors, plan)
        refresh_errors = self.gameplay_controller.refresh_prerequisites()
        self.actions['recapture_analyze'].setEnabled(not refresh_errors)
        self.actions['recapture_analyze'].setToolTip('Requires: ' + ', '.join(refresh_errors) if refresh_errors else 'Recapture and analyze the selected grid')
        self.actions['play_next_step'].setEnabled(not errors)
        self.actions['play_next_step'].setToolTip(plan_description(plan) +
                                                   ('. Requires: ' + ', '.join(errors) if errors else ''))
        self.update_settings_status(settings)
        self.actions['overlay'].setEnabled(not capturing and ((result and mapped) or self.overlay.isVisible()))
        self.file_list.setEnabled(not capturing)
        for key in ('fit', 'actual'): self.actions[key].setEnabled(image)
        for widget in (self.zoom_out, self.zoom_in, self.zoom_selector): widget.setEnabled(image)
        self.lifecycle_controller.update_action_availability(idle)
        self.actions['exit_focus'].setEnabled(self.workspace_controller.focus_active)
        for key in ('show_inspector', 'show_layers', 'show_solver'):
            self.actions[key].setEnabled(not self.workspace_controller.focus_active)
        self.configuration_controller.update_profile_actions()
        if not hasattr(self, 'history_viewer'):
            return
        self.history_panel.refresh()
        outline_result = self.solver_controller.current_result
        outline_plan = plan if not errors and plan is not None and plan.reveal else None
        outline_signature = (id(outline_result), outline_plan)
        if outline_signature != getattr(self, '_live_outline_signature', object()):
            self._live_outline_signature = outline_signature
            if not historical and hasattr(self, 'next_action_outlines'):
                self.redraw(schedule_prediction=False)
        self.configuration_dialog.setEnabled(idle and not historical)
        self.history_panel.clear_button.setEnabled(bool(self.history_panel.items) and not busy and not capturing and not self.gameplay_controller.active)
        if historical:
            for key, action in self.actions.items():
                if key not in ('fit', 'actual', 'show_overlays', 'focus', 'exit_focus', 'reset_layout', 'preferences'):
                    action.setEnabled(False)
            for key in ('fit', 'actual', 'show_overlays'):
                self.actions[key].setEnabled(True)
            for widget in (self.zoom_out, self.zoom_in, self.zoom_selector, self.toolbar_pixel_grid):
                widget.setEnabled(True)
        self.file_list.setEnabled(not historical and not capturing)
        self.result_tree.setEnabled(not historical or (
            self.history_viewer.can_inspect() and self.result_tree.topLevelItemCount() > 0))
        self.solver_dashboard.settings_panel.setEnabled(not historical)
        self.solver_dashboard.settings_toggle.setEnabled(not historical)
        if idle and not historical:
            self._schedule_dense_preview()

    def _prediction_preview_active(self):
        return (self._live_inspection_enabled() and not self._closing and self.geometry_viewer_active()
                and self.geometry_evidence.checkedAction().data() == 'Model output')

    def _schedule_dense_preview(self):
        if (self._prediction_preview_active() and not self._dense_preview_timer.isActive()
                and self.recognition_controller.dense_preview_status() is None):
            self._dense_preview_timer.start(0)

    def _request_dense_preview(self):
        if self._prediction_preview_active():
            self.recognition_controller.request_dense_preview()

    def _retry_dense_preview(self):
        if self._prediction_preview_active():
            self.recognition_controller.request_dense_preview(retry=True)

    def update_settings_status(self, settings):
        result = self.session.result
        detection = result.detection_provenance if result is not None else None
        geometry = result.geometry_provenance if result is not None else None
        self.model_controls.settings_status.setText('Pending configuration: controls above\n\n' +
            stage_summary('Detection', settings, detection, self.pipeline.yolo_path,
                          self.pipeline.yolo_id, self.configuration_controller.configured_path('yolo')) + '\n\n' +
            stage_summary('Geometry', settings, geometry, self.pipeline.phase_path,
                          self.pipeline.phase_id, self.configuration_controller.configured_path('phase')))

    def layers(self): return {k:v.isChecked() for k,v in self.layer_widgets.items()}

    def overlay_state(self) -> OverlayState | None:
        frame = self.session.frame
        if frame is None or frame.mapping is None:
            return None
        layers = {key: widget.isChecked() for key, widget in self.overlay_layer_widgets.items()}
        labels = current_numeric_labels(self.session.selection, frame.image, self.pipeline)
        return OverlayState(frame.mapping, self.session.result, layers, labels, frame.size, self.opacity.value())

    def stroke_mode_changed(self, *args):
        screen = self.stroke_mode.currentData() == 'screen'
        self.stroke_width.setSuffix(' physical px' if screen else ' source px')
        self.stroke_width.blockSignals(True)
        self.stroke_width.setValue(_DEFAULT_VECTOR_STYLE.width if screen else 2)
        self.stroke_width.blockSignals(False)
        self.app_settings.setValue('layers/stroke_mode', self.stroke_mode.currentData())
        self.app_settings.setValue('layers/stroke_width', self.stroke_width.value())
        self.redraw()

    def redraw_annotation_appearance(self, *args):
        self.redraw()

    def _save_sparse_layer_setting(self, key, default, value):
        if value == default:
            self.app_settings.remove(key)
        else:
            self.app_settings.setValue(key, value)

    def label_appearance_changed(self, *args):
        appearance = normalize_label_appearance(self.label_appearance.currentData())
        self._save_sparse_layer_setting(_LABEL_APPEARANCE_KEY, DEFAULT_LABEL_APPEARANCE, appearance)
        window = getattr(self, 'analysis_window', None)
        if window is not None:
            window.set_label_appearance(appearance)
        self.redraw(schedule_prediction=False)

    def update_restore_layers_button(self):
        component_layers = self.component_layers
        self.restore_layers_button.setEnabled(
            any(component_layers.controls[key].isChecked() != default
                for key, default in component_layers.defaults().items())
            or component_layers.has_overrides
            or (component_layers.context and not component_layers.normal_solver)
            or getattr(getattr(self, 'history_viewer', None), 'saved_solver_visibility', None) is False
            or not self.show_overlays.isChecked()
            or any(check.isChecked() != default for check, default in self.layer_default_checks.items()
                   if check is not self.solver_overlay)
            or any(read() != default for _, _, _, read, _, default in self.layer_default_settings)
        )

    def restore_layer_defaults(self):
        self.show_overlays.setChecked(True)
        self.component_layers.restore()
        if self.history_viewer.active:
            self.history_viewer.saved_solver_visibility = True
        for checkbox, default in self.layer_default_checks.items():
            if checkbox is self.solver_overlay:
                continue
            with QSignalBlocker(checkbox):
                checkbox.setChecked(default)
        for _, key, _ in _SOLVER_BOOLEAN_PREFERENCES:
            self.app_settings.remove(key)
        for key, control, _, _, setter, default in self.layer_default_settings:
            with QSignalBlocker(control):
                setter(default)
            if control is self.component_layers.opacity:
                self.app_settings.remove('layers/' + key)
            elif control is self.label_appearance:
                self.app_settings.remove(_LABEL_APPEARANCE_KEY)
            else:
                self.app_settings.setValue('layers/' + key, default)
        if getattr(self, 'analysis_window', None) is not None:
            self.analysis_window.set_label_appearance(self.label_appearance.currentData())

        self.stroke_width.setSuffix(' physical px')
        with QSignalBlocker(self.toolbar_pixel_grid):
            self.toolbar_pixel_grid.setChecked(self.pixel_grid.isChecked())
        self.canvas.set_pixel_grid_visible(self.pixel_grid.isChecked())
        self.app_settings.sync()
        self.update_restore_layers_button()
        self.redraw()

    def _geometry_presentation_selected(self, action):
        if self._live_inspection_enabled():
            self.app_settings.setValue(_EVIDENCE_PRESENTATION_KEY, action.text())
        mode = self.active_content_mode()
        self.evidence_opacity.set_value(self._active_opacity(mode))
        if mode in CONTEXTUAL_MODES:
            self.redraw(schedule_prediction=False)

    def _dim_background_changed(self, checked):
        self.app_settings.setValue(_DIM_BACKGROUND_KEY, checked)
        mode = self.active_content_mode()
        if self._geometry_in_context(mode):
            if self._live_inspection_enabled():
                self._update_viewer_content(mode, schedule_prediction=False)
            else:
                self.history_viewer.update_content()

    def _evidence_opacity_changed(self, value):
        mode = self.active_content_mode()
        presentation = self._opacity_presentation(mode)
        self._opacity_preferences[presentation] = value
        self.app_settings.setValue(_OPACITY_PREFERENCES[presentation][0], value)
        if not self._live_inspection_enabled():
            self.history_viewer.update_content()
        elif self._prediction_preview_active() or self._geometry_in_context(mode):
            self._update_viewer_content(mode, schedule_prediction=False)

    def _opacity_presentation(self, mode):
        if mode == OVERVIEW_MODE or self.geometry_presentation_actions['Isolated'].isChecked():
            return 'Isolated'
        return 'In context'

    def _active_opacity(self, mode):
        return self._opacity_preferences[self._opacity_presentation(mode)]

    def _geometry_in_context(self, mode):
        return (self.geometry_viewer_active() and mode in CONTEXTUAL_MODES
                and self.geometry_presentation_actions['In context'].isChecked())

    def _update_viewer_content(self, content_mode, *, schedule_prediction):
        self.evidence_opacity.set_value(self._active_opacity(content_mode))
        in_context = self._geometry_in_context(content_mode)
        prediction_status = None
        if self._prediction_preview_active():
            prediction_status = self.recognition_controller.dense_preview_status()
            if prediction_status is None:
                if schedule_prediction:
                    self._schedule_dense_preview()
                prediction_status = 'Loading prediction…'
        self.prediction_retry.setVisible(self._prediction_preview_active()
                                         and self.recognition_controller.dense_preview_failed())
        self.viewer_content.update(mode=content_mode, prediction_status=prediction_status, in_context=in_context,
                                   evidence_opacity=self.evidence_opacity.value,
                                   dim_background=self.dim_background.isChecked())

    def draw_viewer_cells(self, canvas, board, mode, opacity, magnification, *, fills, **annotations):
        transform = self.canvas.transform
        viewport = (*transform.to_image(0, 0), *transform.to_image(self.canvas.width(), self.canvas.height()))
        draw_cells(canvas, board, mode, opacity, magnification, viewport,
                   fills=fills, annotations=not fills, **annotations)

    def redraw(self, *args, schedule_prediction=True):
        if hasattr(self, 'history_viewer') and self.history_viewer.active:
            self.history_viewer.redraw()
            self.overlay.update()
            return
        self.update_geometry_viewer()
        selection = self.session.selection
        self.visualization_state.sync(selection.snapshot, self.result_tree_controller.current_identity(),
                                      selection.detection_identity, self.session.generation)
        result = self.session.result
        scope = self.visualization_state.scope
        style = RecognitionStyle(self.stroke_mode.currentData(), self.stroke_width.value(), self.vector_opacity.value() / 100)
        content_mode = self.active_content_mode()
        self._update_viewer_content(content_mode, schedule_prediction=schedule_prediction)
        cell_result = selection.cell_result
        cell_selection = selection.selected_cell
        cell_mode = self.cell_overlay.currentText()
        source_image = self.viewer_content.kind == 'source' and self.session.frame is not None
        cell_results = selection.cell_results() if source_image else ()
        cell_available = bool(cell_results)
        numeric_labels = (current_numeric_labels(selection, self.session.frame.image, self.pipeline)
                          if source_image else ())
        availability = rendering_availability(result, scope, numeric_labels, source_image=source_image)
        availability['cell'] = cell_available
        components = self.component_layers.sync(selection.snapshot, selection.selected, source_image)
        self.update_restore_layers_button()
        solver_results = visible_solver_results(self.solver_controller) if source_image else ()
        availability['solver'] = bool(solver_results)
        self.visualization_state.set_availability(availability)
        self.update_layer_tips(source_image=source_image, content_mode=content_mode)
        cell_effective = self.visualization_state.effective('cell')
        self.cell_legend.setText(('Cell visualization unavailable for this content' if not cell_available else
                                  'Cell visualization off' if not self.cell_visible.isChecked() else
                                  STATE_LEGEND if cell_mode == 'Predicted states' else CONFIDENCE_LEGEND))
        cell_opacity = self.cell_opacity.value() / 100
        if not self.visualization_state.effective('solver'):
            solver_results = ()
        active_presentations = {id(value) for value in solver_results}
        for key in tuple(self._solver_presentation_cache):
            if key not in active_presentations:
                del self._solver_presentation_cache[key]
        solver_presentations = {}
        for value in solver_results:
            key = solver_presentation_key(value)
            cached = self._solver_presentation_cache.get(id(value))
            if cached is None or cached[0] != key:
                cached = (key, prepare_solver_presentation(value))
                self._solver_presentation_cache[id(value)] = cached
            solver_presentations[id(value)] = cached[1]
        appearance_mode = normalize_label_appearance(self.label_appearance.currentData())
        separate_colors = self.separate_unconstrained_colors.isChecked()
        show_unconstrained = self.unconstrained_probabilities.isChecked()
        outlines_enabled = self.next_action_outlines.isChecked()
        action_plans = {}
        if solver_results and outlines_enabled:
            current = self.solver_controller.current_result
            if current is not None and any(value is current for value in solver_results):
                errors, plan = bound_gameplay_readiness(
                    self.session, current, self.pipeline,
                    busy=self.operations.active or self.capture_in_progress,
                    auto_flag=self.solver_dashboard.auto_flag.isChecked())
                if not errors:
                    try:
                        self.verified_primary_mapping()
                    except Exception as exc:
                        errors.append(str(exc))
                if not errors and plan is not None and plan.reveal:
                    action_plans[id(current)] = plan
        descriptions = dict.fromkeys(solver_overlay_description(
            value, separate_unconstrained_colors=separate_colors,
            unconstrained_probabilities=show_unconstrained,
            next_action_outlines=outlines_enabled)
            for value in solver_results)
        solver_note = ' · '.join(descriptions) if descriptions else solver_overlay_description(None)
        self.solver_overlay_legend.setText(solver_note)
        if solver_results:
            self.content_label.setText(self.content_label.text() + ' · ' + solver_note)
        layers = {key: self.visualization_state.effective(key) for key in self.layer_widgets}
        identity = selection.selected
        target_selected = identity is not None and identity.kind in ('detection', 'numeric')
        bounds = selection_region(selection.snapshot, identity, None if target_selected else layers)
        def draw_cell_layer(canvas, magnification, *, fills, annotation_hits=None, label_batch=None):
            if not cell_effective:
                return
            for owner, recognition in cell_results:
                self.draw_viewer_cells(canvas, recognition.board, cell_mode, cell_opacity, magnification,
                                       fills=fills, annotation_hits=annotation_hits, label_batch=label_batch,
                                       cell_identity=ResultId(owner.snapshot, 'cell', owner.index))

        def draw_solver_layer(canvas, magnification, dpr, *, fills, annotation_hits=None, label_batch=None):
            for value in solver_results:
                draw_solver_overlay(canvas, value, magnification=magnification, dpr=dpr,
                                    fills=fills, guess_outline=False, annotation_hits=annotation_hits,
                                    label_batch=label_batch,
                                    presentation=solver_presentations[id(value)],
                                    appearance=appearance_mode,
                                    separate_unconstrained_colors=separate_colors,
                                    unconstrained_probabilities=show_unconstrained,
                                    labels=not fills and self.solver_probability_labels.isChecked())

        if self.viewer_content.kind == 'source':
            image = self.session.frame.image if self.session.frame is not None else None
            image_size = self.session.frame.size if image is not None else None
            boundary_overlay = self.diagnostics_panel.boundary_overlay(selection.snapshot, selection.selected)
            snapshot = selection.snapshot
            annotation_opacity = self.annotation_opacity.value() / 100
            overlap_opacity = self.annotation_overlap_opacity.value() / 100

            def visualize(canvas, magnification, dpr):
                backdrop = (LabelBackdrop(image)
                            if appearance_mode == ADAPTIVE and image is not None else None)
                label_batch = CellLabels(magnification, dpr, appearance_mode, backdrop)
                annotation_hits = []
                draw_cell_layer(canvas, magnification, fills=True, label_batch=label_batch)
                draw_solver_layer(canvas, magnification, dpr, fills=True, label_batch=label_batch)
                if components:
                    paint, options = components
                    paint(canvas, magnification, dpr, **options, label_batch=label_batch)
                if layers['detections']:
                    draw_inspection_detection_outlines(canvas, result, style, magnification, scope)
                for value in solver_results:
                    plan = action_plans.get(id(value))
                    if plan is not None:
                        draw_action_outlines(canvas, value, plan, magnification, dpr)
                draw(canvas, result, layers, style, magnification, dpr, numeric_labels, image_size,
                     scope, boundary_overlay=boundary_overlay, snapshot=snapshot,
                     annotation_hits=annotation_hits, annotation_opacity=annotation_opacity,
                     overlap_opacity=overlap_opacity)
                draw_cell_layer(canvas, magnification, fills=False, annotation_hits=annotation_hits, label_batch=label_batch)
                draw_solver_layer(canvas, magnification, dpr, fills=False, annotation_hits=annotation_hits, label_batch=label_batch)
                label_batch.draw(canvas)
                draw_boundary_selection(canvas, boundary_overlay, style, magnification, dpr)
                draw_selection(canvas, bounds, magnification, dpr, style.opacity)
                draw_cell_outline(canvas, selected_bounds(cell_result.board if cell_result else None, cell_selection), magnification, dpr)
                return annotation_hits
            self.canvas.set_visualization(visualize)
        else:
            self.canvas.set_visualization(None)
        self.canvas.refresh_cursor()
        self.overlay.update()

    def update_layer_tips(self, *, source_image, content_mode):
        missing_result = {
            'detections': 'No detections for this image.',
            'detection_labels': 'No detections in the current scope.',
            'numeric': 'No numeric results in the current scope.',
            'crops': 'No initial observation regions in the current scope.',
            'tiles': 'No observation layout in the current scope.',
            'initial_tiles': 'No initial tiles in the current scope.',
            'retry_tiles': 'No retry tiles in the current scope.',
        }
        availability = self.visualization_state.availability
        for key, reason in missing_result.items():
            tip = (reason if source_image else 'Requires a source image.') if not availability[key] else ''
            self.visualization_state.widgets[key].setToolTip(tip)
        for key in ('boundaries', 'centers'):
            self.visualization_state.widgets[key].setToolTip(
                '' if availability[key] else
                'No grid geometry for this content.' if content_mode == 'Source image'
                else 'Requires a source image.')
        cell_tip = ''
        if not availability['cell']:
            cell_tip = ('No cell recognition results for this content.'
                        if content_mode == 'Source image'
                        else 'Requires a source image.')
        self.cell_visible.setToolTip(cell_tip)
        self.cell_overlay.setToolTip(cell_tip)
        self.cell_opacity.setToolTip(cell_tip)
        solver_tip = ''
        if not availability['solver']:
            solver_tip = ('No solver results for this content.'
                          if content_mode == 'Source image'
                          else 'Requires a source image.')
        self.solver_overlay.setToolTip(solver_tip)
        self.solver_probability_labels.setToolTip(solver_tip or 'Shown with the solver visualization.')
        for control, tip in (
            (self.separate_unconstrained_colors,
             'Use a separate blue gradient for uncertain unconstrained cells; disabled restores the unified gradient.'),
            (self.unconstrained_probabilities,
             'Show probability fills and labels for uncertain unconstrained cells.'),
            (self.next_action_outlines,
             'Outline actual planned deterministic reveals in green and the selected guess target in yellow.'),
            (self.label_appearance,
             'Appearance of solver probability labels and component variable names; shared with the mathematical preview.'),
        ):
            control.setToolTip(solver_tip or tip)

    def refresh_derived_results(self):
        self.result_tree_controller.refresh()
        self.show_diagnostics()
        self.redraw()

    def refresh_snapshot(self):
        self.result_tree_controller.rebuild()
        self.refresh_selection()

    def refresh_selection(self):
        self.refresh_derived_results()
        self.update_empty_states()
        self.update_action_states()

    def clear_run_all_result_selection(self):
        self.result_tree_controller.sync_selection()

    def choose_path(self, field):
        resolved = checkpoint_path(field.text(), PROJECT_ROOT)
        initial = str(resolved) if resolved is not None else ''
        if not initial:
            directory = model_directory(PROJECT_ROOT)
            while not directory.is_dir() and directory != directory.parent:
                directory = directory.parent
            initial = str(directory)
        path, _ = QFileDialog.getOpenFileName(self, 'Choose file', initial)
        if path: field.setText(stored_path(path, PROJECT_ROOT))

    def refresh_monitors(self, *args):
        self.monitor.clear()
        try:
            for label, value in monitors(self.backend.currentText()): self.monitor.addItem(label, value)
        except Exception as exc:
            self.log_event('error', 'capture', f'Monitor enumeration failed: {type(exc).__name__}: {exc}')
            self.diagnostics_panel.show_message(f'Monitor enumeration failed: {exc}')

    def set_frame(self, frame: Frame | None):
        self.session.replace_frame(frame, before_replace=self.overlay.hide)
        self.viewer_content.reset_navigation()
        self.canvas.set_image(frame.image if frame is not None else None)
        self.result_tree_controller.rebuild()
        self.refresh_derived_results()
        self.workspace.setCurrentWidget(self.viewer_container if frame is not None else self.welcome_page)
        self.canvas.fit()
        self.viewer_content.clear_cursor_status()
        self.update_empty_states()
        self.update_action_states()

    def _accept_acquired_frame(self, frame):
        try:
            self.set_frame(frame)
        except Exception:
            if self.session.frame is frame:
                self.history_recorder.invalidate()
            raise

    def _execution_readable_id(self, identity):
        if identity is not None:
            try:
                return self.history_recorder.repository.store.get(identity).readable_id
            except KeyError:
                pass

    def _record_acquisition(self, frame, trace, record):
        # Acquisition has already become live; recording must not prevent use.
        try:
            record(trace)
            if hasattr(self, 'history_panel'):
                self.history_panel.refresh()
                self.update_action_states()
        except Exception as exc:
            self.history_recorder.invalidate()
            self.log_event('error', 'history', f'Acquisition recording failed: {type(exc).__name__}: {exc}')

        execution_id = self.history_recorder.acquisition_execution_id
        if frame is not self.session.frame:
            return
        try:
            self.live_performance.acquired(self.session.generation, frame.image, execution_id, trace,
                                           readable_id=self._execution_readable_id(execution_id))
            self.refresh_performance()
        except Exception as exc:
            self.log_event('error', 'performance', f'Acquisition performance update failed: {type(exc).__name__}: {exc}')

    def _schedule_acquired_recognition(self, frame):
        def eligible():
            return (not self._closing and self.preferences_controller.values['auto_run_recognition']
                    and not self.capture_in_progress and not self.operations.active
                    and self.actions['all'].isEnabled())

        generation = self.session.generation
        context = self.history_recorder.current_context
        if (frame is not self.session.frame or context is None or not eligible()
                or generation == self._auto_recognition_generation):
            return
        self._auto_recognition_generation = generation
        job = self.operations.current_job

        def recognize():
            # Any intervening operation takes precedence, even if it already finished.
            if (self.session.generation == generation and self.session.frame is frame
                    and self.history_recorder.current_context == context
                    and self.operations.current_job == job and eligible()):
                self.actions['all'].trigger()

        QTimer.singleShot(0, recognize)

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open image', '', 'Images (*.png *.jpg *.jpeg *.bmp *.webp)')
        if path: self.load_image(path)
    def load_image(self, path):
        try:
            trace = TraceRecorder()
            with trace.span('Open Image'):
                with ExitStack() as resources:
                    with trace.span('Load image file'):
                        image = resources.enter_context(Image.open(path))
                        image.load()
                    with trace.span('Prepare image'):
                        pixels = np.array(image.convert('RGB'), dtype=np.uint8)
                        frame = Frame(pixels, None, f'File: {path}\nDesktop mapping unavailable',
                                      metadata=FrameMetadata('image file', file_path=str(path)))
                with trace.span('Publish image'):
                    self._accept_acquired_frame(frame)
            self._record_acquisition(frame, trace.snapshot(),
                                     lambda snapshot: self.history_recorder.record_file(frame, path, trace=snapshot))
        except Exception as exc:
            self.log_event('error', 'image loading', f'{path}: {type(exc).__name__}: {exc}')
            QMessageBox.warning(self, 'Image error', str(exc))
        else:
            self._schedule_acquired_recognition(frame)
    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Open folder')
        if folder:
            try:
                files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp','.webp'))
            except OSError as exc:
                self.log_event('error', 'image loading', f'{folder}: {type(exc).__name__}: {exc}')
                QMessageBox.warning(self, 'Folder error', str(exc)); return
            self.folder_files = files
            self.folder_open = True
            self.file_list.clear(); self.file_list.addItems([p.name for p in self.folder_files]); self.update_empty_states()
    def folder_selected(self, index):
        if 0 <= index < len(self.folder_files): self.load_image(self.folder_files[index])
    def save_image(self):
        if self.session.frame:
            path, _ = QFileDialog.getSaveFileName(self, 'Save original image', '', 'PNG (*.png)')
            if path: Image.fromarray(self.session.frame.image).save(path)
    def capture(self, region):
        if self.capture_in_progress: return
        monitor = self.monitor.currentData()
        if monitor is None: QMessageBox.warning(self, 'Capture', 'No monitor selected'); return
        trace = TraceRecorder()
        capture_name = 'Capture Region' if region else 'Capture Screen'
        capture_timing = ExitStack()
        root = capture_timing.enter_context(trace.span(capture_name, detached=True))

        def stage(name):
            return trace.span(name, parent_id=root, detached=True)

        overlay_visible = False
        hidden_windows = []

        def cleanup(restore_overlay):
            failures = []

            def attempt(action):
                try:
                    action()
                except Exception as exc:
                    failures.append(exc)

            with stage('Restore application'):
                for widget in reversed(hidden_windows):
                    attempt(widget.show)
                if restore_overlay and overlay_visible:
                    attempt(self.overlay.show)
                self.capture_in_progress = False
                attempt(self.update_action_states)
            return failures

        def failed(exc, *, backend_failure=False):
            self.log_event('error', 'capture', f'{type(exc).__name__}: {exc}')
            detail = f'{exc}\nCheck screen recording permissions and backend support.' if backend_failure else str(exc)
            QMessageBox.warning(self, 'Capture failed', detail)

        def restore(error=None, *, cancelled=False):
            try:
                failures = cleanup(cancelled or error is not None)
            finally:
                capture_timing.close()
            if failures and error is None:
                error = failures.pop(0)
            for exc in failures:
                detail = f'Application restoration failed: {type(exc).__name__}: {exc}'
                error.add_note(detail)
                self.log_event('error', 'capture', detail)
            return error

        rect = None
        try:
            with stage('Prepare capture'):
                backend = self.backend.currentText()
                highres = self.highres.isChecked()
                if isinstance(monitor, dict):
                    monitor = dict(monitor)
                self.capture_in_progress = True
                self.update_action_states()
                overlay_visible = self.overlay.isVisible()
                hide_panel = self.hide_panel.isChecked()
                visible_windows = ([self] if self.isVisible() else [])
                visible_windows += [widget for widget in self.findChildren(QWidget)
                                    if widget.isWindow() and widget.isVisible()]
                self.overlay.hide()
                if hide_panel:
                    for widget in reversed(visible_windows):
                        hidden_windows.append(widget)
                        widget.hide()
                if region:
                    screen = screen_for_monitor(backend, monitor)
                    geometry = (screen.geometry().x(), screen.geometry().y(),
                                screen.geometry().width(), screen.geometry().height())
            if region:
                with stage('Select region'):
                    rect = select_region(backend, monitor)
        except Exception as exc:
            failed(restore(exc))
            return
        if region and rect is None:
            error = restore(cancelled=True)
            if error is not None:
                failed(error)
            return

        waiting = ExitStack()
        waiting.enter_context(stage('Scheduled wait'))
        callback_consumed = False

        def finish():
            nonlocal callback_consumed
            if callback_consumed:
                return
            callback_consumed = True
            waiting.close()
            error = None
            frame = None
            try:
                if region:
                    with stage('Validate capture monitor'):
                        current_screen = screen_for_monitor(backend, monitor)
                        current_geometry = (current_screen.geometry().x(), current_screen.geometry().y(),
                                            current_screen.geometry().width(), current_screen.geometry().height())
                        if current_screen is not screen or current_geometry != geometry:
                            raise ValueError('Monitor configuration changed during region capture')
                        if backend != 'Qt' and sum(candidate == monitor for _, candidate in monitors(backend)) != 1:
                            raise ValueError('Selected capture monitor is no longer uniquely available')
                with stage('Acquire screen') as acquire_span:
                    with trace_context(trace, acquire_span):
                        frame = self._acquire_screen(backend, monitor, rect, highres)
                with stage('Prepare image'):
                    provenance = capture_provenance(
                        backend, monitor, rect, highres,
                        reuse_mss=frame.capture is not None and frame.capture.reuse_mss)
                    if frame.capture != provenance:
                        frame = replace(frame, capture=provenance)
                with stage('Publish image'):
                    self._accept_acquired_frame(frame)
            except Exception as exc:
                error = exc
            finally:
                restoration_error = restore(error)
                if error is None and restoration_error is not None:
                    if frame is not None and self.session.frame is frame:
                        self.history_recorder.invalidate()
                error = restoration_error
            if error is not None:
                failed(error, backend_failure=True)
                return
            self._record_acquisition(frame, trace.snapshot(), lambda snapshot:
                                     self.history_recorder.record_capture(frame, region=region, trace=snapshot))
            self._schedule_acquired_recognition(frame)

        try:
            QTimer.singleShot(250, finish)
        except Exception as exc:
            if callback_consumed:
                raise
            callback_consumed = True
            waiting.close()
            failed(restore(exc))

    def _confirm_clear_history(self):
        answer = QMessageBox.question(self, 'Clear History', 'Clear all recorded history?',
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.clear_history()
        except ValueError as exc:
            QMessageBox.warning(self, 'Clear History', str(exc))
            return

    def clear_history(self):
        """Clear recorded history while leaving the live workspace untouched.

        Raises ValueError if a workflow or capture is active or queued.
        """
        if self.operations.active or self.capture_in_progress or self.gameplay_controller.active:
            raise ValueError('Cannot clear history while a workflow is active or queued')
        if self.analysis_window is not None and self.analysis_window.history:
            self.analysis_window.close()
        self.history_recorder.clear()
        self.recognition_history.clear_associations()
        if hasattr(self, 'history_viewer'):
            self.history_panel.return_to_live()
            self.update_action_states()

    def settings(self) -> Settings:
        controls = self.model_controls
        return Settings(controls.device.currentText(), controls.imgsz.value(), controls.conf.value(),
                        controls.padding.value(), controls.batch_size.value(),
                        inference_policy=controls.inference_policy.currentData())

    def record_recognition_result(self, job, kind, value):
        self.recognition_history.record_result(job, kind, value)
        self.live_performance.published(job, kind, value, self.session.selection)

    def record_attempt_trace(self, operation, trace):
        if operation.label == 'solver analysis':
            self.solver_history.record_attempt_trace(trace)
        else:
            self.recognition_history.record_attempt_trace(operation.job, trace)

    @Slot(object, object, object, bool)
    def operation_discarded(self, operation, trace, error, cancelled):
        if operation.label == 'solver analysis':
            self.solver_history.discarded(trace, error, cancelled)
        else:
            self.recognition_history.discarded(operation, trace, error, cancelled)

    @Slot(object, object)
    def operation_settled(self, operation, trace):
        self.live_performance.settled(operation.job, trace)
        self.record_attempt_trace(operation, trace)
        self.refresh_performance()

    @Slot(object)
    def operation_started(self, operation):
        self.recognition_history.started(operation, self.session.frame)
        identity = (self.solver_history.execution_id if operation.label == 'solver analysis'
                    else self.recognition_history.execution_id(operation.job))
        self.live_performance.started(operation.job, operation.label, self.session.generation, identity,
                                      readable_id=self._execution_readable_id(identity))
        self.refresh_performance()
        self.lifecycle_controller.consume_preparation_summary()
        self.statusBar().showMessage('Processing…')
        self.log_event('info', operation.label, 'Started', operation.job)
        self.model_controls.set_enabled(False)
        self.update_action_states()

    @Slot(object, object)
    def operation_succeeded(self, operation, result):
        worker = self.operations.worker
        self.recognition_history.record_attempt_trace(operation.job, worker.trace if worker is not None else None)
        self.recognition_history.succeeded(operation)
        severity, summary = completion_summary(result)
        self.log_event(severity, operation.label, summary, operation.job)
        if operation.guard_generation:
            for message in grid_validation_messages(result):
                self.log_event('info', operation.label, message, operation.job)

    @Slot(object, str, str)
    def operation_failed(self, operation, error, details):
        cancelled = False
        if getattr(self, 'recognition_history', None) is not None:
            worker = self.operations.worker
            cancelled = worker is not None and worker.cancelled
            trace = worker.trace if worker is not None else None
            self.live_performance.failed(operation.job, error, cancelled=cancelled)
            self.live_performance.settled(operation.job, trace)
            self.record_attempt_trace(operation, trace)
            self.recognition_history.failed(operation, error, cancelled=cancelled)
            self.refresh_performance()
        if getattr(self, 'gameplay_controller', None) is not None and self.gameplay_controller.handle_failure(operation, error, details):
            return
        if getattr(self, 'solver_controller', None) is not None and self.solver_controller.handle_failure(operation, error, details, cancelled=cancelled):
            return
        if self.recognition_controller.handle_failure(operation, error, details):
            return
        label = operation.label
        self.log_event('error', label, details, operation.job)
        if ' model ' in label:
            self.lifecycle_controller.record_failure(label.split()[0], error)
        QMessageBox.warning(self, f'{label} failed', error)

    @Slot()
    def operation_finished(self):
        self.recognition_history.finished()
        self.recognition_controller.operation_finished()
        self.solver_controller.operation_finished()
        self.gameplay_controller.operation_finished()
        self.model_controls.set_enabled(True)
        self.update_action_states()
        preparation_summary = self.lifecycle_controller.consume_preparation_summary()
        self.statusBar().showMessage(preparation_summary or 'Ready')

    @Slot(str, str, int)
    def model_load_progress(self, key, message, job):
        self.statusBar().showMessage(f'{key}: {message}')
        self.log_event('info', 'cell recognition' if key == 'cell recognition' else 'load all models', f'{key}: {message}', job)

    def viewer_clicked(self, point):
        if hasattr(self, 'history_viewer') and self.history_viewer.active:
            self.history_viewer.click(point)
            return
        if self.active_content_mode() != 'Source image':
            return
        # Resolve on release against the current snapshot, never an ID saved at press.
        position = image_point(self.canvas.transform, point, self.canvas.image_size)
        selection = self.session.selection
        annotation = self.canvas.annotation_at(selection.snapshot, point)
        performance_active = self.explorer_tabs.currentWidget() is self.performance_panel.explorer
        hit = None
        if annotation is not None and annotation.cell is not None:
            hit = annotation.identity, annotation.cell
        elif position is not None and annotation is None:
            hit = hit_recognition(selection, *position)
        if hit is not None:
            identity, cell = hit
            cell_identity = ResultId(identity.snapshot, 'cell', identity.index)
            if selection.selected != cell_identity:
                selection.select(cell_identity)
                self.result_tree_controller.sync_selection()
            selection.select_cell(*cell)
            self.inspect_recognition_selection(page='cell')
            if performance_active:
                self.select_viewer_producer()
            return
        selection.clear_selected_cell()
        # Detection selection is an inspection action, independent of whether
        # its vector overlay is currently drawn.
        identity = annotation.identity if annotation is not None else hit_detection(
            selection.snapshot, self.canvas.transform, point, self.canvas.image_size, True)
        selection.select(identity)
        self.result_tree_controller.sync_selection()
        self.inspect_recognition_selection()
        if performance_active and identity is not None:
            self.select_viewer_producer()

    def select_viewer_producer(self):
        frame = self.session.frame
        reference = viewer_producer(self.session.selection, frame.image if frame is not None else None,
                                    self.pipeline, self.live_performance)
        self.performance_panel.select_operation(reference)

    def navigate_result(self, identity):
        bounds = selection_region(self.session.selection.snapshot, identity)
        if bounds is not None and self.viewer_content.kind in ('source', 'context'):
            self.canvas.fit_region(bounds)

    def show_diagnostics(self):
        selection = self.session.selection
        self.diagnostics_panel.set_context(selection.snapshot, selection.selected)
        if self._live_inspection_enabled():
            self.inspector_controller.refresh()
        self.model_controls.cell_status.setText(selection.cell_status)
        frame, result = self.session.frame, self.session.result
        model_ids = (*self.pipeline.model_ids(), self.pipeline.numeric_id)
        self.refresh_performance()
        if frame is None:
            return
        self.diagnostics_panel.update_reports(
            frame, result, selection.grid(), selection.cell_result, selection.dense_prediction, model_ids)

    def refresh_performance(self):
        selection = self.session.selection
        frame, result = self.session.frame, self.session.result
        cells = tuple(value for _, value in selection.cell_results())
        numerics = tuple(value for index in range(len(result.detections) if result is not None else 0)
                         if (value := selection.current_numeric_result(
                             index, frame.image if frame is not None else None, self.pipeline)) is not None)
        solvers = tuple(value for _, value in self.solver_controller.results())
        roots, traces = self.live_performance.view(self.session.generation, selection, cells, numerics,
                                                   selection.dense_prediction, solvers,
                                                   image=frame.image if frame is not None else None)
        self.performance_panel.update_live(roots, traces)
        self.refresh_inspector_tabs()

    def toggle_overlay(self):
        if self.overlay.isVisible():
            self.overlay.hide()
            return
        try:
            if self.session.result is None:
                raise ValueError('Run recognition first')
            self.overlay.show_frame()
        except ValueError as exc:
            QMessageBox.warning(self, 'Overlay', str(exc))

    def _connect_display_screens(self):
        for screen in QApplication.screens():
            if screen in self._display_screens:
                continue
            self._display_screens.add(screen)
            screen.geometryChanged.connect(self._display_changed)
            screen.logicalDotsPerInchChanged.connect(self._display_changed)
            screen.physicalDotsPerInchChanged.connect(self._display_changed)
            screen.virtualGeometryChanged.connect(self._display_changed)

    def _display_changed(self, *args):
        self._connect_display_screens()
        if hasattr(self, 'workspace_controller') and hasattr(self, 'lifecycle_controller'):
            self.update_action_states()

    def _display_configuration(self):
        primary = QApplication.primaryScreen()
        screens = []
        for screen in QApplication.screens():
            geo = screen.geometry()
            screens.append(ScreenInfo(screen_token(screen), screen.name(),
                                      (geo.x(), geo.y(), geo.width(), geo.height()),
                                      screen.devicePixelRatio()))
        return DisplayConfiguration(screen_token(primary), tuple(screens))

    def verified_primary_mapping(self):
        """Validate the capture against the current display and mouse dimensions."""
        import pyautogui
        return validate_primary_mapping(self.session.frame, self._display_configuration(), pyautogui.size())

    def mouse_position(self):
        try:
            import pyautogui
            from PySide6.QtGui import QCursor
            qt_position = QCursor.pos()
            mouse_position = pyautogui.position()
            QMessageBox.information(self, 'Mouse position',
                                    f'Qt: {qt_position.x()}, {qt_position.y()}\n'
                                    f'Mouse: {mouse_position.x}, {mouse_position.y}')
        except Exception as exc:
            QMessageBox.warning(self, 'Mouse position', str(exc))

    def showEvent(self, event):
        super().showEvent(event)
        if not self._startup_load_scheduled:
            self._startup_load_scheduled = True
            if self._startup_load_enabled:
                self._startup_load_timer.start(0)

    def startup_load_models(self):
        if self._closing or not self.isVisible() or self.operations.active or self.capture_in_progress:
            return
        if any(self.configuration_controller.configured_path(key) is not None for key in MODEL_KEYS):
            self.lifecycle_controller.load_all_models()

    def closeEvent(self, event):
        self._closing = True
        if hasattr(self, '_startup_load_timer'): self._startup_load_timer.stop()
        if self.capture_in_progress:
            QMessageBox.information(self, 'Capture', 'Wait for the current capture to finish before closing.'); event.ignore(); return
        if self.operations.active or self.gameplay_controller.active:
            QMessageBox.information(self, 'Processing', 'Wait for the current job to finish before closing.'); event.ignore(); return
        if self.analysis_window is not None:
            self.analysis_window.close()
        self.close_mss()
        self.workspace_controller.save_workspace()
        QApplication.instance().removeEventFilter(self)
        self.configuration_dialog.close()
        self.preferences_controller.close_dialog()
        self.overlay.close(); event.accept()
