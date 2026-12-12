import sys
import traceback
from pathlib import Path
from time import perf_counter
import skia
from PIL import Image
from PySide6.QtCore import QEvent, QSettings, QSignalBlocker, QSize, Qt, QThread, Signal, QTimer, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence, QPalette, QPainter
from PySide6.QtWidgets import (QApplication, QDialog, QPushButton, QStackedWidget, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QDockWidget, QTabWidget, QToolButton, QFileDialog, QComboBox, QLabel, QSpinBox, QDoubleSpinBox, QCheckBox, QLineEdit, QTextEdit, QListWidget, QTreeWidget, QTreeWidgetItem, QHeaderView, QMessageBox, QInputDialog, QScrollArea, QToolBar, QSizePolicy, QMenu)
from ..capture.screen import Frame, capture_frame, monitors
from ..recognition.pipeline import Pipeline, Settings
from ..devices import device_for
from ..paths import PROJECT_ROOT
from ..recognition.results import NumericFailure, CompleteRecognition, RecognitionResult
from ..recognition.provenance import validation_errors, stage_summary
from ..diagnostics.session_log import SessionLog
from ..recognition.state import RecognitionSelection
from ..inspection.explorer import explorer_items
from ..viewer.selection import hit_detection, image_point, selection_region
from ..inspection.observation_view import mask_image
from ..diagnostics.performance_report import performance_report
from ..diagnostics.phase_panel import PhasePanel
from ..diagnostics.boundary_panel import BoundaryPanel
from ..inspection.dense_inspection import (DenseRequest, predict_dense, unavailable_reason, channel_image,
                               prediction_overview, overview_size, OVERVIEW_MODE, CHANNEL_MODES, PREDICTION_MODES,
                               PHASE_LEGEND, PROBABILITY_LEGEND)
from ..inspection.inspector import inspector_sections, property_report
from ..inspection.numeric_inspection import NumericPreviews, numeric_section, numeric_status_section
from ..diagnostics.numeric_diagnostics import NumericDiagnostics
from ..viewer.rendering import draw, draw_selection, draw_boundary_diagnostics, RecognitionStyle, current_numeric_labels
from ..viewer.image_viewer import ImageViewer, surface_pixmap
from .preferences import DEFAULTS, PreferencesDialog
from ..models.configuration import MODEL_KEYS, checkpoint_path, stored_path, load_configured, summary
from ..models.profiles import ModelProfiles
from .appearance import apply_appearance
from .icons import icon
from ..viewer.zoom_text import parse_percent, format_percent
from ..viewer.viewport import WHEEL_STEP_FACTOR
from ..viewer.viewport import reanchor_viewport
from ..viewer.cell_visualization import (CellVisualizationCache, draw_cells, draw_cell_outline, overlay_available, STATE_LEGEND, CONFIDENCE_LEGEND)
from ..inspection.cell_inspection import hit_cell, selected_bounds
from ..inspection.cell_inspector import CellInspector


class ZoomSelector(QComboBox):
    """Editable percentage which leaves the user's active edit untouched."""
    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.dirty = False
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.addItems([f'{n}%' for n in (10, 25, 50, 75, 100, 200, 400, 800, 1600, 3200, 6400)])
        self.setMinimumWidth(90); self.setMaximumWidth(120)
        self.setToolTip('Physical magnification; enter a percentage')
        self.lineEdit().textEdited.connect(self._edited)
        self.lineEdit().editingFinished.connect(self.commit)
        self.activated.connect(self._selected)
        viewer.magnification_changed.connect(self.refresh)
        self.refresh(viewer.magnification())

    def _edited(self, text):
        self.dirty = True

    def _selected(self, index):
        self.dirty = True
        self.commit()

    def refresh(self, value):
        if not self.dirty:
            self.setEditText(format_percent(value))

    def commit(self):
        if not self.dirty:
            return
        self.dirty = False
        try:
            self.viewer.set_magnification(parse_percent(self.currentText()))
        except ValueError:
            pass
        self.refresh(self.viewer.magnification())

    def event(self, event):
        if (event.type() == QEvent.Type.ShortcutOverride and event.key() == Qt.Key.Key_Escape
                and not self.view().isVisible()):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and not self.view().isVisible():
            # Focus-out may emit editingFinished; clear the pending edit first.
            self.dirty = False
            self.refresh(self.viewer.magnification())
            self.viewer.setFocus(Qt.FocusReason.OtherFocusReason)
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        event.ignore()


class Overlay(QWidget):
    def __init__(self, main):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.main = main
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def show_frame(self):
        mapping = self.main.frame.mapping if self.main.frame else None
        if mapping is None:
            raise ValueError('This image has no verified desktop mapping')
        self.setGeometry(round(mapping.origin_x), round(mapping.origin_y), round(mapping.logical_width), round(mapping.logical_height))
        self.setWindowOpacity(self.main.opacity.value())
        self.show(); self.update()

    def paintEvent(self, event):
        mapping = self.main.frame.mapping
        if not mapping or not self.width() or not self.height(): return
        dpr = self.devicePixelRatioF()
        surface = skia.Surface(max(1, round(self.width()*dpr)), max(1, round(self.height()*dpr)))
        canvas = surface.getCanvas(); canvas.clear(skia.ColorTRANSPARENT)
        canvas.scale(dpr*self.width()/mapping.pixel_width, dpr*self.height()/mapping.pixel_height)
        labels = current_numeric_labels(self.main.recognition, self.main.frame.image, self.main.pipeline)
        draw(canvas, self.main.result, self.main.overlay_layers(), numeric_labels=labels,
             image_size=self.main.frame.image.size)
        pixmap = surface_pixmap(surface); pixmap.setDevicePixelRatio(dpr)
        painter = QPainter(self); painter.drawPixmap(0, 0, pixmap)


class Worker(QThread):
    succeeded = Signal(object, int, int)
    failed = Signal(str, str, int, int)
    progress = Signal(str, str)
    def __init__(self, fn, generation, job):
        super().__init__(); self.fn = fn; self.generation = generation; self.job = job
    def run(self):
        try: self.succeeded.emit(self.fn(), self.generation, self.job)
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}', traceback.format_exc()[-12000:], self.generation, self.job)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Minesweeper Recognition Lab')
        self.resize(1450, 850)
        self.pipeline = Pipeline(); self.frame = None; self.recognition = RecognitionSelection()
        self.generation = 0; self.worker = None; self.folder_files = []; self.capture_in_progress = False
        self.next_job = 0; self.operation = None; self.session_log = SessionLog()
        self._dense_request = None
        self._model_failures = {}
        settings_dir = PROJECT_ROOT / '.local'
        settings_dir.mkdir(parents=True, exist_ok=True)
        self.app_settings = QSettings(str(settings_dir / 'settings.ini'), QSettings.Format.IniFormat)
        self.preferences = self.read_preferences()
        self._startup_load_enabled = self.preferences['auto_load_models']
        self._startup_load_scheduled = False
        self._closing = False
        self._startup_load_timer = QTimer(self)
        self._startup_load_timer.setSingleShot(True)
        self._startup_load_timer.timeout.connect(self.startup_load_models)
        self.system_style = QApplication.style().objectName()
        self.focus_state = None
        self.folder_open = False
        self.overlay = Overlay(self)
        self._cell_cache = CellVisualizationCache()
        self._view_key = None
        self._view_kind = None
        self._view_states = {}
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
        self.content_label = QLabel('Source image · Screenshot pixels')
        self.legend_label = QLabel(); self.legend_label.setTextFormat(Qt.TextFormat.RichText)
        self.viewer_layout.addWidget(self.content_label)
        self.viewer_layout.addWidget(self.legend_label)
        self.viewer_layout.addWidget(self.canvas, 1)
        self.workspace.addWidget(self.viewer_container)
        self.setDockNestingEnabled(True)

        # Commands are shared by menus, toolbar, and model controls.
        self.actions = {}
        for key, title, fn in [
            ('open_image', 'Open image…', self.open_image),
            ('open_folder', 'Open folder…', self.open_folder),
            ('capture_screen', 'Capture screen', lambda: self.capture(False)),
            ('capture_region', 'Capture region…', lambda: self.capture(True)),
            ('save', 'Save screenshot…', self.save_image),
            ('yolo', 'Run detection', lambda: self.run('yolo')),
            ('geometry', 'Run geometry', lambda: self.run('geometry')),
            ('all', 'Run all', lambda: self.run('all')),
            ('cells', 'Recognize cells', self.run_cells),
            ('numeric', 'Recognize numeric display', self.run_numeric),
            ('dense', 'Inspect prediction', self.run_dense_inspection),
            ('overlay', 'Toggle desktop overlay', self.toggle_overlay),
            ('fit', 'Fit to window', self.canvas.fit),
            ('actual', 'Actual size', self.actual_size),
            ('mouse', 'Inspect mouse position', self.mouse_position),
            ('load_yolo', 'Load YOLO', lambda: self.model_action('yolo', True)),
            ('unload_yolo', 'Unload YOLO', lambda: self.model_action('yolo', False)),
            ('load_phase', 'Load PhaseGridUNet', lambda: self.model_action('phase', True)),
            ('unload_phase', 'Unload PhaseGridUNet', lambda: self.model_action('phase', False)),
            ('load_cell', 'Load cell model', lambda: self.model_action('cell', True)),
            ('unload_cell', 'Unload cell model', lambda: self.model_action('cell', False)),
            ('load_numeric', 'Load numeric model', lambda: self.model_action('numeric', True)),
            ('unload_numeric', 'Unload numeric model', lambda: self.model_action('numeric', False)),
            ('load_all_models', 'Load All Models', self.load_all_models),
            ('unload_all_models', 'Unload All Models', self.unload_all_models),
            ('profile_save', 'Save Profile', self.save_profile),
            ('profile_new', 'Save as New Profile…', self.new_profile),
            ('profile_rename', 'Rename Profile…', self.rename_profile),
            ('profile_revert', 'Revert to Saved Profile', self.revert_profile),
            ('profile_delete', 'Delete Profile…', self.delete_profile),
            ('preferences', 'Preferences…', self.edit_preferences),
            ('quit', 'Quit', self.close),
            ('reset_layout', 'Reset layout', self.reset_layout),
            ('focus', 'Focus mode', self.toggle_focus),
            ('grid', 'Show grid boundaries', self.toggle_grid),
            ('exit_focus', 'Exit focus mode', self.exit_focus),
        ]:
            action = QAction(title, self)
            if sys.platform == 'darwin':
                action.setIconVisibleInMenu(False)
            action.triggered.connect(fn)
            self.actions[key] = action
        self.actions['focus'].setCheckable(True)
        self.actions['grid'].setCheckable(True)
        self.setup_shortcuts()
        self.setup_viewer_toolbar()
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
        self.workspace.addWidget(welcome); self.workspace.setCurrentWidget(welcome)

        explorer = QWidget(); explorer_layout = QVBoxLayout(explorer)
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
        self.result_tree.currentItemChanged.connect(self.selection_changed)
        self.result_tree.itemDoubleClicked.connect(self.navigate_result)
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
        self.explorer_dock = self.make_dock('Explorer', explorer, Qt.DockWidgetArea.LeftDockWidgetArea)

        tabs = QTabWidget(); self.inspector_tabs = tabs
        inspect_panel = QWidget(); inspect_layout = QVBoxLayout(inspect_panel)
        self.inspect_empty = QLabel('Select a recognition result to inspect it.'); self.inspect_empty.setWordWrap(True)
        self.inspect = QTreeWidget(); self.inspect.setColumnCount(2)
        self.inspect.setHeaderLabels(['Property', 'Value'])
        self.inspect.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.inspect.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.inspect.setColumnWidth(0, 190); self.inspect.setColumnWidth(1, 230)
        self.inspect.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.inspect.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.inspect.customContextMenuRequested.connect(self.inspect_context_menu)
        copy_value = QAction('Copy property value', self.inspect)
        copy_value.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        copy_value.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        copy_value.triggered.connect(self.copy_inspect_value)
        self.inspect.addAction(copy_value)
        self.copy_report_button = QPushButton('Copy property report')
        self.copy_report_button.clicked.connect(self.copy_inspect_report)
        self.numeric_previews = NumericPreviews()
        inspect_layout.addWidget(self.inspect_empty); inspect_layout.addWidget(self.numeric_previews)
        inspect_layout.addWidget(self.inspect, 1)
        inspect_layout.addWidget(self.copy_report_button)
        tabs.addTab(inspect_panel, 'Inspect')
        self.numeric_diagnostics = NumericDiagnostics()
        tabs.addTab(self.numeric_diagnostics, 'Numeric CTC')
        self.cell_inspector = CellInspector()
        tabs.addTab(self.cell_inspector, 'Cell Inspector')
        layers_panel = QWidget(); layers_form = QFormLayout(layers_panel)
        layers_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.image_sampling = QComboBox()
        self.image_sampling.addItem('Nearest neighbor', 'nearest')
        self.image_sampling.addItem('Bilinear', 'smooth')
        self.image_sampling.currentIndexChanged.connect(lambda _: self.canvas.set_sampling(self.image_sampling.currentData()))
        layers_form.addRow('Image sampling', self.image_sampling)
        self.pixel_grid = QCheckBox('Show source pixel grid')
        self.pixel_grid.toggled.connect(self.canvas.set_pixel_grid_visible)
        layers_form.addRow(self.pixel_grid)
        self.toolbar_pixel_grid.toggled.connect(self.pixel_grid.setChecked)
        self.pixel_grid.toggled.connect(self.toolbar_pixel_grid.setChecked)
        self.image_sampling.currentIndexChanged.connect(self.sync_sampling_action)
        self.sync_sampling_action()
        self.stroke_mode = QComboBox()
        self.stroke_mode.addItem('Screen space', 'screen')
        self.stroke_mode.addItem('Image space', 'image')
        layers_form.addRow('Recognition stroke mode', self.stroke_mode)
        self.stroke_width = QDoubleSpinBox()
        self.stroke_width.setRange(.5, 8); self.stroke_width.setSingleStep(.5); self.stroke_width.setValue(1)
        self.stroke_width.setSuffix(' physical px')
        layers_form.addRow('Geometry stroke width', self.stroke_width)
        self.vector_opacity = QSpinBox()
        self.vector_opacity.setRange(0, 100); self.vector_opacity.setValue(100); self.vector_opacity.setSuffix('%')
        layers_form.addRow('Recognition vector opacity', self.vector_opacity)
        self.cell_overlay = QComboBox(); self.cell_overlay.addItems(['None', 'Predicted states', 'Confidence'])
        self.cell_overlay.currentIndexChanged.connect(self.redraw); layers_form.addRow('Cell visualization', self.cell_overlay)
        self.cell_opacity = QSpinBox(); self.cell_opacity.setRange(0, 100); self.cell_opacity.setValue(65)
        self.cell_opacity.setSuffix('%'); self.cell_opacity.valueChanged.connect(self.redraw)
        layers_form.addRow('Cell visualization opacity', self.cell_opacity)
        self.cell_legend = QLabel('Cell visualization off'); self.cell_legend.setWordWrap(True)
        layers_form.addRow('Cell visualization legend', self.cell_legend)
        self.stroke_mode.currentIndexChanged.connect(self.stroke_mode_changed)
        self.stroke_width.valueChanged.connect(self.redraw)
        self.vector_opacity.valueChanged.connect(self.redraw)
        self.layer_widgets = {}
        for key, label in [('detections', 'Detections'), ('numeric', 'Numeric recognition'), ('crops', 'Initial observation region'),
                           ('boundaries', 'Grid boundaries'), ('centers', 'Cell centers'),
                           ('tiles', 'Observation layout'), ('initial_tiles', 'Initial tiles (blue)'),
                           ('retry_tiles', 'Retry tiles (orange)')]:
            check = QCheckBox(label); check.setChecked(key != 'tiles')
            check.toggled.connect(self.redraw); self.layer_widgets[key] = check; layers_form.addRow(check)
        self.actions['grid'].setChecked(self.layer_widgets['boundaries'].isChecked())
        self.layer_widgets['boundaries'].toggled.connect(self.actions['grid'].setChecked)
        self.overlay_layer_widgets = {}
        for key, label in [('detections','Overlay detections'),('numeric','Overlay numeric recognition'),('crops','Overlay crop boundaries'),('boundaries','Overlay grid boundaries'),('centers','Overlay cell centers')]:
            check = QCheckBox(label); check.setChecked(True); check.toggled.connect(self.redraw); self.overlay_layer_widgets[key] = check; layers_form.addRow(check)
        self.opacity = QDoubleSpinBox(); self.opacity.setRange(.1,1); self.opacity.setSingleStep(.1); self.opacity.setValue(.8); self.opacity.valueChanged.connect(self.change_opacity); layers_form.addRow('Overlay opacity', self.opacity)
        tabs.addTab(self.scroll_panel(layers_panel), 'Layers')

        panel = QWidget(); form = QFormLayout(panel)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        profile_row = QWidget(); profile_layout = QHBoxLayout(profile_row)
        profile_layout.setContentsMargins(0, 0, 0, 0)
        self.profile_selector = QComboBox(); self.profile_selector.setToolTip('Select a saved model configuration')
        self.profile_modified = QLabel(); self.profile_modified.setToolTip('Working configuration differs from the saved profile')
        self.profile_menu_button = QToolButton(); self.profile_menu_button.setText('⋯')
        self.profile_menu_button.setToolTip('Manage model profiles')
        menu = QMenu(self.profile_menu_button)
        for key in ('profile_save', 'profile_new', 'profile_rename', 'profile_revert', 'profile_delete'):
            menu.addAction(self.actions[key])
        self.profile_menu_button.setMenu(menu); self.profile_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        profile_layout.addWidget(self.profile_selector, 1); profile_layout.addWidget(self.profile_modified); profile_layout.addWidget(self.profile_menu_button)
        form.addRow('Profile', profile_row)
        self.yolo_path = QLineEdit(str(PROJECT_ROOT/'models/yolo.pt'))
        self.phase_path = QLineEdit(str(PROJECT_ROOT / 'models/phase_grid_unet.pt'))
        self.cell_path = QLineEdit(str(PROJECT_ROOT / 'models'))
        self.numeric_path = QLineEdit(str(PROJECT_ROOT / 'models'))
        self.model_browse_buttons = []
        self.cell_path.setToolTip('Choose a cell checkpoint in the models directory, such as '
                                 'cell_independent_v1.pt, cell_dual_head_v1.pt, or cell_board_context_v1.pt. '
                                 'Smoke checkpoints use the _smoke suffix before .pt.')
        self.yolo_path.setMinimumWidth(0); self.phase_path.setMinimumWidth(0); self.cell_path.setMinimumWidth(0)
        for name, field, key in [('YOLO model', self.yolo_path, 'yolo'), ('PhaseGridUNet model', self.phase_path, 'phase'),
                                 ('Cell model', self.cell_path, 'cell'), ('Numeric model', self.numeric_path, 'numeric')]:
            row = QWidget(); layout = QHBoxLayout(row); layout.setContentsMargins(0,0,0,0); layout.addWidget(field)
            browse = QToolButton(); browse.setText('…'); browse.clicked.connect(lambda checked=False, f=field: self.choose_path(f)); layout.addWidget(browse)
            self.model_browse_buttons.append(browse)
            for verb in ('load', 'unload'):
                button = QToolButton(); button.setDefaultAction(self.actions[f'{verb}_{key}']); button.setText(verb.title()); layout.addWidget(button)
            form.addRow(name, row)
        self.loaded = QLabel('No models loaded'); self.loaded.setWordWrap(True)
        self.loaded.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow('Loaded', self.loaded)
        self.device = QComboBox(); self.device.addItems(['auto','cpu','mps','cuda']); form.addRow('Device', self.device)
        self.imgsz = self.spin(1280, 32, 8192); form.addRow('YOLO image size', self.imgsz)
        self.conf = QDoubleSpinBox(); self.conf.setRange(0,1); self.conf.setSingleStep(.05); self.conf.setValue(.25); form.addRow('Confidence', self.conf)
        self.padding = self.spin(0, 0, 2000); form.addRow('Initial search padding (px)', self.padding)
        self.batch_size = self.spin(8, 1, 128); form.addRow('Geometry inference batch size', self.batch_size)
        form.addRow(self.actions['load_all_models'].text(), self.action_button('load_all_models'))
        form.addRow(self.actions['unload_all_models'].text(), self.action_button('unload_all_models'))
        form.addRow('Recognition method', QLabel('Compact boundary-first'))
        self.settings_status = QLabel(); self.settings_status.setWordWrap(True)
        self.settings_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow('Completed runs', self.settings_status)
        self.cell_status = QLabel('No cell recognition result.'); self.cell_status.setWordWrap(True)
        form.addRow('Cell recognition', self.cell_status)
        self.backend = QComboBox(); self.backend.addItems(['MSS', 'Qt']); self.backend.currentTextChanged.connect(self.refresh_monitors)
        self.monitor = QComboBox(); self.highres = QCheckBox('MSS high resolution on macOS'); self.highres.setChecked(True)
        self.hide_panel = QCheckBox('Hide lab during capture'); self.hide_panel.setChecked(True)
        form.addRow('Capture backend', self.backend); form.addRow('Monitor', self.monitor)
        form.addRow(self.highres); form.addRow(self.hide_panel)
        tabs.addTab(self.scroll_panel(panel), 'Settings')
        self.inspector_dock = self.make_dock('Inspector', tabs, Qt.DockWidgetArea.RightDockWidgetArea)

        diagnostic_tabs = QTabWidget()
        self.diagnostics = QTextEdit(); self.diagnostics.setReadOnly(True)
        self.performance = QTextEdit(); self.performance.setReadOnly(True)
        for report in (self.diagnostics, self.performance):
            report.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.diagnostics.setPlaceholderText('No image diagnostics available.')
        self.performance.setPlaceholderText('No timing information available.')
        diagnostic_tabs.addTab(self.diagnostics, 'Diagnostics'); diagnostic_tabs.addTab(self.performance, 'Performance')
        self.phase_panel = PhasePanel()
        diagnostic_tabs.addTab(self.diagnostic_scroll_panel(self.phase_panel), 'Phase / FFT')
        self.boundary_panel = BoundaryPanel()
        self.boundary_panel.overlay_changed.connect(self.redraw)
        diagnostic_tabs.addTab(self.diagnostic_scroll_panel(self.boundary_panel), 'Boundaries')
        log_panel = QWidget(); log_layout = QVBoxLayout(log_panel)
        self.log_view = QTextEdit(); self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        log_buttons = QHBoxLayout(); log_layout.addLayout(log_buttons)
        copy_log = QPushButton('Copy log'); copy_log.clicked.connect(self.copy_log)
        clear_log = QPushButton('Clear log'); clear_log.clicked.connect(self.clear_log)
        log_buttons.addWidget(copy_log); log_buttons.addWidget(clear_log); log_buttons.addStretch()
        diagnostic_tabs.addTab(self.diagnostic_scroll_panel(log_panel), 'Logs')
        self.diagnostics_dock = self.make_dock('Diagnostics', diagnostic_tabs, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.set_default_dock_sizes()

        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu('File')
        for key in ('open_image', 'open_folder', 'capture_screen', 'capture_region', 'save'): file_menu.addAction(self.actions[key])
        file_menu.addSeparator(); file_menu.addAction(self.actions['preferences']); file_menu.addAction(self.actions['quit'])
        view_menu = menu_bar.addMenu('View')
        for key in ('fit', 'actual', 'grid', 'overlay', 'focus', 'reset_layout'): view_menu.addAction(self.actions[key])
        view_menu.addSeparator()
        for dock in (self.explorer_dock, self.inspector_dock, self.diagnostics_dock): view_menu.addAction(dock.toggleViewAction())
        recognition_menu = menu_bar.addMenu('Recognition')
        for key in ('yolo', 'geometry', 'all', 'cells', 'numeric'): recognition_menu.addAction(self.actions[key])
        models_menu = menu_bar.addMenu('Models')
        models_menu.addAction(self.actions['load_all_models']); models_menu.addAction(self.actions['unload_all_models']); models_menu.addSeparator()
        for key in ('load_yolo', 'unload_yolo', 'load_phase', 'unload_phase', 'load_cell', 'unload_cell', 'load_numeric', 'unload_numeric'): models_menu.addAction(self.actions[key])
        tools_menu = menu_bar.addMenu('Tools'); tools_menu.addAction(self.actions['mouse'])
        self.bar = QToolBar('Main', self); self.bar.setObjectName('mainToolbar'); self.addToolBar(self.bar)
        self.bar.setIconSize(QSize(18, 18))
        for key, label in [('open_image', 'Open image'), ('open_folder', 'Open folder'),
                           ('capture_screen', 'Capture screen'), ('capture_region', 'Capture region'),
                           ('yolo', 'Detect'), ('geometry', 'Geometry'), ('all', 'Run all'),
                           ('fit', 'Fit'), ('actual', 'Actual size'), ('focus', 'Focus'),
                           ('preferences', 'Preferences')]:
            self.actions[key].setIconText(label)
        for group in (('open_image', 'open_folder', 'capture_screen', 'capture_region'),
                      ('yolo', 'geometry', 'all', 'numeric'), ('preferences',)):
            if self.bar.actions(): self.bar.addSeparator()
            for key in group: self.bar.addAction(self.actions[key])

        self.image_status = QLabel('Image: —'); self.zoom_status = QLabel('Zoom: —')
        self.cursor_status = QLabel('Cursor: —'); self.device_status = QLabel('Device setting: auto')
        for label in (self.image_status, self.zoom_status, self.cursor_status, self.device_status): self.statusBar().addPermanentWidget(label)
        self.canvas.magnification_changed.connect(self.update_zoom_status)
        self.canvas.cursor_changed.connect(self.update_cursor_status)
        self.canvas.cursor_left.connect(lambda: self.cursor_status.setText('Cursor: —'))
        self.device.currentTextChanged.connect(lambda value: self.device_status.setText(f'Device setting: {value}'))
        self.statusBar().showMessage('Ready')
        self.refresh_monitors()
        self.apply_preferences()
        self.restore_workspace()
        self.restore_model_configuration()
        self.model_profiles = ModelProfiles(self.app_settings)
        self.refresh_profile_selector()
        self.profile_selector.currentIndexChanged.connect(self.switch_profile)
        self.device.currentIndexChanged.connect(self.clear_device_model_failures)
        self.device.currentIndexChanged.connect(self.pending_settings_changed)
        for widget in (self.imgsz, self.conf, self.padding, self.batch_size):
            widget.valueChanged.connect(self.pending_settings_changed)
        for key in MODEL_KEYS:
            widget = getattr(self, key + '_path')
            widget.textChanged.connect(lambda _text, model=key: self._model_failures.pop(model, None))
            widget.textChanged.connect(lambda _text, model=key: self.pipeline._preparation_failures.pop(model, None))
            widget.textChanged.connect(self.pending_settings_changed)
        for widget in (self.yolo_path, self.phase_path, self.cell_path, self.numeric_path):
            widget.textChanged.connect(self.save_model_configuration)
        self.device.currentIndexChanged.connect(self.save_model_configuration)
        for widget in (self.imgsz, self.conf, self.padding, self.batch_size):
            widget.valueChanged.connect(self.save_model_configuration)
        self.content_mode.currentIndexChanged.connect(self.redraw)
        self.update_empty_states()
        self.update_action_states()
        self.update_loaded()
        self.update_inspector()
        self.redraw()
        QApplication.instance().paletteChanged.connect(self.update_action_icons)
        QApplication.instance().installEventFilter(self)

    def make_dock(self, title, widget, area):
        dock = QDockWidget(title, self); dock.setObjectName(title.lower() + 'Dock')
        dock.setWidget(widget); self.addDockWidget(area, dock)
        return dock

    def log_event(self, severity, operation, message, job=None):
        self.session_log.add(severity, operation, message, job)
        if hasattr(self, 'log_view'):
            self.log_view.setPlainText(self.session_log.text())

    def copy_log(self):
        QApplication.clipboard().setText(self.session_log.text())

    def clear_log(self):
        self.session_log.clear(); self.log_view.clear()

    def scroll_panel(self, panel):
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        return scroll

    def diagnostic_scroll_panel(self, panel):
        scroll = self.scroll_panel(panel)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        return scroll

    def update_cursor_status(self, inspection):
        if self._view_kind == 'board':
            pixel = inspection.pixel
            text = f'Board pixels: {inspection.x:.3f}, {inspection.y:.3f}' + (f' | Pixel: {pixel[0]}, {pixel[1]}' if pixel is not None else ' | Pixel: —')
            result = self.recognition.cell_result
            hit = hit_cell(result.board, 'Recognized board', inspection.x, inspection.y) if result is not None and pixel is not None else None
            if hit is not None: text += f' | Recognition cell row {hit[0]}, column {hit[1]}'
            self.cursor_status.setText(text)
            self.cursor_status.setToolTip('Coordinates refer to the reconstructed prediction board.')
            return
        if inspection.pixel is None:
            detail = 'Pixel: — | RGB: —'
        else:
            x, y = inspection.pixel
            r, g, b, _ = inspection.rgba
            detail = f'Pixel: {x}, {y} | RGB: {r}, {g}, {b}'
        if self._view_kind == 'prediction_overview':
            self.cursor_status.setText('Prediction overview · Montage pixels; select a channel for pixel inspection')
            self.cursor_status.setToolTip('The overview contains labels and gutters, not a model-input coordinate space.')
            return
        if self._view_kind in ('observation', 'mask', 'prediction'):
            snapshot = self.recognition.snapshot
            tile = None if snapshot is None else snapshot.prepared(self.recognition.selected)
            if self._view_kind == 'prediction' and inspection.pixel is not None:
                dense = self.recognition.dense_prediction
                if dense is not None:
                    x, y = inspection.pixel
                    channel = CHANNEL_MODES.index(self.content_mode.currentText())
                    detail = f'Pixel: {x}, {y} | Value: {dense.fields[channel, y, x]:.6f}'
            text = f'Model input: {inspection.x:.3f}, {inspection.y:.3f} | {detail}'
            if tile is not None and inspection.pixel is not None:
                sx, sy = tile.input_to_screen((inspection.x, inspection.y))
                x, y = inspection.pixel
                text += f' | Screenshot: {sx:.3f}, {sy:.3f} | {"Known" if tile.known_mask[y, x] else "Unknown"}'
            self.cursor_status.setText(text)
            self.cursor_status.setToolTip('Model-input coordinates; screenshot mapping uses this observation’s transform.')
            return
        self.set_cursor_with_cell(f'Cursor: {inspection.x:.3f}, {inspection.y:.3f} | {detail}', inspection)

    def set_cursor_with_cell(self, text, inspection):
        result = self.recognition.cell_result
        if inspection.pixel is not None and self._view_kind == 'source' and result is not None:
            hit = hit_cell(result.board, 'Source image', inspection.x, inspection.y)
            if hit is not None:
                text += f' | Recognition cell row {hit[0]}, column {hit[1]}'
        self.cursor_status.setText(text)
        self.cursor_status.setToolTip(text + f' | Exact viewer coordinate: ({inspection.x!r}, {inspection.y!r})')

    def update_zoom_status(self, magnification):
        self.zoom_status.setText(f'Zoom: {format_percent(magnification)}')

    def setup_viewer_toolbar(self):
        bar = self.viewer_toolbar
        bar.setIconSize(QSize(16, 16))
        self.content_mode = QComboBox(); self.content_mode.addItems(['Source image', 'Recognized board', 'Observation input', 'Known mask', *PREDICTION_MODES])
        self.content_mode.setToolTip('Select a trial or observation to inspect its input or mask. Click Inspect prediction to compute dense channels.')
        bar.addWidget(self.content_mode)
        bar.addAction(self.actions['dense'])
        bar.widgetForAction(self.actions['dense']).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        bar.addSeparator()
        self.zoom_out = QAction('Zoom out', self); self.zoom_out.setToolTip('Zoom out at viewport center')
        self.zoom_out.triggered.connect(lambda: self.canvas.zoom_by(1 / WHEEL_STEP_FACTOR))
        bar.addAction(self.zoom_out)
        self.zoom_selector = ZoomSelector(self.canvas); bar.addWidget(self.zoom_selector)
        self.zoom_in = QAction('Zoom in', self); self.zoom_in.setToolTip('Zoom in at viewport center')
        self.zoom_in.triggered.connect(lambda: self.canvas.zoom_by(WHEEL_STEP_FACTOR))
        bar.addAction(self.zoom_in)
        bar.addSeparator()
        bar.addAction(self.actions['fit'])
        self.actions['actual'].setIconText('1:1')
        bar.addAction(self.actions['actual'])
        bar.widgetForAction(self.actions['actual']).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        bar.addSeparator()
        self.sampling_action = QAction('Nearest neighbor', self)
        self.sampling_action.setToolTip('Source image sampling')
        sampling = QMenu(bar)
        self.sampling_group = QActionGroup(self); self.sampling_group.setExclusive(True)
        self.sampling_nearest = sampling.addAction('Nearest neighbor')
        self.sampling_bilinear = sampling.addAction('Bilinear')
        for index, action in enumerate((self.sampling_nearest, self.sampling_bilinear)):
            action.setCheckable(True)
            self.sampling_group.addAction(action)
            action.triggered.connect(lambda checked=False, i=index: self.image_sampling.setCurrentIndex(i))
        self.sampling_action.setMenu(sampling)
        bar.addAction(self.sampling_action)
        bar.widgetForAction(self.sampling_action).setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.toolbar_pixel_grid = QAction('Show source pixel grid', self)
        self.toolbar_pixel_grid.setCheckable(True)
        self.toolbar_pixel_grid.setToolTip('Show source pixel grid at 800% magnification or greater')
        bar.addAction(self.toolbar_pixel_grid)
        self.minimap_toggle = QAction('Show minimap', self)
        self.minimap_toggle.setCheckable(True); self.minimap_toggle.setChecked(True)
        self.minimap_toggle.setToolTip('Show minimap when the image is not fully visible')
        self.minimap_toggle.toggled.connect(self.canvas.set_minimap_enabled)
        bar.addAction(self.minimap_toggle)
        spacer = QWidget(); spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        bar.addAction(self.actions['focus'])

    def sync_sampling_action(self, *args):
        index = self.image_sampling.currentIndex()
        self.sampling_nearest.setChecked(index == 0)
        self.sampling_bilinear.setChecked(index == 1)
        self.sampling_action.setText(self.image_sampling.currentText())

    def setup_shortcuts(self):
        for key, shortcut in [('open_image', QKeySequence.StandardKey.Open),
                              ('save', QKeySequence.StandardKey.Save),
                              ('preferences', QKeySequence.StandardKey.Preferences),
                              ('quit', QKeySequence.StandardKey.Quit)]:
            self.actions[key].setShortcuts(shortcut)
        self.actions['open_folder'].setShortcut(QKeySequence('Ctrl+Shift+O'))
        self.actions['focus'].setShortcut(QKeySequence('Ctrl+Shift+F'))
        for key, shortcut in [('fit', 'F'), ('actual', '1'), ('grid', 'G'), ('exit_focus', 'Escape')]:
            action = self.actions[key]
            action.setShortcut(QKeySequence(shortcut))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            self.canvas.addAction(action)

    def read_preferences(self):
        values = {}
        for key, default in DEFAULTS.items():
            try:
                value = self.app_settings.value('preferences/' + key, default, type=type(default))
            except (TypeError, ValueError):
                value = default
            if key == 'appearance' and value not in ('system', 'light', 'dark'): value = default
            if key == 'toolbar' and value not in ('both', 'icons', 'text'): value = default
            values[key] = value
        return values

    def edit_preferences(self):
        dialog = PreferencesDialog(self.preferences, self)
        original_appearance = self.preferences['appearance']
        def preview_appearance():
            apply_appearance(dialog.appearance.currentData(), self.system_style)
            self.update_action_icons()
        dialog.appearance.currentIndexChanged.connect(preview_appearance)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.preferences = dialog.values()
            for key, value in self.preferences.items(): self.app_settings.setValue('preferences/' + key, value)
            self.apply_preferences()
        else:
            apply_appearance(original_appearance, self.system_style)
            self.update_action_icons()

    def apply_preferences(self):
        apply_appearance(self.preferences['appearance'], self.system_style)
        styles = {'both': Qt.ToolButtonStyle.ToolButtonTextBesideIcon,
                  'icons': Qt.ToolButtonStyle.ToolButtonIconOnly, 'text': Qt.ToolButtonStyle.ToolButtonTextOnly}
        self.bar.setToolButtonStyle(styles[self.preferences['toolbar']])
        self.update_action_icons()

    def update_action_icons(self, *args):
        names = {'open_image': 'folder-open', 'open_folder': 'folder', 'capture_screen': 'monitor',
                 'capture_region': 'scan-line', 'yolo': 'scan', 'geometry': 'grid-3x3',
                 'all': 'play', 'fit': 'maximize', 'actual': 'scaling',
                 'focus': 'panels-top-left', 'preferences': 'settings', 'save': 'save'}
        palette = QApplication.palette()
        self.minimap_toggle.setIcon(icon('map', palette))
        self.zoom_out.setIcon(icon('zoom-out', palette))
        self.zoom_in.setIcon(icon('zoom-in', palette))
        self.toolbar_pixel_grid.setIcon(icon('grid-3x3', palette))
        for key, name in names.items():
            self.actions[key].setIcon(icon(name, palette))
        self.update_action_states()

    def update_command_tips(self, prerequisites=None):
        descriptions = {'open_image': 'Open an image file', 'open_folder': 'Browse images in a folder',
                        'capture_screen': 'Capture the selected screen', 'capture_region': 'Capture a region of the selected screen',
                        'yolo': 'Run grid detection', 'geometry': 'Run geometry on detected grids',
                        'all': 'Run detection and geometry; recognize the first accepted grid when a cell model is loaded',
                        'cells': 'Recognize cells in the selected accepted grid',
                        'numeric': 'Recognize the selected numeric display',
                        'dense': 'Re-infer nine dense channels for the selected observation',
                        'fit': 'Fit the image to the workspace',
                        'actual': 'View the image at actual size', 'focus': 'Show or hide the workspace panels',
                        'preferences': 'Change application preferences', 'save': 'Save the original image'}
        for key, description in descriptions.items():
            missing = prerequisites.get(key, []) if prerequisites else []
            tip = description + ('. Requires: ' + ', '.join(missing) if missing else '')
            action = self.actions[key]
            shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            action.setToolTip(tip + (f' ({shortcut})' if shortcut else ''))
            action.setStatusTip(tip)

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.Type.ToolTip and not self.preferences['tooltips']
                and isinstance(watched, (QToolButton, QPushButton)) and self.isAncestorOf(watched)):
            return True
        return super().eventFilter(watched, event)

    def restore_workspace(self):
        if not self.preferences['restore_workspace']: return
        geometry = self.app_settings.value('workspace/geometry')
        state = self.app_settings.value('workspace/state')
        if geometry is not None:
            try: self.restoreGeometry(geometry)
            except (TypeError, ValueError): pass
        if state is not None:
            try:
                if not self.restoreState(state, 1): self.reset_layout()
            except (TypeError, ValueError): self.reset_layout()

    def save_workspace(self):
        # Focus mode hides docks temporarily; save its captured normal state instead.
        self.app_settings.setValue('workspace/geometry', self.saveGeometry())
        self.app_settings.setValue('workspace/state', self.focus_state if self.focus_state is not None else self.saveState(1))
        self.app_settings.sync()

    def reset_layout(self):
        if self.focus_state is not None: self.exit_focus()
        for dock, area in ((self.explorer_dock, Qt.DockWidgetArea.LeftDockWidgetArea),
                           (self.inspector_dock, Qt.DockWidgetArea.RightDockWidgetArea),
                           (self.diagnostics_dock, Qt.DockWidgetArea.BottomDockWidgetArea)):
            dock.setFloating(False); self.removeDockWidget(dock); self.addDockWidget(area, dock); dock.show()
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.removeToolBar(self.bar); self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.bar); self.bar.show()
        self.set_default_dock_sizes()

    def set_default_dock_sizes(self):
        self.resizeDocks([self.explorer_dock, self.inspector_dock], [250, 320], Qt.Orientation.Horizontal)
        self.resizeDocks([self.diagnostics_dock], [125], Qt.Orientation.Vertical)

    def toggle_focus(self, checked):
        if checked:
            self.focus_state = self.saveState(1)
            self.bar.show()
            docks = (self.explorer_dock, self.inspector_dock, self.diagnostics_dock)
            self.focus_dock_actions_enabled = [dock.toggleViewAction().isEnabled() for dock in docks]
            for dock in docks:
                dock.hide()
                dock.toggleViewAction().setEnabled(False)
        else:
            self.exit_focus()
        self.update_action_states()

    def exit_focus(self):
        if self.focus_state is None: return
        state, self.focus_state = self.focus_state, None
        restored = self.restoreState(state, 1)
        for dock, enabled in zip((self.explorer_dock, self.inspector_dock, self.diagnostics_dock),
                                 self.focus_dock_actions_enabled):
            dock.toggleViewAction().setEnabled(enabled)
        if not restored:
            self.reset_layout()
        self.actions['focus'].setChecked(False)
        self.update_action_states()

    def toggle_grid(self, checked):
        self.layer_widgets['boundaries'].setChecked(checked)

    def update_empty_states(self):
        self.images_empty.setText('No supported images in this folder.' if self.folder_open else 'No folder open.')
        self.images_empty.setVisible(not self.folder_files)
        self.open_folder_empty.setVisible(not self.folder_files)
        self.file_list.setVisible(bool(self.folder_files))
        self.results_empty.setText('No detections or geometry results.' if self.result is not None else 'No recognition results available.')
        self.results_empty.setVisible(self.result_tree.topLevelItemCount() == 0)
        self.result_tree.setVisible(self.result_tree.topLevelItemCount() != 0)
        self.explorer_layout.setStretch(self.explorer_layout.count() - 1,
                                        0 if self.folder_files or self.result_tree.topLevelItemCount() else 1)

    def update_action_states(self):
        busy = self.worker is not None
        capturing = self.capture_in_progress
        image = self.frame is not None
        result = self.result is not None
        grids = result and any(d.name == 'grid' for d in self.result.detections)
        mapped = image and self.frame.mapping is not None
        for key in ('open_image', 'open_folder', 'capture_screen', 'capture_region'):
            self.actions[key].setEnabled(not capturing)
        self.actions['save'].setEnabled(image and not capturing)
        yolo_loaded = self.pipeline.yolo is not None
        phase_loaded = self.pipeline.phase is not None
        idle = not busy and not capturing
        settings = self.settings()
        device_errors = []
        if settings.device != 'auto':
            try: device_for(settings.device)
            except (RuntimeError, ValueError) as exc: device_errors.append(str(exc))
        errors = {key: list(validation_errors(settings, stage)) + device_errors
                  for key, stage in (('yolo', 'detection'), ('geometry', 'geometry'),
                                     ('all', 'all' if phase_loaded else 'detection'))}
        self.actions['yolo'].setEnabled(image and yolo_loaded and idle and not errors['yolo'])
        self.actions['geometry'].setEnabled(image and bool(grids) and phase_loaded and idle and not errors['geometry'])
        self.actions['all'].setEnabled(image and yolo_loaded and idle and not errors['all'])
        cell_errors = self.cell_prerequisites()
        self.actions['cells'].setEnabled(idle and not cell_errors)
        numeric_errors = MainWindow.numeric_prerequisites(self)
        self.actions['numeric'].setEnabled(idle and not numeric_errors)
        dense_reason = unavailable_reason(self.recognition, self.pipeline)
        self.actions['dense'].setEnabled(idle and image and dense_reason is None)
        common = ([] if image else ['an image']) + ([] if idle else ['the current operation to finish'])
        self.update_command_tips({
            'yolo': common + ([] if yolo_loaded else ['the YOLO model']) + errors['yolo'],
            'geometry': common + ([] if grids else ['detected grids']) + ([] if phase_loaded else ['the PhaseGridUNet model']) + errors['geometry'],
            'all': common + ([] if yolo_loaded else ['the YOLO model']) + errors['all'],
            'cells': ([] if idle else ['the current operation to finish']) + cell_errors,
            'numeric': ([] if idle else ['the current operation to finish']) + numeric_errors,
            'dense': ([] if idle else ['the current operation to finish']) + ([dense_reason] if dense_reason else []),
        })
        self.update_settings_status(settings)
        self.actions['overlay'].setEnabled(not capturing and ((result and mapped) or self.overlay.isVisible()))
        self.file_list.setEnabled(not capturing)
        for key in ('fit', 'actual', 'grid'): self.actions[key].setEnabled(image)
        for widget in (self.zoom_out, self.zoom_in, self.zoom_selector): widget.setEnabled(image)
        self.sampling_action.setEnabled(image); self.toolbar_pixel_grid.setEnabled(image)
        for key in ('load_yolo', 'load_phase', 'load_cell', 'load_numeric'): self.actions[key].setEnabled(not busy and not capturing)
        self.actions['unload_yolo'].setEnabled(not busy and not capturing and self.pipeline.yolo is not None)
        self.actions['unload_phase'].setEnabled(not busy and not capturing and self.pipeline.phase is not None)
        self.actions['unload_cell'].setEnabled(not busy and not capturing and self.pipeline.cell is not None)
        self.actions['unload_numeric'].setEnabled(not busy and not capturing and self.pipeline.numeric is not None)
        self.actions['load_all_models'].setEnabled(idle and any(self.configured_path(key) is not None for key in MODEL_KEYS))
        self.actions['unload_all_models'].setEnabled(idle and any(getattr(self.pipeline, key) is not None for key in MODEL_KEYS))
        self.actions['exit_focus'].setEnabled(self.focus_state is not None)
        if hasattr(self, 'model_profiles'): self.update_profile_actions()

    def pending_settings_changed(self, *args):
        if hasattr(self, 'model_profiles'): self.update_profile_actions()
        self.update_loaded()
        self.update_action_states()

    def clear_device_model_failures(self, *args):
        for key in ('cell', 'numeric'):
            self._model_failures.pop(key, None)

    def action_button(self, key):
        button = QToolButton()
        button.setDefaultAction(self.actions[key])
        return button

    def configured_path(self, key):
        path = checkpoint_path(getattr(self, key + '_path').text(), PROJECT_ROOT)
        # The existing cell and numeric defaults point to the browse directory.
        return None if key in ('cell', 'numeric') and path == (PROJECT_ROOT / 'models').resolve() else path

    def model_configuration(self):
        config = {f'{key}/path': stored_path(getattr(self, key + '_path').text(), PROJECT_ROOT) for key in MODEL_KEYS}
        config.update(device=self.device.currentText(), imgsz=self.imgsz.value(), confidence=self.conf.value(),
                      padding=self.padding.value(), batch_size=self.batch_size.value())
        return config

    def apply_model_configuration(self, config):
        before = self.model_configuration()
        widgets = [getattr(self, key + '_path') for key in MODEL_KEYS] + [self.device, self.imgsz, self.conf, self.padding, self.batch_size]
        blockers = [QSignalBlocker(widget) for widget in widgets]
        try:
            for key in MODEL_KEYS:
                path = checkpoint_path(config[f'{key}/path'], PROJECT_ROOT)
                getattr(self, key + '_path').setText(str(path) if path is not None else '')
            self.device.setCurrentText(config['device'])
            for key, widget in (('imgsz', self.imgsz), ('confidence', self.conf),
                                ('padding', self.padding), ('batch_size', self.batch_size)):
                widget.setValue(config[key])
        finally:
            del blockers
        for key in MODEL_KEYS:
            if before[f'{key}/path'] != config[f'{key}/path']:
                self._model_failures.pop(key, None)
                self.pipeline._preparation_failures.pop(key, None)
        if before['device'] != config['device']: self.clear_device_model_failures()
        self.device_status.setText(f'Device setting: {self.device.currentText()}')
        self.save_model_configuration()
        self.pending_settings_changed()

    def profile_is_modified(self):
        ident = self.model_profiles.selected
        return bool(ident and self.model_configuration() != self.model_profiles.profiles[ident]['config'])

    def refresh_profile_selector(self):
        with QSignalBlocker(self.profile_selector):
            self.profile_selector.clear()
            self.profile_selector.addItem('Unnamed configuration', '')
            for ident, entry in self.model_profiles.profiles.items():
                self.profile_selector.addItem(entry['name'], ident)
            self.profile_selector.setCurrentIndex(max(0, self.profile_selector.findData(self.model_profiles.selected)))
        self.update_profile_actions()

    def update_profile_actions(self):
        selected = bool(self.model_profiles.selected)
        modified = self.profile_is_modified()
        idle = self.worker is None and not self.capture_in_progress
        self.profile_modified.setText('Modified' if modified else '')
        self.profile_selector.setEnabled(idle)
        self.profile_menu_button.setEnabled(idle)
        for key, enabled in (('profile_save', selected and modified), ('profile_new', True),
                             ('profile_rename', selected), ('profile_revert', selected and modified),
                             ('profile_delete', selected)):
            self.actions[key].setEnabled(idle and enabled)

    def sync_profiles(self):
        self.app_settings.sync()
        if self.app_settings.status() != QSettings.Status.NoError:
            self.statusBar().showMessage('Could not save model profiles to settings')

    def ask_profile_name(self, title, initial='', exclude=''):
        while True:
            name, ok = QInputDialog.getText(self, title, 'Profile name:', text=initial)
            if not ok: return None
            try:
                return self.model_profiles.validate_name(name, exclude)
            except ValueError as exc:
                QMessageBox.warning(self, title, str(exc))
                initial = name

    def save_profile(self):
        if self.worker is not None or self.capture_in_progress or not self.model_profiles.selected: return
        self.model_profiles.save(self.model_profiles.selected, self.model_configuration())
        self.sync_profiles(); self.update_profile_actions()

    def new_profile(self):
        if self.worker is not None or self.capture_in_progress: return False
        name = self.ask_profile_name('Save as New Profile')
        if name is None: return False
        ident = self.model_profiles.create(name, self.model_configuration())
        self.model_profiles.select(ident)
        self.sync_profiles(); self.refresh_profile_selector()
        return True

    def rename_profile(self):
        ident = self.model_profiles.selected
        if self.worker is not None or self.capture_in_progress or not ident: return
        name = self.ask_profile_name('Rename Profile', self.model_profiles.profiles[ident]['name'], ident)
        if name is None: return
        self.model_profiles.rename(ident, name)
        self.sync_profiles(); self.refresh_profile_selector()

    def revert_profile(self):
        ident = self.model_profiles.selected
        if self.worker is not None or self.capture_in_progress or not ident or not self.profile_is_modified(): return
        if QMessageBox.question(self, 'Revert profile', 'Discard changes to the working configuration?',
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes: return
        self.apply_model_configuration(self.model_profiles.profiles[ident]['config'])

    def delete_profile(self):
        ident = self.model_profiles.selected
        if self.worker is not None or self.capture_in_progress or not ident: return
        name = self.model_profiles.profiles[ident]['name']
        if QMessageBox.question(self, 'Delete profile', f'Delete profile “{name}”?',
                                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes: return
        self.model_profiles.delete(ident); self.model_profiles.select('')
        self.sync_profiles(); self.refresh_profile_selector()

    def confirm_profile_switch(self, unnamed):
        dialog = QMessageBox(self)
        dialog.setWindowTitle('Switch profile')
        dialog.setText('Save the current working configuration before switching?')
        save = dialog.addButton('Save as New Profile…' if unnamed else 'Save', QMessageBox.ButtonRole.AcceptRole)
        discard = dialog.addButton('Discard', QMessageBox.ButtonRole.DestructiveRole)
        dialog.addButton(QMessageBox.StandardButton.Cancel)
        dialog.exec()
        return 'save' if dialog.clickedButton() is save else 'discard' if dialog.clickedButton() is discard else 'cancel'

    def switch_profile(self, index):
        target = self.profile_selector.itemData(index) or ''
        current = self.model_profiles.selected
        if target == current: return
        if self.worker is not None or self.capture_in_progress:
            self.refresh_profile_selector(); return
        current_config = self.model_configuration()
        needs_confirmation = bool(target and (self.profile_is_modified() if current else
                                  current_config != self.model_profiles.profiles[target]['config']))
        if needs_confirmation:
            choice = self.confirm_profile_switch(not current)
            if choice == 'cancel':
                self.refresh_profile_selector(); return
            if choice == 'save':
                if current: self.save_profile()
                elif not self.new_profile():
                    self.refresh_profile_selector(); return
        if target:
            self.apply_model_configuration(self.model_profiles.profiles[target]['config'])
        self.model_profiles.select(target)
        self.sync_profiles(); self.refresh_profile_selector()

    def restore_model_configuration(self):
        for key in MODEL_KEYS:
            value = self.app_settings.value(f'models/{key}/path')
            if value is not None:
                path = checkpoint_path(str(value), PROJECT_ROOT)
                getattr(self, key + '_path').setText(str(path) if path is not None else '')
        device = self.app_settings.value('models/device', 'auto', type=str)
        index = self.device.findText(device)
        if index >= 0: self.device.setCurrentIndex(index)
        for key, widget, value_type in (('imgsz', self.imgsz, int), ('confidence', self.conf, float),
                                        ('padding', self.padding, int), ('batch_size', self.batch_size, int)):
            try:
                value = self.app_settings.value('models/' + key, widget.value(), type=value_type)
                widget.setValue(value)
            except (TypeError, ValueError):
                pass

    def save_model_configuration(self, *args):
        for key, value in self.model_configuration().items():
            self.app_settings.setValue('models/' + key, value)
        self.app_settings.sync()
        if self.app_settings.status() != QSettings.Status.NoError:
            self.statusBar().showMessage('Could not save model configuration to settings')

    def update_settings_status(self, settings):
        result = self.result
        detection = result.detection_provenance if result is not None else None
        geometry = result.geometry_provenance if result is not None else None
        self.settings_status.setText('Pending configuration: controls above\n\n' +
            stage_summary('Detection', settings, detection, self.pipeline.yolo_path,
                          self.pipeline.yolo_id, self.configured_path('yolo')) + '\n\n' +
            stage_summary('Geometry', settings, geometry, self.pipeline.phase_path,
                          self.pipeline.phase_id, self.configured_path('phase')))

    def spin(self, value, low, high):
        widget = QSpinBox(); widget.setRange(low,high); widget.setValue(value); return widget
    def layers(self): return {k:v.isChecked() for k,v in self.layer_widgets.items()}
    def overlay_layers(self): return {k:v.isChecked() for k,v in self.overlay_layer_widgets.items()}
    def stroke_mode_changed(self, *args):
        screen = self.stroke_mode.currentData() == 'screen'
        self.stroke_width.setSuffix(' physical px' if screen else ' source px')
        self.stroke_width.blockSignals(True)
        self.stroke_width.setValue(1 if screen else 2)
        self.stroke_width.blockSignals(False)
        self.redraw()

    def redraw(self, *args):
        result = self.result
        layers = self.layers()
        bounds = selection_region(self.recognition.snapshot, self.recognition.selected, layers)
        style = RecognitionStyle(self.stroke_mode.currentData(), self.stroke_width.value(), self.vector_opacity.value() / 100)
        self.update_viewer_content()
        cell_result = self.recognition.cell_result
        cell_selection = self.recognition.selected_cell
        cell_mode = self.cell_overlay.currentText()
        cell_available = overlay_available(self.content_mode.currentText(), cell_result)
        self.cell_overlay.setEnabled(cell_available)
        self.cell_opacity.setEnabled(cell_available and cell_mode != 'None')
        self.cell_legend.setText(('Cell visualization unavailable for this content or selection' if not cell_available else
                                  STATE_LEGEND if cell_mode == 'Predicted states' else
                                  CONFIDENCE_LEGEND if cell_mode == 'Confidence' else 'Cell visualization off'))
        cell_opacity = self.cell_opacity.value() / 100
        if self._view_kind == 'source':
            image = self.frame.image if self.frame is not None else None
            numeric_labels = current_numeric_labels(self.recognition, image, self.pipeline)
            image_size = image.size if image is not None else None
            boundary_overlay = self.boundary_panel.overlay_for(self.recognition.snapshot, self.recognition.selected)
            def visualize(canvas, magnification, dpr):
                if cell_result is not None:
                    tr = self.canvas.transform
                    viewport = (*tr.to_image(0, 0), *tr.to_image(self.canvas.width(), self.canvas.height()))
                    draw_cells(canvas, cell_result.board, cell_mode, cell_opacity, magnification, viewport)
                draw(canvas, result, layers, style, magnification, dpr, numeric_labels, image_size)
                draw_boundary_diagnostics(canvas, boundary_overlay, style, magnification, dpr)
                draw_selection(canvas, bounds, magnification, dpr, style.opacity)
                draw_cell_outline(canvas, selected_bounds(cell_result.board if cell_result else None, cell_selection, 'Source image'), magnification, dpr)
            self.canvas.set_visualization(visualize)
        elif self._view_kind == 'board':
            def visualize(canvas, magnification, dpr):
                draw_cell_outline(canvas, selected_bounds(cell_result.board if cell_result else None, cell_selection, 'Recognized board'), magnification, dpr)
            self.canvas.set_visualization(visualize)
        else:
            self.canvas.set_visualization(None)
        self.canvas._refresh_cursor()
        self.overlay.update()

    def update_viewer_content(self):
        mode = self.content_mode.currentText()
        source = mode == 'Source image'
        board_mode = mode == 'Recognized board'
        board_result = self.recognition.cell_result
        tile = None
        dense = None
        if mode in PREDICTION_MODES:
            dense = self.recognition.dense_prediction
            kind = 'prediction_overview' if mode == OVERVIEW_MODE else 'prediction'
            key = (kind, mode, dense)
            image = None
            dimensions = None
            if dense is not None:
                tile = dense.request.tile
                h, w = dense.fields.shape[1:]
                dimensions = overview_size(w, h) if mode == OVERVIEW_MODE else (w, h)
                if key != self._view_key:
                    image = prediction_overview(dense.fields) if mode == OVERVIEW_MODE else channel_image(dense.fields, CHANNEL_MODES.index(mode))
        elif source or board_mode:
            board_image = self._cell_cache.get(board_result, build=board_mode)
            image = self.frame.image if source and self.frame is not None else (board_image if board_mode else None)
            kind = 'source' if source else 'board'
            key = (kind, id(self.frame) if source else id(board_result))
            dimensions = image.size if image is not None else None
        else:
            kind = 'mask' if mode == 'Known mask' else 'observation'
            snapshot = self.recognition.snapshot
            identity = self.recognition.selected
            tile = None if snapshot is None else snapshot.prepared(identity)
            key = (kind, identity if tile is not None else None)
            dimensions = tile.image.size if tile is not None else None
            image = None
            if tile is not None and key != self._view_key:
                image = mask_image(tile) if kind == 'mask' else tile.image
        if self.frame is not None:
            space = 'Screenshot' if source else 'Board' if board_mode else 'Montage' if kind == 'prediction_overview' else 'Model input'
            self.image_status.setText(f'{space}: {dimensions[0]} × {dimensions[1]}' if dimensions else f'{space}: —')
            self.image_status.setToolTip(f'Source image: {self.frame.image.width} × {self.frame.image.height}')
        if key != self._view_key:
            if self._view_kind is not None and self.canvas.image_size is not None:
                self._view_states[self._view_kind] = (self.canvas.image_size, self.canvas.transform, self.canvas.mode,
                                                       (self.canvas.width(), self.canvas.height()), self.canvas._dpr)
            self._view_kind, self._view_key = kind, key
            self.canvas.set_image(image)
            old = self._view_states.get(kind)
            if image is not None and old is not None and old[0] == image.size:
                _, transform, navigation_mode, size, dpr = old
                if navigation_mode == 'fit':
                    self.canvas.fit()
                elif min(*size, self.canvas.width(), self.canvas.height()) > 0:
                    self.canvas.set_transform(reanchor_viewport(transform, size, (self.canvas.width(), self.canvas.height()), dpr, self.canvas._dpr))
        if source:
            self.content_label.setText('Source image · Screenshot pixels')
            self.legend_label.clear(); self.legend_label.hide()
        elif board_mode:
            if board_result is None:
                self.content_label.setText('Recognized board · Cell recognition unavailable')
            else:
                board = board_result.board
                valid = int(board.extraction_valid.sum())
                self.content_label.setText(f'Recognized board · Model predictions, not verified game state · '
                                           f'{board.rows} × {board.columns} · {valid} valid, {board.rows * board.columns - valid} invalid')
            self.legend_label.clear(); self.legend_label.hide()
        elif mode in PREDICTION_MODES:
            self.legend_label.clear(); self.legend_label.hide()
            if dense is None:
                self.content_label.setText(f'{mode} · Select predicted evidence and click Inspect prediction')
            else:
                request = dense.request
                leaf = 'Trial' if request.identity.kind == 'trial' else 'Observation'
                legend = (PHASE_LEGEND + '; ' + PROBABILITY_LEGEND if mode == OVERVIEW_MODE else
                          PHASE_LEGEND if CHANNEL_MODES.index(mode) < 4 else PROBABILITY_LEGEND)
                self.content_label.setText(f'{mode} · {leaf} {request.identity.subindex} · Diagnostic re-inference · '
                                           f'{request.provenance.resolved_device} · {dense.duration_ms:.1f} ms · '
                                           f'{"Montage pixels" if mode == OVERVIEW_MODE else "Model-input pixels"}')
                self.legend_label.setText(legend + ' · Unknown pixels shown unmasked')
                self.legend_label.show()
        else:
            self.legend_label.clear(); self.legend_label.hide()
            if tile is None:
                self.content_label.setText(f'{mode} · Select a trial or observation in the result tree')
            else:
                identity = self.recognition.selected
                leaf = 'Trial' if identity.kind == 'trial' else 'Observation'
                detail = ' · White = known, black = unknown' if kind == 'mask' else ' · Retained RGB canvas'
                self.content_label.setText(f'{mode} · {leaf} {identity.subindex} · Model-input pixels{detail}')

    def change_opacity(self, value): self.overlay.setWindowOpacity(value)
    @property
    def result(self):
        return self.recognition.snapshot.result if self.recognition.snapshot is not None else None

    def selected_detection(self):
        return self.recognition.detection_index()
    def selected_grid(self):
        return self.recognition.grid()
    def numeric_prerequisites(self):
        errors = []
        if self.frame is None: errors.append('an image')
        if self.pipeline.numeric is None: errors.append('a loaded numeric model')
        result = self.result
        provenance = None if result is None else result.detection_provenance
        if (self.pipeline.yolo is None or provenance is None or provenance.model_id is None
                or provenance.model_id != self.pipeline.yolo_id):
            errors.append('a current detection result')
        detection = self.recognition.detection()
        if detection is None or detection.name not in ('mine_counter', 'timer'):
            errors.append('a selected numeric detection')
        return errors
    def cell_prerequisites(self):
        errors = []
        if self.frame is None: errors.append('an image')
        if self.pipeline.cell is None: errors.append('a loaded cell model')
        grid = self.selected_grid()
        result = self.result
        if (grid is None or result is None or not any(candidate is grid for candidate in result.grids)
                or not 0 <= grid.detection_index < len(result.detections)
                or result.detections[grid.detection_index].name != 'grid'):
            errors.append('a selected grid with geometry')
        elif grid.accepted_geometry is None:
            errors.append('accepted grid geometry')
        if grid is not None and result is not None:
            if not self.pipeline.geometry_is_current(result):
                errors.append('current detection and geometry models')
        return errors

    def invalidate_cells(self):
        self.recognition.clear_cells()
        self.show_diagnostics(); self.redraw()
    def actual_size(self): self.canvas.actual_size()
    def choose_path(self, field):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose file', field.text())
        if path: field.setText(path)
    def refresh_monitors(self, *args):
        self.monitor.clear()
        try:
            for label, value in monitors(self.backend.currentText()): self.monitor.addItem(label, value)
        except Exception as exc:
            self.log_event('error', 'capture', f'Monitor enumeration failed: {type(exc).__name__}: {exc}')
            self.diagnostics.setPlainText(f'Monitor enumeration failed: {exc}')
    def set_frame(self, frame):
        self.generation += 1; self.overlay.hide(); self.frame = frame; self.recognition.replace(None)
        self._view_states.clear(); self._view_kind = None; self._view_key = None
        if self.content_mode.currentText() in ('Observation input', 'Known mask', *PREDICTION_MODES):
            # A new screenshot has no observation evidence yet.
            self.content_mode.blockSignals(True)
            try:
                self.content_mode.setCurrentText('Source image')
            finally:
                self.content_mode.blockSignals(False)
        self.canvas.set_image(frame.image)
        self.rebuild_result_tree(); self.show_diagnostics(); self.redraw()
        self.workspace.setCurrentWidget(self.viewer_container); self.canvas.fit()
        self.cursor_status.setText('Cursor: —')
        self.update_empty_states(); self.update_action_states()
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Open image', '', 'Images (*.png *.jpg *.jpeg *.bmp *.webp)')
        if path: self.load_image(path)
    def load_image(self, path):
        try:
            with Image.open(path) as image: self.set_frame(Frame(image.convert('RGB'), None, f'File: {path}\nDesktop mapping unavailable'))
        except Exception as exc:
            self.log_event('error', 'image loading', f'{path}: {type(exc).__name__}: {exc}')
            QMessageBox.warning(self, 'Image error', str(exc))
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
        if self.frame:
            path, _ = QFileDialog.getSaveFileName(self, 'Save original image', '', 'PNG (*.png)')
            if path: self.frame.image.save(path)
    def capture(self, region):
        if self.capture_in_progress: return
        monitor = self.monitor.currentData()
        if monitor is None: QMessageBox.warning(self, 'Capture', 'No monitor selected'); return
        rect = None
        if region:
            text, ok = QInputDialog.getText(self, 'Capture region', 'Monitor-local x,y,width,height (logical coordinates)')
            if not ok: return
            try:
                rect = tuple(int(x.strip()) for x in text.split(','))
                if len(rect) != 4 or min(rect) < 0 or min(rect[2:]) <= 0: raise ValueError()
                mw = monitor.geometry().width() if self.backend.currentText() == 'Qt' else monitor['width']
                mh = monitor.geometry().height() if self.backend.currentText() == 'Qt' else monitor['height']
                if rect[0]+rect[2] > mw or rect[1]+rect[3] > mh: raise ValueError()
            except ValueError: QMessageBox.warning(self,'Capture','Enter a rectangle contained within the monitor'); return
        self.capture_in_progress = True
        self.update_action_states()
        overlay_visible = self.overlay.isVisible(); panel_visible = self.isVisible()
        self.overlay.hide()
        if self.hide_panel.isChecked(): self.hide()
        backend = self.backend.currentText(); highres = self.highres.isChecked()
        def finish():
            try: self.set_frame(capture_frame(backend, monitor, rect, highres))
            except Exception as exc:
                if overlay_visible: self.overlay.show()
                self.log_event('error', 'capture', f'{type(exc).__name__}: {exc}')
                QMessageBox.warning(self, 'Capture failed', f'{exc}\nCheck screen recording permissions and backend support.')
            finally:
                self.capture_in_progress = False
                if panel_visible: self.show()
                self.update_action_states()
        QTimer.singleShot(250, finish)
    def settings(self):
        return Settings(self.device.currentText(), self.imgsz.value(), self.conf.value(), self.padding.value(), self.batch_size.value())
    def start_worker(self, fn, done, guard_generation=True, operation='recognition'):
        if self.worker is not None: return
        self.next_job += 1
        self.operation = (self.next_job, operation, guard_generation, done)
        self.statusBar().showMessage('Processing…'); self.worker = Worker(fn, self.generation, self.next_job)
        self.log_event('info', operation, 'Started', self.next_job)
        self.set_model_controls_enabled(False)
        self.update_action_states()
        self.worker.succeeded.connect(self.worker_succeeded)
        self.worker.failed.connect(self.worker_failed)
        self.worker.progress.connect(self.model_load_progress)
        self.worker.finished.connect(self.worker_finished); self.worker.start()
    @Slot(object, int, int)
    def worker_succeeded(self, result, generation, job):
        operation = self.operation
        if operation is None or operation[0] != job:
            self.log_event('info', 'operation', 'Obsolete completion ignored', job); return
        _, label, guard, done = operation
        if guard and generation != self.generation:
            self.log_event('info', label, 'Obsolete completion ignored', job); return
        done(result)
        failures = []
        if isinstance(result, CompleteRecognition):
            if result.geometry_error: failures.append('geometry failed')
            if result.cell_status == 'failed': failures.append('cell recognition failed')
            if result.numeric_errors: failures.append(f'{len(result.numeric_errors)} numeric recognition failure(s)')
        self.log_event('warning' if failures else 'info', label,
                       'Completed with ' + '; '.join(failures) if failures else 'Completed', job)
        upstream = result.result if isinstance(result, CompleteRecognition) else result
        if guard and isinstance(upstream, RecognitionResult):
            for index, grid in enumerate(upstream.grids, 1):
                validation = grid.compact_result
                if validation is not None:
                    self.log_event('info', label, f'Grid {index}: global {getattr(validation, "status", "unavailable")}; accepted={getattr(validation, "accepted", "unavailable")}; reasons={getattr(validation, "reasons", "unavailable")}', job)
    @Slot(str, str, int, int)
    def worker_failed(self, error, details, generation, job):
        operation = self.operation
        if operation is None or operation[0] != job:
            self.log_event('warning', 'operation', f'Obsolete failure ignored: {details}', job); return
        _, label, guard, _ = operation
        if guard and generation != self.generation:
            self.log_event('warning', label, f'Obsolete failure ignored: {details}', job); return
        if label == 'dense inspection' and not self._dense_request.is_current(self.recognition, self.pipeline):
            self.log_event('warning', label, f'Obsolete observation failure ignored: {details}', job); return
        self.log_event('error', label, details, job)
        if label == 'numeric recognition':
            handler = getattr(self, '_numeric_failure_handler', None)
            if handler is not None:
                handler(error, details)
        if label == 'cell recognition' and self.recognition.cell_revision == self._cell_job_revision:
            self.recognition.cell_status = f'Cell recognition failed: {error}'
            self.show_diagnostics(); self.redraw()
        if ' model ' in label:
            self._model_failures[label.split()[0]] = error
            self.update_loaded()
        QMessageBox.warning(self, f'{label} failed', error)
    @Slot()
    def worker_finished(self):
        if self.sender() is not self.worker: return
        self.worker = None
        self.operation = None
        self._dense_request = None
        self._numeric_failure_handler = None
        self.set_model_controls_enabled(True)
        self.update_action_states()
        if not getattr(self, '_preparation_status', None):
            self.statusBar().showMessage('Ready')
        else:
            self.statusBar().showMessage(self._preparation_status)
            self._preparation_status = None
    def set_model_controls_enabled(self, enabled):
        for widget in (self.yolo_path, self.phase_path, self.cell_path, self.numeric_path,
                       self.device, self.imgsz, self.conf, self.padding, self.batch_size,
                       *self.model_browse_buttons):
            widget.setEnabled(enabled)
    def model_action(self, key, load):
        if self.worker is not None: return
        if not load:
            getattr(self.pipeline, 'unload_'+key)()
            getattr(self.pipeline, '_prepared_models', {}).pop(key, None)
            if hasattr(self, '_model_failures'): self._model_failures.pop(key, None)
            if key == 'phase': self.recognition.clear_dense()
            if key in ('numeric', 'yolo'): self.recognition.clear_numeric()
            if key != 'numeric': self.invalidate_cells()
            else: self.show_diagnostics(); self.redraw()
            self.log_event('info', f'{key} model', 'Unloaded'); self.update_loaded(); return
        path = str(checkpoint_path(getattr(self, key + '_path').text(), PROJECT_ROOT) or '')
        device = self.device.currentText()
        settings = self.settings() if hasattr(self, 'settings') else Settings(device=device)
        warm_up = getattr(self, 'preferences', {}).get('warm_up_models', False)
        outcomes = []
        def action():
            progress = self.worker.progress.emit if self.worker is not None else lambda *args: None
            outcomes.extend(load_configured(self.pipeline, [(key, Path(path), device)], progress,
                                            settings=settings, warm_up=warm_up, force=True, raise_load=True))
        verb = 'replacement' if getattr(self.pipeline, key) is not None else 'load'
        def loaded(_):
            outcome = outcomes[0]
            if hasattr(self, '_model_failures'): self._model_failures.pop(key, None)
            MainWindow.apply_model_change(self, outcome)
            self.update_loaded()
            identity = getattr(self.pipeline, key + '_identity')
            self.log_event('info', f'{key} model {verb}', f'Checkpoint {path}; SHA-256 {identity.sha256 or identity.fingerprint_status if identity else "unavailable"}', self.next_job)
            self._preparation_status = summary(outcomes)
            self.log_event('warning' if outcome.preparation == 'failed' else 'info',
                           f'{key} model {verb}', f'{key}: {outcome.load}; {outcome.detail}', self.next_job)
        self.start_worker(action, loaded, guard_generation=False, operation=f'{key} model {verb}')

    def apply_model_change(self, outcome):
        if not outcome.changed: return
        key = outcome.key
        if key == 'phase': self.recognition.clear_dense()
        if key in ('numeric', 'yolo'): self.recognition.clear_numeric()
        if key != 'numeric': self.invalidate_cells()
        else: self.show_diagnostics(); self.redraw()

    @Slot(str, str)
    def model_load_progress(self, key, message):
        self.statusBar().showMessage(f'{key}: {message}')
        self.log_event('info', 'load all models', f'{key}: {message}', self.next_job)

    def load_all_models(self):
        if self.worker is not None or self.capture_in_progress: return
        device = self.device.currentText()
        configurations = [(key, self.configured_path(key), device) for key in MODEL_KEYS]
        if not any(path is not None for _, path, _ in configurations): return
        settings = self.settings()
        warm_up = self.preferences['warm_up_models']
        def action():
            return load_configured(self.pipeline, configurations, self.worker.progress.emit, settings=settings, warm_up=warm_up)
        def completed(outcomes):
            for outcome in outcomes:
                key = outcome.key
                if outcome.load == 'failed':
                    self._model_failures[key] = outcome.error
                else:
                    self._model_failures.pop(key, None)
                self.apply_model_change(outcome)
                self.log_event('error' if outcome.load == 'failed' or outcome.preparation == 'failed' else 'info',
                               'load all models', f'{key}: {outcome.load}' + (f' — {outcome.detail}' if outcome.detail else ''), self.next_job)
            unconfigured = sum(path is None for _, path, _ in configurations)
            self._preparation_status = summary(outcomes, unconfigured)
            self.log_event('info', 'load all models', self._preparation_status, self.next_job)
            self.update_loaded()
        self.start_worker(action, completed, guard_generation=False, operation='load all models')

    def unload_all_models(self):
        if self.worker is not None or self.capture_in_progress: return
        had_models = any(getattr(self.pipeline, key) is not None for key in MODEL_KEYS)
        for key in MODEL_KEYS:
            if getattr(self.pipeline, key) is not None:
                self.model_action(key, False)
        if had_models:
            self.recognition.replace(None)
            self.rebuild_result_tree(); self.show_diagnostics(); self.redraw()
            self.update_empty_states(); self.update_action_states()
    def model_preparation_status(self, key):
        from ..models.preparation import preparation_key, preparation_request_key, still_on_device
        prepared = self.pipeline._prepared_models.get(key)
        failures = self.pipeline._preparation_failures
        try:
            signature = preparation_key(self.pipeline, key, self.settings())
        except Exception:
            signature = None
        failure = failures.get(key)
        request = preparation_request_key(self.pipeline, key, self.settings())
        if failure and (failure.request != request or
                        failure.signature is not None and failure.signature != signature):
            failures.pop(key, None)
            failure = None
        if failure: return 'Failed — ' + failure.error
        if prepared is None: return 'Loaded, not prepared'
        if signature != prepared: return 'Outdated'
        try:
            if not still_on_device(self.pipeline, key, self.settings()): return 'Outdated'
        except Exception:
            return 'Outdated'
        return 'Prepared for representative inputs'

    def update_loaded(self):
        def describe(label, key):
            path = getattr(self.pipeline, key + '_path')
            identity = getattr(self.pipeline, key + '_identity')
            configured = self.configured_path(key)
            failure = self._model_failures.get(key)
            changed = path is not None and (configured != path or
                (key in ('cell', 'numeric') and getattr(self.pipeline, key + '_requested_device', None) != self.device.currentText()))
            status = ('Loading failed: ' + failure if failure else 'No checkpoint configured' if configured is None else
                      'Configured, not loaded' if path is None else 'Configuration changed since loading' if changed else 'Configured checkpoint loaded')
            if path is None:
                if key in self.pipeline._preparation_failures:
                    preparation = self.model_preparation_status(key)
                    if preparation.startswith('Failed'): status += f'\nPreparation: {preparation}; model unavailable'
                return f'{label}: {status}'
            preparation = self.model_preparation_status(key)
            status += f'\nPreparation: {preparation}'
            if identity is None: return f'{label}: {status}\nLoaded: {path}\nSHA-256: unavailable'
            return (f'{label}: {status}\nLoaded: {path}\nLoad ID: {getattr(self.pipeline, key + "_id")}\n'
                    f'SHA-256: {identity.sha256 or identity.fingerprint_status}\n'
                    f'Architecture: {identity.architecture or "unavailable"}; parameters: {identity.parameters if identity.parameters is not None else "unavailable"}')
        cell = describe('Cell recognition', 'cell')
        if self.pipeline.cell is not None:
            loaded = self.pipeline.cell
            cell += (f'\nCheckpoint architecture: {loaded.spec.architecture}; '
                     f'device: {next(loaded.model.parameters()).device}; '
                     f'epoch: {loaded.metadata.get("epoch", "unavailable")}; '
                     f'extraction: {loaded.metadata.get("extraction_implementation", "unavailable")}')
        numeric = describe('Numeric recognition', 'numeric')
        if self.pipeline.numeric is not None:
            loaded = self.pipeline.numeric
            numeric += (f'\nCheckpoint architecture: {loaded.metadata.get("architecture", "unavailable")}; '
                        f'device: {next(loaded.model.parameters()).device}; '
                        f'epoch: {loaded.metadata.get("epoch", "unavailable")}')
        self.loaded.setText(describe('YOLO', 'yolo') + '\n\n' + describe('PhaseGridUNet', 'phase') + '\n\n' + cell + '\n\n' + numeric)
        self.update_action_states()
    def run(self, mode):
        if self.worker is not None: return
        if self.frame is None: QMessageBox.warning(self,'Recognition','Open or capture an image first'); return
        image = self.frame.image; settings = self.settings(); previous = self.result
        if mode == 'geometry' and (previous is None or not any(d.name == 'grid' for d in previous.detections)):
            QMessageBox.warning(self,'Recognition','Run detection and obtain a grid first'); return
        stage = {'yolo': 'detection', 'geometry': 'geometry', 'all': 'all'}[mode]
        if mode == 'all' and self.pipeline.phase is None:
            stage = 'detection'
        errors = list(validation_errors(settings, stage))
        try: device_for(settings.device)
        except (RuntimeError, ValueError) as exc: errors.append(str(exc))
        if errors:
            QMessageBox.warning(self, 'Invalid settings', '\n'.join(errors)); return
        self.invalidate_cells()
        if mode in ('geometry', 'all') and previous is not None:
            self.accept_result(RecognitionResult(list(previous.detections), [], previous.detection_timings(),
                                                  previous.detection_provenance, None), geometry_update=True)
        if mode == 'all':
            pipeline = self.pipeline
            model_ids = pipeline.model_ids()
            numeric_id = pipeline.numeric_id
            self.start_worker(lambda: pipeline.run_all(image, settings, model_ids, numeric_id),
                              lambda outcome: self.publish_complete(outcome, image, model_ids, numeric_id),
                              operation='all recognition')
            return
        def action():
            start = perf_counter()
            result = self.pipeline.detect(image, settings) if mode in ('all','yolo') else previous
            if mode in ('all','geometry'): result = self.pipeline.geometry(image, result, settings)
            result.timings['job wall ms'] = (perf_counter()-start)*1000
            result.job_scope = mode
            return result
        self.start_worker(action, lambda result: self.accept_result(result, geometry_update=mode == 'geometry'), operation=f'{mode} recognition')
    def run_dense_inspection(self):
        if self.worker is not None or self.capture_in_progress:
            return
        reason = unavailable_reason(self.recognition, self.pipeline)
        if reason:
            QMessageBox.warning(self, 'Inspect prediction', reason)
            return
        pipeline = self.pipeline
        self.recognition.clear_dense()
        # Capture after invalidating any earlier inspection of this selection.
        request = DenseRequest.capture(self.recognition, pipeline)
        self._dense_request = request
        self.show_diagnostics(); self.redraw()

        def completed(value):
            if value.request is not request or not request.is_current(self.recognition, self.pipeline):
                self.log_event('info', 'dense inspection', 'Obsolete observation or model; completion ignored', self.next_job)
                return
            self.recognition.dense_prediction = value
            self.content_mode.setCurrentText(OVERVIEW_MODE)
            self.show_diagnostics(); self.redraw()
            self.log_event('info', 'dense inspection',
                           f'Diagnostic re-inference: {value.duration_ms:.1f} ms; {value.payload_bytes} host bytes; '
                           f'load ID {request.provenance.model_id}; SHA-256 '
                           f'{request.provenance.checkpoint_sha256 or request.provenance.fingerprint_status}', self.next_job)

        self.start_worker(lambda: predict_dense(pipeline, request), completed, operation='dense inspection')

    def run_cells(self):
        if self.worker is not None: return
        errors = self.cell_prerequisites()
        if errors:
            self.recognition.clear_cells('Cell recognition unavailable: ' + ', '.join(errors))
            self.show_diagnostics(); self.redraw()
            QMessageBox.warning(self, 'Cell recognition', 'Requires: ' + ', '.join(errors))
            return
        image, result, grid = self.frame.image, self.result, self.selected_grid()
        model_id = self.pipeline.cell_id
        self.recognition.clear_cells('Recognizing cells…')
        revision = self.recognition.cell_revision
        self._cell_job_revision = revision
        self.show_diagnostics(); self.redraw()
        def completed(value):
            if (self.recognition.cell_revision != revision or self.frame is None
                    or self.frame.image is not image or self.result is not result
                    or self.selected_grid() is not grid or self.pipeline.cell_id != model_id
                    or self.cell_prerequisites()):
                return
            MainWindow.publish_cell_result(self, value)
        self.start_worker(lambda: self.pipeline.recognize_cells(image, result, grid), completed,
                          operation='cell recognition')

    def run_numeric(self):
        if self.worker is not None or self.capture_in_progress:
            return
        errors = self.numeric_prerequisites()
        if errors:
            QMessageBox.warning(self, 'Numeric recognition', 'Requires: ' + ', '.join(errors))
            return
        image, result = self.frame.image, self.result
        index = self.selected_detection()
        detection = result.detections[index]
        selected = self.recognition.selected
        revision = self.recognition.numeric_revision
        selection_revision = self.recognition.selection_revision
        model_id = self.pipeline.numeric_id
        detection_model_id = self.pipeline.yolo_id
        def current():
            return not (self.recognition.numeric_revision != revision or self.frame is None
                    or self.recognition.selection_revision != selection_revision
                    or self.frame.image is not image or self.result is not result
                    or self.recognition.selected != selected or self.selected_detection() != index
                    or not 0 <= index < len(result.detections)
                    or result.detections[index] is not detection
                    or self.pipeline.numeric_id != model_id or self.pipeline.yolo_id != detection_model_id
                    or self.numeric_prerequisites())
        def failed(error, details):
            if current():
                self.recognition.numeric_results[index] = NumericFailure(detection, error, details)
                self.show_diagnostics(); self.redraw()
        self._numeric_failure_handler = failed
        def completed(value):
            if (not current()
                    or value.source_image is not image or value.source_result is not result
                    or value.detection_index != index or value.detection is not detection
                    or value.model_id != model_id):
                self.log_event('info', 'numeric recognition', 'Obsolete completion ignored', self.next_job)
                return
            self.recognition.numeric_results[index] = value
            self.recognition.numeric_status = 'completed'
            self.show_diagnostics(); self.redraw()
        self.start_worker(lambda: self.pipeline.recognize_numeric(image, result, index), completed,
                          operation='numeric recognition')
    def publish_cell_result(self, value):
        self.recognition.cell_result = value
        board = value.board
        valid = int(board.extraction_valid.sum())
        invalid = board.rows * board.columns - valid
        self.recognition.cell_status = (f'Recognized {board.rows} × {board.columns}: {valid} valid, '
                                        f'{invalid} invalid; {value.duration_ms:.1f} ms; '
                                        f'device: {value.execution_device or "unavailable"}')
        self.show_diagnostics(); self.redraw()

    def publish_complete(self, outcome, image, model_ids, numeric_id=None):
        if (self.frame is None or self.frame.image is not image or self.pipeline.model_ids() != model_ids
                or self.pipeline.numeric_id != numeric_id
                or (outcome.result.detection_provenance is not None
                    and outcome.result.detection_provenance.model_id != model_ids[0])
                or (outcome.result.geometry_provenance is not None and not self.pipeline.geometry_is_current(outcome.result))):
            self.log_event('warning', 'all recognition', 'Obsolete model or frame identity; completion ignored', self.next_job)
            return
        cell = outcome.cell
        if cell is not None and (cell.source_image is not image or cell.source_result is not outcome.result
                                 or cell.model_id != model_ids[2]
                                 or not any(grid is cell.grid for grid in outcome.result.grids)):
            self.log_event('error', 'all recognition', 'Cell result identity mismatch; completion ignored', self.next_job)
            return
        for index, value in outcome.numeric_results.items():
            if (type(index) is not int or not 0 <= index < len(outcome.result.detections)
                    or value.source_image is not image or value.source_result is not outcome.result
                    or value.detection_index != index or value.detection is not outcome.result.detections[index]
                    or value.model_id != numeric_id):
                self.log_event('error', 'all recognition', 'Numeric result identity mismatch; completion ignored', self.next_job)
                return
        self.accept_result(outcome.result, selected_grid=cell.grid if cell is not None else None)
        self.recognition.numeric_results.update(outcome.numeric_results)
        self.recognition.numeric_status = outcome.numeric_status
        for index, (error, details) in outcome.numeric_errors.items():
            self.recognition.numeric_results[index] = NumericFailure(outcome.result.detections[index], error, details)
            self.log_event('error', 'numeric recognition', f'Detection {index}: {error}\n{details}', self.next_job)
        if outcome.geometry_error:
            self.log_event('error', 'geometry recognition', outcome.geometry_error_details or outcome.geometry_error, self.next_job)
        failures = []
        if outcome.geometry_error: failures.append('geometry failed')
        if outcome.numeric_errors: failures.append(f'{len(outcome.numeric_errors)} numeric recognition failure(s)')
        if cell is not None:
            if self.selected_grid() is cell.grid:
                self.publish_cell_result(cell)
                if failures:
                    self.recognition.cell_status += ' · Run All: ' + '; '.join(failures)
                    self.show_diagnostics()
            else:
                self.recognition.cell_status = 'Cell recognition failed: selected grid is unavailable.'
                self.log_event('error', 'cell recognition', 'Recognized grid could not be selected', self.next_job)
                self.show_diagnostics(); self.redraw()
            return
        messages = {'no_model': 'Cell recognition skipped: no cell model loaded.',
                    'no_geometry': 'Cell recognition skipped: no accepted grid geometry.',
                    'failed': f'Cell recognition failed: {outcome.error}'}
        self.recognition.cell_status = messages[outcome.cell_status]
        if failures:
            self.recognition.cell_status += ' · Run All: ' + '; '.join(failures)
        self.log_event('error' if outcome.cell_status == 'failed' else 'info', 'cell recognition',
                       outcome.error_details or self.recognition.cell_status, self.next_job)
        self.show_diagnostics(); self.redraw()

    def accept_result(self, result, geometry_update=False, selected_grid=None):
        self.canvas.cancel_pointer()
        self.recognition.replace(result, geometry_update=geometry_update, fallback_to_first_grid=True)
        if selected_grid is not None:
            index = next((i for i, grid in enumerate(result.grids) if grid is selected_grid), None)
            identity = self.recognition.snapshot.geometry_id(index) if index is not None else None
            if identity is not None:
                self.recognition.select(identity)
        self.rebuild_result_tree()
        self.show_diagnostics(); self.redraw(); self.update_empty_states(); self.update_action_states()

    def rebuild_result_tree(self):
        self.result_tree.blockSignals(True)
        try:
            self.result_tree.clear()
            selected_item = None
            def add_item(parent, data):
                nonlocal selected_item
                item = QTreeWidgetItem(parent, [data.label, data.summary])
                item.setData(0, Qt.ItemDataRole.UserRole, data.identity)
                item.setToolTip(0, data.label); item.setToolTip(1, data.summary)
                if data.identity == self.recognition.selected:
                    selected_item = item
                for child in data.children:
                    add_item(item, child)
                item.setExpanded(data.identity.kind not in ('preliminary', 'observations'))
            for data in explorer_items(self.recognition.snapshot):
                add_item(self.result_tree, data)
            if selected_item is not None:
                parent = selected_item.parent()
                while parent is not None:
                    parent.setExpanded(True)
                    parent = parent.parent()
                self.result_tree.setCurrentItem(selected_item)
                self.result_tree.scrollToItem(selected_item)
        finally:
            self.result_tree.blockSignals(False)

    def selection_changed(self, current, previous):
        identity = current.data(0, Qt.ItemDataRole.UserRole) if current is not None else None
        self.recognition.select(identity)
        self.show_diagnostics(); self.redraw(); self.update_empty_states(); self.update_action_states()

    def viewer_clicked(self, point):
        mode = self.content_mode.currentText()
        if mode not in ('Source image', 'Recognized board'):
            return
        # Resolve on release against the current snapshot, never an ID saved at press.
        position = image_point(self.canvas.transform, point, self.canvas.image_size)
        result = self.recognition.cell_result
        cell = hit_cell(result.board, mode, *position) if result is not None and position is not None else None
        if cell is not None:
            self.recognition.select_cell(*cell)
            self.inspector_tabs.setCurrentWidget(self.cell_inspector)
            self.show_diagnostics(); self.redraw()
            return
        self.recognition.clear_selected_cell()
        if mode == 'Recognized board' or position is None:
            self.show_diagnostics(); self.redraw()
            return
        identity = hit_detection(self.recognition.snapshot, self.canvas.transform, point,
                                 self.canvas.image_size, self.layers().get('detections') and self.vector_opacity.value() > 0)
        self.recognition.select(identity)
        self.sync_result_tree_selection()
        self.show_diagnostics(); self.redraw(); self.update_empty_states(); self.update_action_states()

    def sync_result_tree_selection(self):
        def find(parent):
            for index in range(parent.childCount()):
                item = parent.child(index)
                if item.data(0, Qt.ItemDataRole.UserRole) == self.recognition.selected:
                    return item
                found = find(item)
                if found is not None:
                    return found
            return None
        item = find(self.result_tree.invisibleRootItem()) if self.recognition.selected is not None else None
        self.result_tree.blockSignals(True)
        try:
            self.result_tree.setCurrentItem(item)
            if item is None:
                self.result_tree.clearSelection()
            else:
                parent = item.parent()
                while parent is not None:
                    parent.setExpanded(True)
                    parent = parent.parent()
                self.result_tree.scrollToItem(item)
        finally:
            self.result_tree.blockSignals(False)

    def navigate_result(self, item, column):
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        bounds = selection_region(self.recognition.snapshot, identity)
        if bounds is not None:
            if self.content_mode.currentText() != 'Source image':
                self.content_mode.setCurrentText('Source image')
            self.canvas.fit_region(bounds)

    def selected_inspector_sections(self):
        sections = inspector_sections(self.recognition.snapshot, self.recognition.selected)
        numeric = MainWindow.selected_numeric_result(self)
        if numeric is not None:
            sections += (numeric_section(numeric),)
        else:
            detection = self.recognition.detection()
            if detection is not None and detection.name in ('mine_counter', 'timer'):
                value = self.recognition.numeric_results.get(self.recognition.detection_index())
                if value is not None and getattr(value, 'detection', None) is not detection:
                    value = None
                pipeline = getattr(self, 'pipeline', None)
                sections += (numeric_status_section(value, pipeline is not None and pipeline.numeric is not None),)
        return sections

    def selected_numeric_result(self):
        index = self.recognition.detection_index()
        numeric = self.recognition.numeric_results.get(index)
        if numeric is not None and not isinstance(numeric, NumericFailure) and self.recognition.detection() is numeric.detection:
            if (hasattr(self, 'pipeline') and hasattr(self, 'frame')
                    and self.recognition.snapshot.result.detection_provenance is not None):
                image = self.frame.image if self.frame is not None else None
                if not any(i == index for i, _ in current_numeric_labels(self.recognition, image, self.pipeline)):
                    return None
            return numeric
        return None

    def update_inspector(self):
        sections = self.selected_inspector_sections()
        numeric = self.selected_numeric_result()
        self.numeric_previews.set_result(numeric)
        self.numeric_diagnostics.set_result(numeric)
        self.inspect.clear()
        for section in sections:
            heading = QTreeWidgetItem(self.inspect, [section.title, ''])
            font = heading.font(0); font.setBold(True); heading.setFont(0, font)
            for prop in section.properties:
                item = QTreeWidgetItem(heading, [prop.name, prop.value])
                item.setData(1, Qt.ItemDataRole.UserRole, prop.value)
                item.setToolTip(0, prop.name); item.setToolTip(1, prop.value)
        self.inspect.expandAll()
        self.inspect.setVisible(bool(sections)); self.inspect_empty.setVisible(not sections)
        self.copy_report_button.setEnabled(bool(sections))

    def copy_inspect_value(self):
        item = self.inspect.currentItem()
        value = item.data(1, Qt.ItemDataRole.UserRole) if item is not None else None
        if value is not None:
            QApplication.clipboard().setText(value)

    def copy_inspect_report(self):
        sections = self.selected_inspector_sections()
        if sections:
            QApplication.clipboard().setText(property_report(sections))

    def inspect_context_menu(self, position):
        item = self.inspect.itemAt(position)
        if item is None or item.data(1, Qt.ItemDataRole.UserRole) is None:
            return
        self.inspect.setCurrentItem(item)
        menu = QMenu(self.inspect)
        menu.addAction('Copy property value', self.copy_inspect_value)
        menu.exec(self.inspect.viewport().mapToGlobal(position))

    def show_diagnostics(self):
        self.phase_panel.set_context(self.recognition.snapshot, self.recognition.selected)
        self.boundary_panel.set_context(self.recognition.snapshot, self.recognition.selected)
        self.update_inspector()
        self.cell_inspector.set_selection(self.recognition.cell_result, self.recognition.selected_cell)
        self.cell_status.setText(self.recognition.cell_status)
        if not self.frame: return
        details = self.frame.diagnostics
        grid = self.selected_grid() if self.result else None
        if grid is not None:
            details += '\n\nSelected grid:\n' + '\n'.join(f'{k}: {v}' for k,v in grid.diagnostics.items())
        cell = self.recognition.cell_result
        dense = self.recognition.dense_prediction
        if dense is not None:
            provenance = dense.request.provenance
            details += (f'\n\nDiagnostic re-inference (not original prediction):\n'
                        f'Model load ID: {provenance.model_id}\nCheckpoint: {provenance.checkpoint_path}\n'
                        f'SHA-256: {provenance.checkpoint_sha256 or provenance.fingerprint_status}\n'
                        f'Device: {provenance.resolved_device}\nDense host output: {dense.payload_bytes} bytes')
        self.diagnostics.setPlainText(details)
        self.performance.setPlainText(performance_report(self.result, grid, cell, dense,
                                                         (*self.pipeline.model_ids(), self.pipeline.numeric_id)))
    def toggle_overlay(self):
        if self.overlay.isVisible(): self.overlay.hide(); return
        try:
            if not self.result: raise ValueError('Run recognition first')
            self.overlay.show_frame()
        except ValueError as exc: QMessageBox.warning(self,'Overlay',str(exc))
    def mouse_position(self):
        try:
            import pyautogui
            from PySide6.QtGui import QCursor
            p=pyautogui.position(); q=QCursor.pos()
            QMessageBox.information(self,'Coordinate diagnostics',f'PyAutoGUI: {p}\nQt logical desktop: {q.x()}, {q.y()}\nThese coordinate systems can differ, especially on secondary monitors.')
        except Exception as exc: QMessageBox.warning(self,'Mouse diagnostics',str(exc))
    def showEvent(self, event):
        super().showEvent(event)
        if not self._startup_load_scheduled:
            self._startup_load_scheduled = True
            if self._startup_load_enabled:
                self._startup_load_timer.start(0)

    def startup_load_models(self):
        if self._closing or not self.isVisible() or self.worker is not None or self.capture_in_progress:
            return
        if any(self.configured_path(key) is not None for key in MODEL_KEYS):
            self.load_all_models()

    def closeEvent(self, event):
        self._closing = True
        if hasattr(self, '_startup_load_timer'): self._startup_load_timer.stop()
        if self.capture_in_progress:
            QMessageBox.information(self, 'Capture', 'Wait for the current capture to finish before closing.'); event.ignore(); return
        if self.worker is not None:
            QMessageBox.information(self, 'Processing', 'Wait for the current job to finish before closing.'); event.ignore(); return
        self.save_workspace()
        QApplication.instance().removeEventFilter(self)
        self.overlay.close(); event.accept()
