"""Selection-dependent inspector pages and property copy actions."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QHeaderView, QLabel, QMenu, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..diagnostics.numeric_diagnostics import NumericDiagnostics
from ..recognition.game_association import associate_games
from ..recognition.pipeline import Pipeline
from ..recognition.session import RecognitionSession
from .cell_inspector import CellInspector
from .inspector import _section, inspector_sections, property_report
from .image_inspector import ImageInspector
from .numeric_inspection import NumericPreviews, numeric_section, numeric_status_section
from .solver_inspection import solver_cell_details


def selected_numeric_result(session: RecognitionSession, pipeline: Pipeline):
    selection = session.selection
    image = session.frame.image if session.frame is not None else None
    return selection.current_numeric_result(selection.detection_index(), image, pipeline)


def inspection_content(session: RecognitionSession, pipeline: Pipeline, group=None):
    """Resolve properties, previews and CTC diagnostics from the same selection."""
    selection = session.selection
    sections = inspector_sections(selection.snapshot, selection.selected)
    if group is not None and selection.snapshot is not None:
        association = associate_games(selection.snapshot.result.detections)
        if group.kind == 'game':
            indices = next((game.detection_indices for game in association.games
                            if game.anchor_index == group.index), ())
            label = 'Game'
        else:
            indices = association.unassociated_indices
            label = 'Unassociated detections'
        if indices:
            sections = (_section(label, [('Detections', len(indices))]),)
    numeric = selected_numeric_result(session, pipeline)
    if numeric is not None:
        sections += (numeric_section(numeric),)
    else:
        detection = selection.detection()
        if detection is not None and detection.name in ('mine_counter', 'timer'):
            value = selection.numeric_results.get(selection.detection_index())
            if value is not None and value.detection is not detection:
                value = None
            sections += (numeric_status_section(value, pipeline.numeric is not None),)
    return sections, numeric


class InspectorController:
    def __init__(self, add_page, session: RecognitionSession, pipeline: Pipeline, solver_controller=None):
        self.session = session
        self.pipeline = pipeline
        self.solver_controller = solver_controller
        self.current_group = lambda: None
        inspect_panel = QWidget()
        inspect_layout = QVBoxLayout(inspect_panel)
        inspect_layout.setContentsMargins(0, 0, 0, 0)
        self.inspect_empty = QLabel('Select a recognition result to inspect it.')
        self.inspect_empty.setWordWrap(True)
        self.inspect = QTreeWidget()
        self.inspect.setColumnCount(2)
        self.inspect.setHeaderLabels(['Property', 'Value'])
        self.inspect.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.inspect.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.inspect.setColumnWidth(0, 190)
        self.inspect.setColumnWidth(1, 230)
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
        inspect_layout.addWidget(self.inspect_empty)
        inspect_layout.addWidget(self.numeric_previews)
        inspect_layout.addWidget(self.inspect, 1)
        inspect_layout.addWidget(self.copy_report_button)
        add_page('properties', inspect_panel)
        self.numeric_diagnostics = NumericDiagnostics()
        add_page('numeric_ctc', self.numeric_diagnostics)
        self.cell_inspector = CellInspector()
        add_page('cell', self.cell_inspector)
        self.image_inspector = ImageInspector(session)
        add_page('image', self.image_inspector)

    def refresh(self):
        self.image_inspector.refresh()
        self.refresh_properties()
        selection = self.session.selection
        self.cell_inspector.set_selection(selection.cell_result, selection.selected_cell)
        solver = self.solver_controller.current_result if self.solver_controller is not None else None
        carried = bool(selection.snapshot and selection.snapshot.result.carried_geometry)
        self.cell_inspector.set_solver_details(solver_cell_details(
            selection.cell_result, selection.selected_cell, solver, carried_geometry=carried))

    def refresh_properties(self):
        sections, numeric = inspection_content(self.session, self.pipeline, self.current_group())
        self.numeric_previews.set_result(numeric)
        self.numeric_diagnostics.set_result(numeric)
        self.show_properties(sections)

    def show_properties(self, sections):
        self.sections = sections
        self.inspect.clear()
        for section in sections:
            heading = QTreeWidgetItem(self.inspect, [section.title, ''])
            font = heading.font(0)
            font.setBold(True)
            heading.setFont(0, font)
            for prop in section.properties:
                item = QTreeWidgetItem(heading, [prop.name, prop.value])
                item.setData(1, Qt.ItemDataRole.UserRole, prop.value)
                item.setToolTip(0, prop.name)
                item.setToolTip(1, prop.value)
        self.inspect.expandAll()
        self.inspect.setVisible(bool(sections))
        self.inspect_empty.setVisible(not sections)
        self.copy_report_button.setEnabled(bool(sections))

    def copy_inspect_value(self):
        item = self.inspect.currentItem()
        value = item.data(1, Qt.ItemDataRole.UserRole) if item is not None else None
        if value is not None:
            QApplication.clipboard().setText(value)

    def copy_inspect_report(self):
        if self.sections:
            QApplication.clipboard().setText(property_report(self.sections))

    def inspect_context_menu(self, position):
        item = self.inspect.itemAt(position)
        if item is None or item.data(1, Qt.ItemDataRole.UserRole) is None:
            return
        self.inspect.setCurrentItem(item)
        menu = QMenu(self.inspect)
        menu.addAction('Copy property value', self.copy_inspect_value)
        menu.exec(self.inspect.viewport().mapToGlobal(position))
