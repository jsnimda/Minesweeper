"""Source-frame properties, independent of the active recognition selection."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QApplication, QHeaderView, QLabel, QMenu, QPushButton,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from ..capture.frame import valid_frame_mapping
from .inspector import _section, property_report


def image_sections(frame):
    if frame is None:
        return ()
    metadata, capture = frame.metadata, frame.capture
    mapping = frame.mapping if valid_frame_mapping(frame) else None
    bounds = metadata.monitor_bounds if metadata else None
    region = capture.region if capture else None
    if capture is not None and region is None and bounds is not None:
        region = (0, 0, bounds[2], bounds[3])
    scale_x = scale_y = None
    if mapping is not None and mapping.logical_width > 0 and mapping.logical_height > 0:
        scale_x = mapping.pixel_width / mapping.logical_width
        scale_y = mapping.pixel_height / mapping.logical_height
    return (
        _section('Image', [('Dimensions (image pixels)', frame.size), ('Format', 'RGB'),
                           ('Dtype', str(frame.image.dtype)),
                           ('Source type', metadata.source_type if metadata else None),
                           ('File path', metadata.file_path if metadata else None)]),
        _section('Capture', [('Backend', capture.backend if capture else None),
                             ('Duration (ms)', metadata.capture_duration_ms if metadata else None),
                             ('Requested high resolution', capture.high_resolution if capture else None),
                             ('Monitor-local region (backend coordinates)', region)]),
        _section('Display', [('Monitor name', metadata.monitor_name if metadata else None),
                             ('Backend-reported monitor origin', bounds[:2] if bounds else None),
                             ('Backend-reported monitor dimensions', bounds[2:] if bounds else None),
                             ('Display DPR', metadata.display_dpr if metadata else None)]),
        _section('Desktop mapping', [('Availability', 'Available' if mapping is not None else 'Unavailable'),
                                     ('Desktop origin (logical)', (mapping.origin_x, mapping.origin_y) if mapping else None),
                                     ('Logical region dimensions', (mapping.logical_width, mapping.logical_height) if mapping else None),
                                     ('Capture scale X (image pixels / logical unit)', scale_x),
                                     ('Capture scale Y (image pixels / logical unit)', scale_y)]),
    )


class ImageInspector(QWidget):
    def __init__(self, session):
        super().__init__()
        self.session = session
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.empty = QLabel('No source image available.')
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setHeaderLabels(['Property', 'Value'])
        self.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.tree.setColumnWidth(0, 190)
        self.tree.setColumnWidth(1, 230)
        self.tree.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self.context_menu)
        copy = QAction('Copy property value', self.tree)
        copy.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        copy.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        copy.triggered.connect(self.copy_value)
        self.tree.addAction(copy)
        self.copy_report_button = QPushButton('Copy property report')
        self.copy_report_button.clicked.connect(self.copy_report)
        layout.addWidget(self.empty)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self.copy_report_button)
        self.refresh()

    def refresh(self):
        sections = image_sections(self.session.frame)
        self.tree.clear()
        for section in sections:
            heading = QTreeWidgetItem(self.tree, [section.title, ''])
            font = heading.font(0)
            font.setBold(True)
            heading.setFont(0, font)
            for prop in section.properties:
                item = QTreeWidgetItem(heading, [prop.name, prop.value])
                item.setData(1, Qt.ItemDataRole.UserRole, prop.value)
                item.setToolTip(0, prop.name)
                item.setToolTip(1, prop.value)
        self.tree.expandAll()
        self.tree.setVisible(bool(sections))
        self.empty.setVisible(not sections)
        self.copy_report_button.setEnabled(bool(sections))

    def copy_value(self):
        item = self.tree.currentItem()
        value = item.data(1, Qt.ItemDataRole.UserRole) if item is not None else None
        if value is not None:
            QApplication.clipboard().setText(value)

    def copy_report(self):
        sections = image_sections(self.session.frame)
        if sections:
            QApplication.clipboard().setText(property_report(sections))

    def context_menu(self, position):
        item = self.tree.itemAt(position)
        if item is None or item.data(1, Qt.ItemDataRole.UserRole) is None:
            return
        self.tree.setCurrentItem(item)
        menu = QMenu(self.tree)
        menu.addAction('Copy property value', self.copy_value)
        menu.exec(self.tree.viewport().mapToGlobal(position))
