"""Shared Inspector property rows and value copying."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QApplication, QHeaderView, QMenu, QTreeWidget, QTreeWidgetItem


class PropertyTree(QTreeWidget):
    def __init__(self):
        super().__init__()
        self.setColumnCount(2)
        self.setHeaderLabels(['Property', 'Value'])
        self.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.setColumnWidth(0, 190)
        self.setColumnWidth(1, 230)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self.inspect_context_menu)
        copy_value = QAction('Copy property value', self)
        copy_value.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        copy_value.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        copy_value.triggered.connect(self.copy_inspect_value)
        self.addAction(copy_value)

    def copy_inspect_value(self):
        item = self.currentItem()
        value = item.data(1, Qt.ItemDataRole.UserRole) if item is not None else None
        if value is not None:
            QApplication.clipboard().setText(value)

    def inspect_context_menu(self, position):
        item = self.itemAt(position)
        if item is None or item.data(1, Qt.ItemDataRole.UserRole) is None:
            return
        self.setCurrentItem(item)
        menu = QMenu(self)
        menu.addAction('Copy property value', self.copy_inspect_value)
        menu.exec(self.viewport().mapToGlobal(position))

    def add_property(self, parent, name, value):
        item = QTreeWidgetItem(parent, [name, value])
        item.setToolTip(0, name)
        self.set_value(item, value)
        return item

    @staticmethod
    def set_value(item, value):
        if item.data(1, Qt.ItemDataRole.UserRole) != value:
            item.setText(1, value)
            item.setData(1, Qt.ItemDataRole.UserRole, value)
            item.setToolTip(1, value)
